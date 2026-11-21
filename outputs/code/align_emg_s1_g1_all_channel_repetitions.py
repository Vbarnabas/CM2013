"""Show per-channel, per-repetition temporal alignment for S1/G1."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_cache" / "emg_ninapro" / "S1_A1_E1.mat"
VISUALS = ROOT / "outputs" / "visuals"
CODE = ROOT / "outputs" / "code"
TRACE_PLOT = VISUALS / "emg_s1_g1_all_channels_channelwise_aligned.png"
SHIFT_PLOT = VISUALS / "emg_s1_g1_all_channels_shift_heatmap.png"
REPORT = CODE / "emg_s1_g1_all_channel_time_shifts.json"
FS = 100.0
MAX_LAG = 80
MIN_OVERLAP = 100


def overlap_for_lag(signal, reference, lag):
    if lag >= 0:
        n = min(len(signal) - lag, len(reference))
        return signal[lag:lag + n], reference[:n]
    n = min(len(signal), len(reference) + lag)
    return signal[:n], reference[-lag:-lag + n]


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / den) if den > 1e-12 else 0.0


def find_shift(signal, reference):
    a0, b0 = overlap_for_lag(signal, reference, 0)
    before = corr(a0, b0)
    candidates = []
    for lag in range(-MAX_LAG, MAX_LAG + 1):
        a, b = overlap_for_lag(signal, reference, lag)
        if len(a) >= MIN_OVERLAP:
            candidates.append((corr(a, b), lag))
    score, lag = max(candidates)
    # A positive lag means move the displayed trace left by that amount.
    return int(lag), before, float(score)


def main():
    mat = loadmat(DATA)
    emg = np.asarray(mat["emg"], dtype=float)
    labels = np.asarray(mat["restimulus"]).ravel()
    reps = np.asarray(mat["rerepetition"]).ravel()
    rep_ids = sorted(int(r) for r in np.unique(reps[(labels == 1) & (reps > 0)]))
    if emg.ndim != 2 or emg.shape[1] != 10:
        raise ValueError(f"Expected 10 channels, got {emg.shape}")

    raw, smooth = {}, {}
    for rep in rep_ids:
        ix = np.flatnonzero((labels == 1) & (reps == rep))
        if not len(ix) or np.any(np.diff(ix) != 1):
            raise ValueError(f"G1 repetition {rep} is not contiguous")
        raw[rep] = emg[ix]
        smooth[rep] = savgol_filter(raw[rep], window_length=7, polyorder=2,
                                    axis=0, mode="interp")

    shifts = {}
    references = {}
    for ch in range(10):
        reference_rep = max(rep_ids, key=lambda r: float(np.ptp(smooth[r][:, ch])))
        references[str(ch + 1)] = reference_rep
        reference = smooth[reference_rep][:, ch]
        shifts[str(ch + 1)] = {}
        for rep in rep_ids:
            lag, before, after = find_shift(smooth[rep][:, ch], reference)
            shifts[str(ch + 1)][str(rep)] = {
                "lag_samples": lag,
                "applied_x_offset_seconds": float(-lag / FS),
                "correlation_before": before,
                "correlation_after": after,
                "duration_seconds": float(len(raw[rep]) / FS),
            }

    # Traces: each channel gets its own anchor and per-repetition shifts.
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(5, 2, figsize=(14, 17), sharey=True)
    ymax = max(float(arr.max()) for arr in raw.values()) * 1.05
    for ch, ax in enumerate(axes.flat, start=1):
        for i, rep in enumerate(rep_ids):
            entry = shifts[str(ch)][str(rep)]
            x = np.arange(len(raw[rep])) / FS + entry["applied_x_offset_seconds"]
            color = colors[i % len(colors)]
            ax.plot(x, raw[rep][:, ch - 1], color=color, linewidth=0.6, alpha=0.16)
            ax.plot(x, smooth[rep][:, ch - 1], color=color, linewidth=1.45,
                    label=f"Rep {rep}" if ch == 1 else None)
        ax.axvline(0, color="black", linewidth=0.6, alpha=0.3)
        ax.set_title(f"Channel {ch} · anchor Rep {references[str(ch)]}")
        ax.set_xlabel("Time after channel-specific shift (s)")
        ax.set_ylim(0, ymax)
        ax.grid(alpha=0.22)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, title="Repetition (faint = raw; solid = 70 ms smoothed)",
               ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               frameon=False)
    fig.suptitle("S1 · Gesture 1 · channel-by-channel repetition alignment\n"
                 "Each channel is shifted independently to its strongest repetition; amplitudes unchanged",
                 fontsize=14, y=0.995)
    fig.supylabel("Raw envelope amplitude (dataset units)", x=0.02)
    fig.subplots_adjust(left=0.09, top=0.86, hspace=0.42, wspace=0.18)
    VISUALS.mkdir(parents=True, exist_ok=True)
    CODE.mkdir(parents=True, exist_ok=True)
    fig.savefig(TRACE_PLOT, dpi=180)
    plt.close(fig)

    # Shift map: rows are channels, columns are repetitions. Values are the
    # time offsets applied to the plotted trace, in seconds.
    matrix = np.array([[shifts[str(ch)][str(rep)]["applied_x_offset_seconds"]
                        for rep in rep_ids] for ch in range(1, 11)])
    bound = max(0.1, float(np.max(np.abs(matrix))))
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    im = ax.imshow(matrix, aspect="auto", cmap="coolwarm", vmin=-bound, vmax=bound)
    ax.set_xticks(np.arange(len(rep_ids)), [f"Rep {r}" for r in rep_ids])
    ax.set_yticks(np.arange(10), [f"Ch {c}" for c in range(1, 11)])
    ax.set_title("Applied time offset by channel and repetition\n"
                 "Positive = move right; negative = move left")
    for row in range(10):
        for col in range(len(rep_ids)):
            ax.text(col, row, f"{matrix[row, col]:+.2f}", ha="center", va="center",
                    fontsize=8, color="black")
    fig.colorbar(im, ax=ax, label="Applied x-offset (s)")
    fig.savefig(SHIFT_PLOT, dpi=180)
    plt.close(fig)

    # How coherent is the supposed gesture-time shift across channels?
    coherence = {}
    for rep in rep_ids:
        values = matrix[:, rep_ids.index(rep)]
        coherence[str(rep)] = {
            "median_offset_seconds": float(np.median(values)),
            "sd_across_channels_seconds": float(np.std(values)),
            "min_offset_seconds": float(values.min()),
            "max_offset_seconds": float(values.max()),
        }
    report = {
        "dataset": "S1, gesture 1, 10 channels, repetitions 1-10",
        "method": "For each channel independently, align every repetition to the repetition with the largest channel-specific peak-to-peak range using demeaned normalized cross-correlation, lag range +/-0.8 s, >=1 s overlap.",
        "smoothing": "Savitzky-Golay, 7 samples (70 ms), order 2; only used for alignment/display. Raw traces also shown faintly.",
        "amplitude_normalization": "none",
        "channel_reference_repetition": references,
        "per_channel_repetition_shifts": shifts,
        "per_repetition_shift_consistency_across_channels": coherence,
        "interpretation": "Exploratory visual alignment only; independently shifting channels is not a single physical time correction and can make unrelated fluctuations appear aligned.",
        "plots": {"aligned_traces": str(TRACE_PLOT), "shift_heatmap": str(SHIFT_PLOT)},
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"Saved {TRACE_PLOT}")
    print(f"Saved {SHIFT_PLOT}")
    print(f"Saved {REPORT}")
    print("Per-repetition cross-channel offset consistency:")
    for rep, values in coherence.items():
        print(f"  Rep {rep}: median {values['median_offset_seconds']:+.2f}s, "
              f"SD {values['sd_across_channels_seconds']:.2f}s, "
              f"range {values['min_offset_seconds']:+.2f} to {values['max_offset_seconds']:+.2f}s")


if __name__ == "__main__":
    main()
