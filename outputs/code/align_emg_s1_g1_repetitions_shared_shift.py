"""Align each S1/G1 repetition with one shared offset across all 10 channels."""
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
TRACE_PLOT = VISUALS / "emg_s1_g1_all_channels_shared_rep_shifts.png"
REPORT = CODE / "emg_s1_g1_shared_rep_time_shifts.json"
FS = 100.0
MAX_LAG = 80
MIN_OVERLAP = 100
REFERENCE_REP = 4


def overlap(signal, reference, lag):
    """Match samples for an x offset of -lag samples."""
    if lag >= 0:
        n = min(len(signal) - lag, len(reference))
        return signal[lag:lag + n], reference[:n]
    n = min(len(signal), len(reference) + lag)
    return signal[:n], reference[-lag:-lag + n]


def mean_channel_correlation(a, b):
    """Equal-weight mean of per-channel normalized correlations."""
    scores = []
    for ch in range(a.shape[1]):
        x, y = a[:, ch] - np.mean(a[:, ch]), b[:, ch] - np.mean(b[:, ch])
        den = np.linalg.norm(x) * np.linalg.norm(y)
        if den > 1e-12:
            scores.append(float(np.dot(x, y) / den))
    return float(np.mean(scores)) if scores else 0.0


def main():
    mat = loadmat(DATA)
    emg = np.asarray(mat["emg"], dtype=float)
    labels = np.asarray(mat["restimulus"]).ravel()
    reps = np.asarray(mat["rerepetition"]).ravel()
    rep_ids = sorted(int(r) for r in np.unique(reps[(labels == 1) & (reps > 0)]))
    raw, smooth = {}, {}
    for rep in rep_ids:
        ix = np.flatnonzero((labels == 1) & (reps == rep))
        if not len(ix) or np.any(np.diff(ix) != 1):
            raise ValueError(f"G1 repetition {rep} is not contiguous")
        raw[rep] = emg[ix]
        smooth[rep] = savgol_filter(raw[rep], window_length=7, polyorder=2,
                                    axis=0, mode="interp")
    if REFERENCE_REP not in smooth:
        raise ValueError(f"Reference repetition {REFERENCE_REP} not found")
    reference = smooth[REFERENCE_REP]

    shifts = {}
    for rep in rep_ids:
        signal = smooth[rep]
        a0, b0 = overlap(signal, reference, 0)
        before = mean_channel_correlation(a0, b0)
        candidates = []
        for lag in range(-MAX_LAG, MAX_LAG + 1):
            a, b = overlap(signal, reference, lag)
            if len(a) >= MIN_OVERLAP:
                candidates.append((mean_channel_correlation(a, b), lag))
        score, lag = max(candidates)
        shifts[str(rep)] = {
            "correlation_lag_samples": int(lag),
            "applied_shared_x_offset_seconds": float(-lag / FS),
            "mean_channel_correlation_before": before,
            "mean_channel_correlation_after": float(score),
            "duration_seconds": float(len(signal) / FS),
        }

    # Paired panels for every channel: original timing next to aligned timing.
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(5, 4, figsize=(22, 17), sharey=True)
    ymax = max(float(arr.max()) for arr in raw.values()) * 1.05
    for ch_idx in range(10):
        row, pair_col = ch_idx // 2, (ch_idx % 2) * 2
        for is_aligned, ax in enumerate(axes[row, pair_col:pair_col + 2]):
            for i, rep in enumerate(rep_ids):
                raw_trace = raw[rep][:, ch_idx]
                smooth_trace = smooth[rep][:, ch_idx]
                offset = (shifts[str(rep)]["applied_shared_x_offset_seconds"]
                          if is_aligned else 0.0)
                x = np.arange(len(raw_trace)) / FS + offset
                color = colors[i % len(colors)]
                ax.plot(x, raw_trace, color=color, linewidth=0.55, alpha=0.14)
                ax.plot(x, smooth_trace, color=color, linewidth=1.2,
                        label=(f"Rep {rep} ({offset:+.2f}s)"
                               if row == 0 and pair_col == 0 and is_aligned == 0
                               else None))
            ax.set_title(f"Ch {ch_idx + 1} · {'aligned' if is_aligned else 'original'}")
            ax.set_ylim(0, ymax)
            ax.grid(alpha=0.2)
            if row == 4:
                ax.set_xlabel("Time (s)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, title="Repetition (shared x-offset; + = right, − = left)",
               ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.925),
               fontsize=8, frameon=False)
    fig.suptitle(f"S1 · Gesture 1 · one time shift per repetition, shared by all channels\n"
                 f"Paired original/aligned traces · reference Rep {REFERENCE_REP} · amplitudes unchanged",
                 fontsize=14, y=0.995)
    fig.supylabel("Raw envelope amplitude (dataset units)", x=0.02)
    fig.subplots_adjust(left=0.06, top=0.88, hspace=0.38, wspace=0.22)

    VISUALS.mkdir(parents=True, exist_ok=True)
    CODE.mkdir(parents=True, exist_ok=True)
    fig.savefig(TRACE_PLOT, dpi=180)
    plt.close(fig)
    REPORT.write_text(json.dumps({
        "dataset": "S1, gesture 1, all 10 channels, repetitions 1-10",
        "reference_repetition": REFERENCE_REP,
        "method": "Find one lag per repetition maximizing equal-weight mean normalized cross-correlation across all channels; apply that same time offset to every channel.",
        "lag_search": {"maximum_absolute_lag_seconds": MAX_LAG / FS,
                       "minimum_overlap_seconds": MIN_OVERLAP / FS},
        "smoothing": "Savitzky-Golay 7 samples (70 ms), order 2, for alignment/display; raw traces also shown faintly.",
        "amplitude_normalization": "none",
        "per_repetition": shifts,
        "figure": str(TRACE_PLOT),
        "note": "The reference is Rep 4, matching the preceding Channel 1 alignment. This is exploratory visual alignment, not a model-preprocessing result.",
    }, indent=2))
    print(f"Saved {TRACE_PLOT}")
    print(f"Saved {REPORT}")
    for rep, result in shifts.items():
        print(f"Rep {rep}: shared x offset {result['applied_shared_x_offset_seconds']:+.2f}s; "
              f"mean channel correlation "
              f"{result['mean_channel_correlation_before']:.3f} -> "
              f"{result['mean_channel_correlation_after']:.3f}")


if __name__ == "__main__":
    main()
