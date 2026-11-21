"""Compare unshifted and cross-correlation-aligned S1/G1 Channel 1 traces."""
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
OUT = VISUALS / "emg_s1_g1_channel1_time_aligned.png"
REPORT = CODE / "emg_s1_g1_channel1_time_shifts.json"
FS = 100.0
MAX_LAG = 80  # constrain visual alignment to +/- 0.8 s
MIN_OVERLAP = 100  # at least 1 s of shared signal


def overlap_for_lag(signal, reference, lag):
    """Return matching slices when x is shifted left by lag samples."""
    if lag >= 0:
        n = min(len(signal) - lag, len(reference))
        return signal[lag:lag + n], reference[:n]
    n = min(len(signal), len(reference) + lag)
    return signal[:n], reference[-lag:-lag + n]


def normalized_corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / den) if den > 0 else 0.0


def main():
    mat = loadmat(DATA)
    emg = np.asarray(mat["emg"], dtype=float)
    labels = np.asarray(mat["restimulus"]).ravel()
    reps = np.asarray(mat["rerepetition"]).ravel()
    rep_ids = sorted(int(r) for r in np.unique(reps[(labels == 1) & (reps > 0)]))
    traces = {}
    for rep in rep_ids:
        idx = np.flatnonzero((labels == 1) & (reps == rep))
        if not len(idx) or np.any(np.diff(idx) != 1):
            raise ValueError(f"G1 repetition {rep} is not a contiguous segment")
        raw = emg[idx, 0]
        # Smooth only for plotting/alignment; retain the unmodified signal for amplitude display.
        smooth = savgol_filter(raw, window_length=7, polyorder=2, mode="interp")
        traces[rep] = {"raw": raw, "smooth": smooth}

    # Use one actual repetition as the anchor: the rep with the largest
    # peak-to-peak excursion on this channel (Rep 4 in this recording).
    reference_rep = max(rep_ids, key=lambda r: float(np.ptp(traces[r]["smooth"])))
    reference = traces[reference_rep]["smooth"]
    shifts = {}
    for rep in rep_ids:
        signal = traces[rep]["smooth"]
        zero_a, zero_b = overlap_for_lag(signal, reference, 0)
        corr_at_zero = normalized_corr(zero_a, zero_b)
        candidate_lags, candidate_corrs = [], []
        for lag in range(-MAX_LAG, MAX_LAG + 1):
            a, b = overlap_for_lag(signal, reference, lag)
            if len(a) < MIN_OVERLAP:
                continue
            candidate_lags.append(lag)
            candidate_corrs.append(normalized_corr(a, b))
        best_i = int(np.argmax(candidate_corrs))
        lag = candidate_lags[best_i]
        shifts[rep] = {
            "correlation_lag_samples": int(lag),
            "applied_time_offset_seconds": float(-lag / FS),
            "correlation_before": corr_at_zero,
            "correlation_after": candidate_corrs[best_i],
            "duration_seconds": float(len(signal) / FS),
        }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True,
                             constrained_layout=True)
    colors = plt.get_cmap("tab10").colors
    ymax = max(float(t["raw"].max()) for t in traces.values()) * 1.05
    for panel, aligned in zip(axes, [False, True]):
        for i, rep in enumerate(rep_ids):
            raw = traces[rep]["raw"]
            smooth = traces[rep]["smooth"]
            lag = shifts[rep]["correlation_lag_samples"] if aligned else 0
            time_s = np.arange(len(raw)) / FS - lag / FS
            panel.plot(time_s, raw, color=colors[i % len(colors)],
                       linewidth=0.7, alpha=0.18)
            label = f"Rep {rep}"
            if aligned:
                label += f" (x offset {shifts[rep]['applied_time_offset_seconds']:+.2f}s)"
            panel.plot(time_s, smooth, color=colors[i % len(colors)],
                       linewidth=1.8, label=label)
        panel.set_xlabel("Time (s)" + (" after shift" if aligned else " from gesture start"))
        panel.set_ylim(0, ymax)
        panel.grid(alpha=0.25)
    axes[0].set_title("Original timing")
    axes[1].set_title(f"Shifted to Rep {reference_rep} (cross-correlation)")
    axes[0].set_ylabel("Channel 1 raw envelope amplitude (dataset units)")
    axes[1].axvline(0, color="black", linewidth=0.8, alpha=0.45)
    axes[1].legend(title="Repetition (faint = raw; solid = 70 ms smoothed)",
                   ncol=2, fontsize=8, frameon=False, loc="upper right")
    fig.suptitle(
        "Subject 1 · Gesture 1 · Channel 1\n"
        "Time shifts only; amplitudes unchanged, no averaging or time warping",
        fontsize=14)
    VISUALS.mkdir(parents=True, exist_ok=True)
    CODE.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    REPORT.write_text(json.dumps({
        "subject": "S1", "gesture": "G1", "channel": 1,
        "method": "Demean smoothed traces, maximize normalized cross-correlation to one reference repetition; +/-0.8 s search and >=1 s overlap.",
        "reference_repetition": int(reference_rep),
        "display_smoothing": "Savitzky-Golay, 7 samples (70 ms), polynomial order 2; raw samples are also shown faintly.",
        "interpretation": "Exploratory visualization alignment only; not used for model training or scored as preprocessing.",
        "per_repetition": {str(k): v for k, v in shifts.items()},
        "figure": str(OUT),
    }, indent=2))
    print(f"Saved {OUT}")
    print(f"Reference: Rep {reference_rep}")
    for rep in rep_ids:
        s = shifts[rep]
        print(f"Rep {rep}: x offset {s['applied_time_offset_seconds']:+.2f}s; corr "
              f"{s['correlation_before']:.2f} -> {s['correlation_after']:.2f}")


if __name__ == "__main__":
    main()
