"""Compare S1 and S2 G1 repetition traces after shared per-rep shifts."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data_cache" / "emg_ninapro"
VISUALS = ROOT / "outputs" / "visuals"
CODE = ROOT / "outputs" / "code"
TRACE_PLOT = VISUALS / "emg_s1_s2_g1_shared_shift_all_channels.png"
PEAK_PLOT = VISUALS / "emg_s1_s2_g1_channel_peaks_by_rep.png"
REPORT = CODE / "emg_s1_s2_g1_shared_shift_comparison.json"
FS = 100.0
GESTURE = 1
REFERENCE_REP = 4
MAX_LAG = 80
MIN_OVERLAP = 100


def overlap(a, b, lag):
    if lag >= 0:
        n = min(len(a) - lag, len(b))
        return a[lag:lag + n], b[:n]
    n = min(len(a), len(b) + lag)
    return a[:n], b[-lag:-lag + n]


def mean_channel_corr(a, b):
    values = []
    for ch in range(a.shape[1]):
        x, y = a[:, ch] - a[:, ch].mean(), b[:, ch] - b[:, ch].mean()
        den = np.linalg.norm(x) * np.linalg.norm(y)
        if den > 1e-12:
            values.append(float(np.dot(x, y) / den))
    return float(np.mean(values)) if values else 0.0


def load_subject(subject):
    mat = loadmat(DATA_DIR / f"{subject}_A1_E1.mat")
    emg = np.asarray(mat["emg"], dtype=float)
    labels = np.asarray(mat["restimulus"]).ravel()
    reps = np.asarray(mat["rerepetition"]).ravel()
    rep_ids = sorted(int(r) for r in np.unique(reps[(labels == GESTURE) & (reps > 0)]))
    raw, smooth, peak_by_rep = {}, {}, {}
    for rep in rep_ids:
        ix = np.flatnonzero((labels == GESTURE) & (reps == rep))
        if not len(ix) or np.any(np.diff(ix) != 1):
            raise ValueError(f"{subject} G1 rep {rep} is not contiguous")
        raw[rep] = emg[ix]
        smooth[rep] = savgol_filter(raw[rep], window_length=7, polyorder=2,
                                    axis=0, mode="interp")
        peak_by_rep[rep] = np.max(raw[rep], axis=0)
    if REFERENCE_REP not in rep_ids:
        raise ValueError(f"{subject} has no reference rep {REFERENCE_REP}")

    shifts = {}
    reference = smooth[REFERENCE_REP]
    for rep in rep_ids:
        a0, b0 = overlap(smooth[rep], reference, 0)
        before = mean_channel_corr(a0, b0)
        candidates = []
        for lag in range(-MAX_LAG, MAX_LAG + 1):
            a, b = overlap(smooth[rep], reference, lag)
            if len(a) >= MIN_OVERLAP:
                candidates.append((mean_channel_corr(a, b), lag))
        score, lag = max(candidates)
        shifts[rep] = {
            "lag_samples": int(lag),
            "x_offset_seconds": float(-lag / FS),
            "mean_channel_corr_before": before,
            "mean_channel_corr_after": float(score),
            "duration_seconds": float(len(raw[rep]) / FS),
        }
    return rep_ids, raw, smooth, peak_by_rep, shifts


def main():
    records = {s: load_subject(s) for s in ("S1", "S2")}
    peak_stats = {}
    for subject, (rep_ids, raw, smooth, peak_by_rep, shifts) in records.items():
        rep_counts = {}
        for rep in rep_ids:
            peaks = peak_by_rep[rep]
            rep_counts[str(rep)] = {
                "channels_peak_below_0_2": int(np.sum(peaks < 0.2)),
                "channels_peak_above_1_0": int(np.sum(peaks > 1.0)),
                "peak_amplitude_by_channel": peaks.tolist(),
            }
        below = np.array([v["channels_peak_below_0_2"] for v in rep_counts.values()])
        above = np.array([v["channels_peak_above_1_0"] for v in rep_counts.values()])
        per_channel = np.stack([peak_by_rep[r] for r in rep_ids])
        peak_stats[subject] = {
            "n_repetitions": len(rep_ids),
            "channels_peak_below_0_2_count_per_rep_min_median_max": [
                int(below.min()), float(np.median(below)), int(below.max())],
            "channels_peak_above_1_0_count_per_rep_min_median_max": [
                int(above.min()), float(np.median(above)), int(above.max())],
            "per_channel_repetitions_with_peak_below_0_2":
                np.sum(per_channel < 0.2, axis=0).astype(int).tolist(),
            "per_channel_repetitions_with_peak_above_1_0":
                np.sum(per_channel > 1.0, axis=0).astype(int).tolist(),
            "per_repetition": rep_counts,
        }

    # Compare S1 and S2 channel traces in paired panels, retaining each rep.
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(5, 4, figsize=(22, 17), sharey=True)
    ymax = max(float(a.max()) for _, raw, _, _, _ in records.values() for a in raw.values()) * 1.04
    for ch_idx in range(10):
        row, group_col = ch_idx // 2, (ch_idx % 2) * 2
        for subj_col, subject in enumerate(("S1", "S2")):
            rep_ids, raw, smooth, _, shifts = records[subject]
            ax = axes[row, group_col + subj_col]
            for i, rep in enumerate(rep_ids):
                offset = shifts[rep]["x_offset_seconds"]
                x = np.arange(len(raw[rep])) / FS + offset
                color = colors[i % len(colors)]
                ax.plot(x, raw[rep][:, ch_idx], color=color, alpha=0.13, linewidth=0.55)
                ax.plot(x, smooth[rep][:, ch_idx], color=color, linewidth=1.15,
                        label=(f"Rep {rep}" if row == 0 and group_col == 0 and subj_col == 0 else None))
            ax.set_title(f"{subject} · Ch {ch_idx + 1} · shared shifts")
            ax.set_ylim(0, ymax)
            ax.grid(alpha=0.2)
            if row == 4:
                ax.set_xlabel("Time after shared shift (s)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, title="Repetition (faint = raw; solid = 70 ms smoothed)",
               ncol=5, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               frameon=False)
    fig.suptitle("Gesture 1 · S1 vs S2 · all 10 channels · one offset per repetition\n"
                 "Each subject aligned independently to their own Rep 4; raw amplitudes retained",
                 fontsize=14, y=0.995)
    fig.supylabel("Raw envelope amplitude (dataset units)", x=0.02)
    fig.subplots_adjust(left=0.06, top=0.875, hspace=0.38, wspace=0.2)
    VISUALS.mkdir(parents=True, exist_ok=True)
    CODE.mkdir(parents=True, exist_ok=True)
    fig.savefig(TRACE_PLOT, dpi=180)
    plt.close(fig)

    # Peak-amplitude heatmaps are invariant to horizontal shifts and directly
    # test the user's proposed counts around the 0.2 and 1.0 thresholds.
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True, constrained_layout=True)
    vmax = max(float(max(a.max() for a in records[s][3].values())) for s in records)
    im = None
    for ax, subject in zip(axes, ("S1", "S2")):
        rep_ids = records[subject][0]
        peaks = np.stack([records[subject][3][r] for r in rep_ids])
        im = ax.imshow(peaks, aspect="auto", origin="lower", vmin=0, vmax=vmax,
                       cmap="magma")
        ax.set_title(f"{subject} · G1 peak envelope amplitude")
        ax.set_xlabel("Channel")
        ax.set_xticks(np.arange(10), [str(i) for i in range(1, 11)])
        ax.set_yticks(np.arange(len(rep_ids)), [str(r) for r in rep_ids])
        ax.set_ylabel("Repetition")
    fig.colorbar(im, ax=axes, label="Peak amplitude (dataset units)")
    fig.savefig(PEAK_PLOT, dpi=180)
    plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1; S1 and S2; Gesture 1; repetitions 1-10",
        "alignment": "For each subject independently, choose one common offset per repetition by maximizing mean normalized correlation across all 10 channels to that subject's Rep 4; lag search +/-0.8 s, minimum overlap 1 s.",
        "plot_smoothing": "70 ms Savitzky-Golay (7 samples, order 2); raw traces shown faintly, no amplitude normalization or repetition averaging.",
        "peak_count_question": "Per repetition, count channels whose raw peak is below 0.2 or above 1.0 dataset units. These thresholds are descriptive and are not fitted/model cutoffs.",
        "peak_amplitude_summary": peak_stats,
        "shared_shifts_seconds": {
            s: {str(r): v["x_offset_seconds"] for r, v in records[s][4].items()}
            for s in records
        },
        "plots": {"aligned_traces": str(TRACE_PLOT), "peak_heatmap": str(PEAK_PLOT)},
        "interpretation_limit": "Only S1 and S2 G1 were compared; shared-channel placement across people is not established by these plots.",
    }
    REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "peak_summary": {s: {
            "below_0_2_min_median_max": peak_stats[s]["channels_peak_below_0_2_count_per_rep_min_median_max"],
            "above_1_0_min_median_max": peak_stats[s]["channels_peak_above_1_0_count_per_rep_min_median_max"],
            "channels_reps_peak_above_1": peak_stats[s]["per_channel_repetitions_with_peak_above_1_0"],
        } for s in peak_stats},
        "shift_offsets_s1_s2": report["shared_shifts_seconds"],
        "trace_plot": str(TRACE_PLOT), "peak_plot": str(PEAK_PLOT),
        "report": str(REPORT),
    }, indent=2))


if __name__ == "__main__":
    main()
