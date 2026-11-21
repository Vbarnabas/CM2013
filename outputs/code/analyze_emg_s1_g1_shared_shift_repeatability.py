"""Check if shared shifts improve G1 cross-repetition pattern repeatability."""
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
SHIFT_JSON = ROOT / "outputs" / "code" / "emg_s1_g1_shared_rep_time_shifts.json"
OUT_JSON = ROOT / "outputs" / "code" / "emg_s1_g1_shared_shift_repeatability.json"
OUT_PLOT = ROOT / "outputs" / "visuals" / "emg_s1_g1_shared_shift_repeatability.png"
FS = 100.0
REFERENCE_REP = 4


def mean_channel_correlation(a, b):
    scores = []
    for ch in range(a.shape[1]):
        x = a[:, ch] - a[:, ch].mean()
        y = b[:, ch] - b[:, ch].mean()
        den = np.linalg.norm(x) * np.linalg.norm(y)
        if den > 1e-12:
            scores.append(float(np.dot(x, y) / den))
    return float(np.mean(scores)) if scores else 0.0


def pair_similarity(trace_a, offset_a, trace_b, offset_b):
    """Zero-lag multichannel shape similarity on actual time overlap."""
    start = max(offset_a, offset_b)
    stop = min(offset_a + len(trace_a), offset_b + len(trace_b))
    if stop - start < FS:
        return None
    a = trace_a[start - offset_a:stop - offset_a]
    b = trace_b[start - offset_b:stop - offset_b]
    return mean_channel_correlation(a, b)


def main():
    mat = loadmat(DATA)
    emg = np.asarray(mat["emg"], dtype=float)
    labels = np.asarray(mat["restimulus"]).ravel()
    reps = np.asarray(mat["rerepetition"]).ravel()
    offsets_s = {int(rep): result["applied_shared_x_offset_seconds"]
                 for rep, result in json.loads(SHIFT_JSON.read_text())["per_repetition"].items()}
    offsets = {rep: int(round(value * FS)) for rep, value in offsets_s.items()}
    rep_ids = sorted(offsets)
    traces = {}
    for rep in rep_ids:
        ix = np.flatnonzero((labels == 1) & (reps == rep))
        if not len(ix) or np.any(np.diff(ix) != 1):
            raise ValueError(f"G1 repetition {rep} is not contiguous")
        traces[rep] = savgol_filter(emg[ix], window_length=7, polyorder=2,
                                    axis=0, mode="interp")

    pair_results = []
    for i, rep_a in enumerate(rep_ids):
        for rep_b in rep_ids[i + 1:]:
            # Exclude pairs involving the anchor: those pairs directly informed
            # the shift search and would overstate out-of-anchor consistency.
            if REFERENCE_REP in (rep_a, rep_b):
                continue
            before = pair_similarity(traces[rep_a], 0, traces[rep_b], 0)
            after = pair_similarity(traces[rep_a], offsets[rep_a],
                                    traces[rep_b], offsets[rep_b])
            if before is None or after is None:
                continue
            pair_results.append({"pair": f"Rep {rep_a}–Rep {rep_b}",
                                 "before": before, "after": after,
                                 "delta": after - before})
    before = np.array([p["before"] for p in pair_results])
    after = np.array([p["after"] for p in pair_results])
    delta = after - before
    summary = {
        "n_pairs_excluding_reference": int(len(pair_results)),
        "mean_pairwise_similarity_before": float(before.mean()),
        "mean_pairwise_similarity_after": float(after.mean()),
        "mean_change": float(delta.mean()),
        "sd_change": float(delta.std()),
        "pairs_improved": int(np.sum(delta > 0)),
        "pairs_unchanged": int(np.sum(np.isclose(delta, 0, atol=1e-9))),
        "pairs_lower": int(np.sum(delta < 0)),
        "min_max_change": [float(delta.min()), float(delta.max())],
    }

    OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    colors = np.where(delta >= 0, "#4C9F70", "#D96B5F")
    axes[0].axline((0, 0), slope=1, color="gray", linestyle="--", linewidth=1)
    axes[0].scatter(before, after, c=colors, alpha=0.8, edgecolor="white", linewidth=0.5)
    axes[0].set_xlabel("Pairwise similarity before shift")
    axes[0].set_ylabel("Pairwise similarity after shared shifts")
    axes[0].set_title("Pairs not including reference Rep 4")
    axes[0].grid(alpha=0.22)
    axes[1].boxplot([before, after], tick_labels=["Original", "Shared shift"],
                    showmeans=True)
    axes[1].scatter(np.ones_like(before), before, color="#4C78A8", alpha=0.35, s=18)
    axes[1].scatter(np.full_like(after, 2), after, color="#F58518", alpha=0.35, s=18)
    axes[1].set_ylabel("Mean normalized correlation across 10 channels")
    axes[1].set_title("Same pairs, before vs after")
    axes[1].grid(axis="y", alpha=0.22)
    fig.suptitle("S1 · Gesture 1 · Does one shared shift improve repeatability?\n"
                 "Pairs with anchor Rep 4 excluded from the assessment", fontsize=13)
    fig.savefig(OUT_PLOT, dpi=180)
    plt.close(fig)

    report = {
        "dataset": "S1, G1, repetitions 1-10, 10 channels",
        "question": "Do shared per-repetition shifts make separate repetitions more similar across channels?",
        "metric": "For each pair, mean per-channel normalized correlation at zero relative lag over actual overlapping time; channels are equally weighted.",
        "alignment": "Offsets from emg_s1_g1_shared_rep_time_shifts.json; derived by aligning each repetition to Rep 4.",
        "assessment_pairs": "All repetition pairs excluding Rep 4 (36 pairs), to avoid directly reusing the alignment reference in the assessment.",
        "summary": summary,
        "pairs": pair_results,
        "interpretation_limit": "Within-G1 repeatability only; this does not test separation from other gestures or classification performance.",
        "plot": str(OUT_PLOT),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(json.dumps({"summary": summary, "plot": str(OUT_PLOT),
                      "report": str(OUT_JSON)}, indent=2))


if __name__ == "__main__":
    main()
