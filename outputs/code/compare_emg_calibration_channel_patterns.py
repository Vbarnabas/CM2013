"""Compare gesture-channel signatures using calibration trials only.

Channels 1-8 are treated as a circular ring. Channels 9 and 10 are compared
to their same-number counterparts and are never shifted into the ring.
"""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = HERE.parent / "visuals"
sys.path.insert(0, str(ROOT / "tracks"))
from emg_ninapro import EMGNinaproTrack


def corr(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def profile_for_subject(rec, labels, repetition=None):
    reps = np.asarray(rec.meta["rep"])
    chosen = np.isin(reps, [1, 2]) if repetition is None else (reps == repetition)
    if not chosen.any():
        raise ValueError(f"{rec.group}: no calibration windows for repetition {repetition}")
    emg = rec.epochs["emg"][chosen]
    labs = np.asarray(rec.labels)[chosen]
    # Scale each channel from calibration data only; no scoring repetitions enter.
    scale = np.sqrt(np.mean(emg ** 2, axis=(0, 1)))
    scale[scale < 1e-12] = 1.0
    win_rms = np.sqrt(np.mean(emg ** 2, axis=1)) / scale[None, :]
    means = np.vstack([win_rms[labs == label].mean(axis=0) for label in labels])
    ring = means[:, :8]
    row_sum = ring.sum(axis=1, keepdims=True)
    ring_share = ring / np.maximum(row_sum, 1e-12)
    return ring_share, means[:, 8:10]


def best_ring_shift(reference, candidate):
    scores = [corr(reference, np.roll(candidate, shift, axis=1)) for shift in range(8)]
    shift = int(np.argmax(scores))
    return shift, float(scores[shift]), [float(v) for v in scores]


def main():
    track = EMGNinaproTrack()
    recs = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    recs = sorted((r for r in recs if 1 <= int(r.group[1:]) <= 10),
                  key=lambda r: int(r.group[1:]))
    if len(recs) != 10:
        raise RuntimeError(f"Expected S1-S10 cached data, got {len(recs)}")
    labels = [f"g{i:02d}" for i in range(1, 13)]
    subjects = [r.group for r in recs]
    full_ring, full_pair = {}, {}
    by_rep_ring, by_rep_pair = {1: {}, 2: {}}, {1: {}, 2: {}}
    for rec in recs:
        full_ring[rec.group], full_pair[rec.group] = profile_for_subject(rec, labels)
        for rep in (1, 2):
            by_rep_ring[rep][rec.group], by_rep_pair[rep][rec.group] = profile_for_subject(
                rec, labels, repetition=rep)

    pairwise = []
    shifts_to_s1 = {}
    for i, a in enumerate(subjects):
        for b in subjects[i + 1:]:
            raw = corr(full_ring[a], full_ring[b])
            shift, aligned, all_scores = best_ring_shift(full_ring[a], full_ring[b])
            pairwise.append({"subject_a": a, "subject_b": b,
                             "raw_ring_correlation": raw,
                             "best_circular_shift_of_b": shift,
                             "best_shift_ring_correlation": aligned,
                             "all_shift_correlations": all_scores,
                             "channel9_gesture_profile_correlation": corr(full_pair[a][:, 0], full_pair[b][:, 0]),
                             "channel10_gesture_profile_correlation": corr(full_pair[a][:, 1], full_pair[b][:, 1])})
        if a != subjects[0]:
            shift, aligned, scores = best_ring_shift(full_ring[subjects[0]], full_ring[a])
            shifts_to_s1[a] = {"best_shift_to_s1": shift, "raw_correlation": corr(full_ring[subjects[0]], full_ring[a]),
                               "best_correlation": aligned, "all_shift_correlations": scores}

    rep_stability = {}
    for subject in subjects[1:]:
        s1 = by_rep_ring[1][subjects[0]]
        shifts = {}
        for rep in (1, 2):
            shift, value, _ = best_ring_shift(s1, by_rep_ring[rep][subject])
            shifts[str(rep)] = {"shift_to_s1_rep1": shift, "correlation": value}
        shifts["same_shift_across_calibration_reps"] = (
            shifts["1"]["shift_to_s1_rep1"] == shifts["2"]["shift_to_s1_rep1"])
        rep_stability[subject] = shifts

    raw_vals = np.array([p["raw_ring_correlation"] for p in pairwise])
    aligned_vals = np.array([p["best_shift_ring_correlation"] for p in pairwise])
    shifts_hist = {str(k): int(sum(p["best_circular_shift_of_b"] == k for p in pairwise))
                   for k in range(8)}
    channel9 = np.array([p["channel9_gesture_profile_correlation"] for p in pairwise])
    channel10 = np.array([p["channel10_gesture_profile_correlation"] for p in pairwise])

    # Align each complete-calibration profile to S1's profile for visualization only.
    aligned_profiles = {subjects[0]: full_ring[subjects[0]]}
    for subject in subjects[1:]:
        shift = shifts_to_s1[subject]["best_shift_to_s1"]
        aligned_profiles[subject] = np.roll(full_ring[subject], shift, axis=1)
    raw_mean = np.mean([full_ring[s] for s in subjects], axis=0)
    aligned_mean = np.mean([aligned_profiles[s] for s in subjects], axis=0)
    pair_mean = np.mean([full_pair[s] for s in subjects], axis=0)

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "source_data": "calibration repetitions 1-2 only; no score repetitions used",
        "pattern": "For each gesture, RMS by channel divided by that channel's calibration RMS; ring channels 1-8 then expressed as within-gesture shares. Channels 9 and 10 retained as separate fixed channels.",
        "ring_comparison": "Pearson correlation of flattened 12-gesture x 8-channel profiles; also maximize correlation over eight circular rotations of one profile.",
        "n_subject_pairs": len(pairwise),
        "pairwise_ring_raw_correlation_mean_sd": [float(raw_vals.mean()), float(raw_vals.std())],
        "pairwise_ring_best_circular_shift_correlation_mean_sd": [float(aligned_vals.mean()), float(aligned_vals.std())],
        "mean_pairwise_correlation_gain_from_best_shift": float((aligned_vals - raw_vals).mean()),
        "pairwise_best_shift_histogram": shifts_hist,
        "alignment_to_s1_by_subject": shifts_to_s1,
        "rep1_vs_rep2_shift_stability_to_s1": rep_stability,
        "fixed_channel_gesture_profile_correlations": {
            "channel9_pairwise_mean_sd": [float(channel9.mean()), float(channel9.std())],
            "channel10_pairwise_mean_sd": [float(channel10.mean()), float(channel10.std())],
        },
        "pairwise_details": pairwise,
        "raw_ring_mean_profile": raw_mean.tolist(),
        "s1_aligned_ring_mean_profile_visualization_only": aligned_mean.tolist(),
        "fixed_channel9_10_mean_profile": pair_mean.tolist(),
        "limitation": "A best pattern shift is not proof of anatomical alignment. S1 is an arbitrary reference, and the dataset lacks per-subject forearm orientation labels. Prior g01-only shift lowered LOSO classification performance; this profile-similarity analysis does not replace the required LOSO classifier comparison.",
    }
    out_json = HERE / "emg_calibration_channel_pattern_matching_s1_s10.json"
    out_json.write_text(json.dumps(report, indent=2))

    VISUALS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for ax, mat, title, xticklabels in [
        (axes[0], raw_mean, "Ring mean · original channel order", [f"{c}" for c in range(1, 9)]),
        (axes[1], aligned_mean, "Ring mean · shifted to S1 pattern", [f"{c}" for c in range(1, 9)]),
        (axes[2], pair_mean, "Fixed channels · no shift", ["9", "10"]),
    ]:
        im = ax.imshow(mat, aspect="auto", cmap="viridis", interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks(range(len(xticklabels)), xticklabels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Channel")
        ax.set_ylabel("Gesture label")
        fig.colorbar(im, ax=ax, shrink=.78, label="Calibration activation share / ratio")
    fig.suptitle("Calibration gesture–channel patterns · S1–S10\n"
                 "Repetitions 1–2 only; alignment visualization is exploratory")
    png = VISUALS / "emg_calibration_channel_pattern_matching_s1_s10.png"
    fig.savefig(png, dpi=170)
    plt.close(fig)
    print(json.dumps({
        "raw_ring_pairwise_corr_mean_sd": report["pairwise_ring_raw_correlation_mean_sd"],
        "best_shift_ring_pairwise_corr_mean_sd": report["pairwise_ring_best_circular_shift_correlation_mean_sd"],
        "mean_correlation_gain": report["mean_pairwise_correlation_gain_from_best_shift"],
        "shift_histogram": shifts_hist,
        "rep_shift_stability": {s: v["same_shift_across_calibration_reps"] for s, v in rep_stability.items()},
        "fixed_channel_correlations": report["fixed_channel_gesture_profile_correlations"],
        "report": str(out_json), "visual": str(png),
    }, indent=2))


if __name__ == "__main__":
    main()
