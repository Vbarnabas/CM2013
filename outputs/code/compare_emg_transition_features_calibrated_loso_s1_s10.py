"""Fair calibrated LOSO ablation of slope and peak-width EMG features."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix, f1_score)
from sklearn.model_selection import LeaveOneGroupOut

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = ROOT / "outputs" / "visuals"
sys.path.insert(0, str(ROOT / "tracks"))
from adapter import Recording, default_baseline
from emg_ninapro import EMGNinaproTrack


def transition_features(windows, fs):
    """Per window/channel: signed least-squares slope, peak rise, half-range width."""
    x = np.asarray(windows, dtype=float)  # n_windows x samples x channels
    n, ns, nc = x.shape
    t = np.arange(ns, dtype=float) / fs
    tc = t - t.mean()
    slope = np.einsum("t,ntc->nc", tc, x) / np.dot(tc, tc)
    max_ix = x.argmax(axis=1)
    peak = x.max(axis=1)
    rise = peak - x[:, 0, :]
    lo = x.min(axis=1)
    threshold = lo + .5 * (peak - lo)
    above = x >= threshold[:, None, :]
    width = np.zeros((n, nc), dtype=float)
    edge_touch = np.zeros((n, nc), dtype=bool)
    for i in range(n):
        for c in range(nc):
            k = int(max_ix[i, c])
            left = right = k
            while left > 0 and above[i, left - 1, c]:
                left -= 1
            while right < ns - 1 and above[i, right + 1, c]:
                right += 1
            width[i, c] = (right - left + 1) / fs
            edge_touch[i, c] = left == 0 or right == ns - 1
    return slope, rise, width, edge_touch


def bootstrap_ci(values, seed=2026, n_boot=20000):
    """Paired subject-level bootstrap CI for mean score delta; descriptive only."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def main():
    track = EMGNinaproTrack()
    # The current cache contains only S1-S10. Explicitly require these records;
    # never load/access reserved S23-S27.
    loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if [r.group for r in records] != [f"S{i}" for i in range(1, 11)]:
        raise RuntimeError("Expected exactly S1-S10 from the development cache")

    base_rows, slope_rows, rise_rows, width_rows, yrows, groups = [], [], [], [], [], []
    edge_touch_fraction = {}
    for rec in records:
        reps = np.asarray(rec.meta["rep"])
        raw = np.asarray(rec.epochs["emg"], dtype=float)
        cal = np.isin(reps, [1, 2])
        score = np.isin(reps, np.arange(3, 11))
        if not cal.any() or not score.any():
            raise ValueError(f"{rec.group}: calibration/scoring repetitions missing")
        # Existing calibrated setting: scale each channel from reps 1-2 only.
        channel_rms = np.sqrt(np.mean(raw[cal] ** 2, axis=(0, 1)))
        channel_rms[channel_rms <= 1e-12] = 1.0
        windows = raw[score] / channel_rms[None, None, :]
        labels = np.asarray(rec.labels)[score]
        cropped = Recording(group=rec.group, fs=rec.fs,
                            epochs={"emg": windows}, labels=labels,
                            meta={**rec.meta, "rep": reps[score], "channel_rms": channel_rms})
        feats, _, _ = track.extract_features(cropped)
        # Match current calibrated model: relative MAV + other 40 features.
        mav = feats[:, 0::5].copy()
        denom = mav.sum(axis=1, keepdims=True)
        feats[:, 0::5] = np.divide(mav, denom, out=np.zeros_like(mav), where=denom > 1e-12)
        slope, rise, width, edge = transition_features(windows, rec.fs)
        base_rows.append(feats); slope_rows.append(slope); rise_rows.append(rise); width_rows.append(width)
        yrows.append(labels); groups.extend([rec.group] * len(labels))
        edge_touch_fraction[rec.group] = float(edge.mean())

    X0 = np.vstack(base_rows)
    S, P, W = np.vstack(slope_rows), np.vstack(rise_rows), np.vstack(width_rows)
    X = {
        "baseline_50": X0,
        "baseline_plus_slope_60": np.column_stack([X0, S]),
        "baseline_plus_peak_width_60": np.column_stack([X0, W]),
        "baseline_plus_both_70": np.column_stack([X0, S, W]),
    }
    y, groups = np.concatenate(yrows), np.asarray(groups)
    classes = np.asarray(track.meta.classes)
    per_subject = {name: {} for name in X}
    all_truth, all_predictions = {name: [] for name in X}, {name: [] for name in X}
    cm = {name: np.zeros((len(classes), len(classes)), dtype=int) for name in X}

    for train_idx, test_idx in LeaveOneGroupOut().split(X0, y, groups):
        subject = str(groups[test_idx][0])
        assert len(set(groups[test_idx])) == 1 and subject not in set(groups[train_idx])
        for name, feature_matrix in X.items():
            model = default_baseline(seed=0, imbalance="balanced")
            model.fit(feature_matrix[train_idx], y[train_idx])
            pred = model.predict(feature_matrix[test_idx])
            per_subject[name][subject] = {
                "n_windows": int(len(test_idx)),
                "macro_f1": float(f1_score(y[test_idx], pred, labels=classes,
                                            average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y[test_idx], pred)),
                "accuracy": float(accuracy_score(y[test_idx], pred)),
                "cohens_kappa": float(cohen_kappa_score(y[test_idx], pred)),
            }
            all_truth[name].extend(y[test_idx].tolist())
            all_predictions[name].extend(pred.tolist())
            cm[name] += confusion_matrix(y[test_idx], pred, labels=classes)
        print(f"Completed calibrated held-out {subject}", flush=True)

    summaries = {}
    for name in X:
        f1s = np.array([per_subject[name][f"S{i}"]["macro_f1"] for i in range(1, 11)])
        bas = np.array([per_subject[name][f"S{i}"]["balanced_accuracy"] for i in range(1, 11)])
        mat = cm[name]
        recalls = np.divide(mat.diagonal(), mat.sum(axis=1), out=np.zeros(len(classes)), where=mat.sum(axis=1) > 0)
        summaries[name] = {
            "mean_subject_macro_f1": float(f1s.mean()),
            "sd_subject_macro_f1": float(f1s.std()),
            "min_subject_macro_f1": float(f1s.min()),
            "max_subject_macro_f1": float(f1s.max()),
            "mean_subject_balanced_accuracy": float(bas.mean()),
            "pooled_macro_f1": float(f1_score(all_truth[name], all_predictions[name],
                                               labels=classes, average="macro", zero_division=0)),
            "per_gesture_pooled_recall": {str(g): float(v) for g, v in zip(classes, recalls)},
            "per_subject": per_subject[name],
            "pooled_confusion_matrix": mat.tolist(),
        }
    comparisons = {}
    base_scores = np.array([per_subject["baseline_50"][f"S{i}"]["macro_f1"] for i in range(1, 11)])
    for name in list(X)[1:]:
        alt = np.array([per_subject[name][f"S{i}"]["macro_f1"] for i in range(1, 11)])
        delta = alt - base_scores
        comparisons[name] = {
            "mean_paired_macro_f1_change": float(delta.mean()),
            "sd_paired_macro_f1_change": float(delta.std()),
            "subjects_improved": int(np.sum(delta > 0)),
            "per_subject_change": {f"S{i}": float(v) for i, v in enumerate(delta, 1)},
            "paired_subject_bootstrap_95pct_ci_for_mean_change": bootstrap_ci(delta),
        }
    # Complete paired bootstrap comparison of candidate variants vs baseline.
    VISUALS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.5, 1]})
    labels_plot = ["Baseline", "+ Slope", "+ Peak width", "+ Both"]
    names = list(X)
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
    xx = np.arange(10)
    for name, label, color in zip(names, labels_plot, colors):
        vals = [per_subject[name][f"S{i}"]["macro_f1"] for i in range(1, 11)]
        axes[0].plot(xx, vals, marker="o", label=label, color=color)
    axes[0].set_xticks(xx, [f"S{i}" for i in range(1, 11)])
    axes[0].set_ylabel("Held-out-subject macro-F1")
    axes[0].set_title("Per-subject gesture recognition"); axes[0].grid(alpha=.25); axes[0].legend()
    delta_names = list(comparisons)
    means = [comparisons[name]["mean_paired_macro_f1_change"] for name in delta_names]
    cis = [comparisons[name]["paired_subject_bootstrap_95pct_ci_for_mean_change"] for name in delta_names]
    lo = [m - ci[0] for m, ci in zip(means, cis)]
    hi = [ci[1] - m for m, ci in zip(means, cis)]
    axes[1].errorbar(np.arange(len(means)), means, yerr=[lo, hi], fmt="o", capsize=5, color="#4C78A8")
    axes[1].axhline(0, color="black", linewidth=.8)
    axes[1].set_xticks(np.arange(len(means)), ["+ Slope", "+ Peak width", "+ Both"])
    axes[1].set_ylabel("Mean paired macro-F1 change\n(95% subject bootstrap CI)")
    axes[1].set_title("Change vs current 50-feature model"); axes[1].grid(axis="y", alpha=.25)
    fig.suptitle("RMS-calibrated subject-held-out evaluation · S1–S10")
    plot = VISUALS / "emg_transition_features_calibrated_loso_s1_s10.png"
    fig.savefig(plot, dpi=180); plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10 only",
        "protocol": "Leave-one-subject-out: train on nine subjects, test on the tenth. Calibrated setting: each subject's repetitions 1-2 determine its own per-channel RMS scale, selected by repetition index; these repetitions are excluded from model training/scoring. Repetitions 3-10 train source-subject folds and score the held-out subject. Held-out scored data never fit the model, feature scaler or feature selection.",
        "task": "Supervised 12-class gesture recognition on each 200 ms window; windows step by 150 ms.",
        "current_model": "50 features: per-channel RMS, waveform length, variance, mean frequency, and relative MAV shares; balanced random forest with 200 trees, seed 0. The supplied pipeline fits its feature scaler on each training fold.",
        "slope": "One signed least-squares trend per channel per 200 ms normalized-envelope window (amplitude/s); positive means generally rising and negative generally falling.",
        "peak_width": "One duration per channel per window for the contiguous segment around the maximum above halfway from that window's min to max; 200 ms boundaries can censor the estimate.",
        "variants": {name: {"feature_count": int(matrix.shape[1]), "summary": summaries[name]} for name, matrix in X.items()},
        "paired_comparisons_vs_baseline": comparisons,
        "peak_width_edge_touch_fraction_per_subject": edge_touch_fraction,
        "plot": str(plot),
        "limitations": "Only S1-S10 are available in the current cache. Results are exploratory and use calibration. S23-S27 were not loaded or used. Bootstrap intervals resample only ten subjects and are descriptive, not a substitute for a final independent holdout.",
    }
    out = HERE / "emg_transition_features_calibrated_loso_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"summaries": {name: {k: v for k, v in d.items() if k in (
        "mean_subject_macro_f1", "sd_subject_macro_f1", "min_subject_macro_f1",
        "max_subject_macro_f1", "mean_subject_balanced_accuracy", "pooled_macro_f1")}
        for name, d in summaries.items()}, "comparisons": comparisons,
        "peak_width_edge_touch_fraction_per_subject": edge_touch_fraction,
        "plot": str(plot), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
