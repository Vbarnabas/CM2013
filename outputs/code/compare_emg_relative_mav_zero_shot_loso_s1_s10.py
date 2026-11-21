"""Strict zero-shot LOSO comparison: absolute vs relative MAV, S1-S10."""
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


def main():
    track = EMGNinaproTrack()
    loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if [r.group for r in records] != [f"S{i}" for i in range(1, 11)]:
        raise RuntimeError("Expected exactly development subjects S1-S10")

    xs, ys, groups = [], [], []
    window_counts = {}
    for rec in records:
        reps = np.asarray(rec.meta["rep"])
        keep = np.isin(reps, np.arange(3, 11))
        # Exclude calibration repetitions 1-2 for every subject.
        cropped = Recording(group=rec.group, fs=rec.fs,
                            epochs={"emg": np.asarray(rec.epochs["emg"])[keep]},
                            labels=np.asarray(rec.labels)[keep],
                            meta={**rec.meta, "rep": reps[keep]})
        feat, labels, _ = track.extract_features(cropped)
        xs.append(feat); ys.append(labels); groups.extend([rec.group] * len(labels))
        window_counts[rec.group] = int(len(labels))
    X, y, groups = np.vstack(xs), np.concatenate(ys), np.asarray(groups)

    # Replace only the ten absolute MAV columns with per-window shares; keep
    # RMS, waveform length, variance and mean frequency unchanged.
    mav = X[:, 0::5]
    total = mav.sum(axis=1, keepdims=True)
    shares = np.divide(mav, total, out=np.zeros_like(mav), where=total > 1e-12)
    X_relative = X.copy()
    X_relative[:, 0::5] = shares
    variants = {"absolute_mav": X, "relative_mav": X_relative}
    class_labels = np.asarray(track.meta.classes)
    results = {k: {} for k in variants}
    all_true = {k: [] for k in variants}
    all_pred = {k: [] for k in variants}
    confusion = {k: np.zeros((len(class_labels), len(class_labels)), dtype=int)
                 for k in variants}

    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        held = str(groups[test_idx][0])
        assert len(set(groups[test_idx])) == 1
        assert held not in set(groups[train_idx])
        assert set(groups[train_idx]) == {f"S{i}" for i in range(1, 11)
                                          if f"S{i}" != held}
        for name, feature_matrix in variants.items():
            model = default_baseline(seed=0, imbalance="balanced")
            model.fit(feature_matrix[train_idx], y[train_idx])
            pred = model.predict(feature_matrix[test_idx])
            results[name][held] = {
                "n_test_windows": int(len(test_idx)),
                "macro_f1": float(f1_score(y[test_idx], pred, labels=class_labels,
                                            average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(y[test_idx], pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y[test_idx], pred)),
                "cohens_kappa": float(cohen_kappa_score(y[test_idx], pred)),
            }
            all_true[name].extend(y[test_idx].tolist())
            all_pred[name].extend(pred.tolist())
            confusion[name] += confusion_matrix(y[test_idx], pred,
                                                labels=class_labels)
        print(f"Completed zero-shot held-out {held}", flush=True)

    summary = {}
    for name, by_subject in results.items():
        vals = np.array([by_subject[f"S{i}"]["macro_f1"] for i in range(1, 11)])
        summary[name] = {
            "mean_subject_macro_f1": float(vals.mean()),
            "sd_subject_macro_f1": float(vals.std()),
            "min_subject_macro_f1": float(vals.min()),
            "max_subject_macro_f1": float(vals.max()),
            "subjects_improved_vs_absolute": None,
            "pooled_macro_f1": float(f1_score(all_true[name], all_pred[name],
                                               labels=class_labels, average="macro",
                                               zero_division=0)),
            "per_subject": by_subject,
            "pooled_confusion_matrix": confusion[name].tolist(),
        }
    deltas = {f"S{i}": results["relative_mav"][f"S{i}"]["macro_f1"] -
                       results["absolute_mav"][f"S{i}"]["macro_f1"]
              for i in range(1, 11)}
    summary["relative_mav"]["subjects_improved_vs_absolute"] = int(
        sum(v > 0 for v in deltas.values()))

    VISUALS.mkdir(parents=True, exist_ok=True)
    subj = [f"S{i}" for i in range(1, 11)]
    base = np.array([results["absolute_mav"][s]["macro_f1"] for s in subj])
    rel = np.array([results["relative_mav"][s]["macro_f1"] for s in subj])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [2, 1]})
    x = np.arange(10)
    axes[0].plot(x, base, "o-", label="Absolute MAV", color="#4C78A8")
    axes[0].plot(x, rel, "s-", label="Relative MAV", color="#F58518")
    axes[0].set_xticks(x, subj); axes[0].set_ylabel("Held-out-subject macro-F1")
    axes[0].set_title("Per-subject LOSO result"); axes[0].grid(alpha=.25); axes[0].legend()
    delta = rel - base
    axes[1].bar(x, delta, color=["#54A24B" if v >= 0 else "#E45756" for v in delta])
    axes[1].axhline(0, color="black", linewidth=.8)
    axes[1].set_xticks(x, subj); axes[1].set_ylabel("Relative − absolute macro-F1")
    axes[1].set_title(f"Mean change = {delta.mean():+.3f}"); axes[1].grid(axis="y", alpha=.25)
    fig.suptitle("Strict zero-shot LOSO · train on 9 subjects, test the 10th · no calibration")
    plot = VISUALS / "emg_relative_mav_zero_shot_loso_s1_s10.png"
    fig.savefig(plot, dpi=180); plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10 only",
        "protocol": "Strict zero-shot leave-one-subject-out. For each of ten folds, train on the other nine subjects and score the held-out subject. Held-out subject contributes no training examples, calibration, normalization/scaling statistics, feature selection, or tuning. Repetitions 1-2 excluded for all subjects; repetitions 3-10 scored.",
        "windowing": "Supplied track defaults: 200 ms windows, 150 ms step; 10-channel rectified low-pass EMG envelope.",
        "normalisation": "None; no RMS calibration for any subject.",
        "features": "Both variants have 50 features. Relative MAV replaces each channel MAV with its MAV divided by the total MAV across all ten channels in that window; other 40 features are unchanged.",
        "classifier": "Supplied balanced 200-tree random forest; seed 0.",
        "n_windows_per_subject": window_counts,
        "summary": summary,
        "per_subject_relative_minus_absolute_macro_f1": deltas,
        "plot": str(plot),
        "caution": "Ten development subjects; exploratory comparison, not final independent evaluation. S23-S27 were not loaded or used.",
    }
    out = HERE / "emg_relative_mav_zero_shot_loso_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"summary": {k: {a: b for a, b in v.items() if a in
                    ("mean_subject_macro_f1", "sd_subject_macro_f1", "min_subject_macro_f1", "max_subject_macro_f1", "pooled_macro_f1", "subjects_improved_vs_absolute")}
                    for k, v in summary.items()}, "per_subject_relative_minus_absolute_macro_f1": deltas,
                    "plot": str(plot), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
