"""Explicit leave-one-subject-out EMG evaluation with gesture recall."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = HERE.parent / "visuals"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tracks"))
from compare_emg_feature_selection import prepare_calibrated, CalibratedRelativeMAVTrack
from adapter import _transform


def per_class_recall(y_true, y_pred, labels):
    scores = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {label: float(score) for label, score in zip(labels, scores)}


def main():
    track = CalibratedRelativeMAVTrack()
    track.declare_cfg_keys("normalisation", "mav_feature")
    records = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in records if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected S1-S10, found {len(records)} subjects")
    records = prepare_calibrated(records)
    cfg = {"normalisation": "rms", "mav_feature": "relative", "select": "none",
           "seed": 0, "imbalance": "balanced"}
    X, y, groups = track.build_dataset(records, cfg=cfg)
    labels = np.asarray(track.meta.classes)
    subjects = sorted(set(groups.tolist()), key=lambda s: int(s[1:]))
    if len(subjects) != 10:
        raise RuntimeError(f"Expected ten subject groups, found {subjects}")

    y_true, y_pred, y_subject = [], [], []
    train_scores, per_subject_f1, fold_details = [], {}, []
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        train_subjects = set(groups[train].tolist())
        test_subjects = set(groups[test].tolist())
        assert len(test_subjects) == 1
        assert not (train_subjects & test_subjects)
        held = next(iter(test_subjects))
        assert np.all(groups[test] == held)
        assert held not in train_subjects

        selector = track.select_features(X[train], y[train], cfg)
        X_train, X_test = _transform(selector, X[train]), _transform(selector, X[test])
        model = clone(track._baseline(cfg)).fit(X_train, y[train])
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        train_f1 = float(f1_score(y[train], train_pred, average="macro", zero_division=0))
        test_f1 = float(f1_score(y[test], test_pred, average="macro", zero_division=0))
        train_scores.append(train_f1)
        per_subject_f1[held] = test_f1
        fold_details.append({
            "held_out_subject": held,
            "training_subjects": sorted(train_subjects, key=lambda s: int(s[1:])),
            "held_out_windows": int(len(test)),
            "train_resubstitution_macro_f1": train_f1,
            "test_macro_f1": test_f1,
            "test_gesture_recall": per_class_recall(y[test], test_pred, labels),
        })
        y_true.extend(y[test]); y_pred.extend(test_pred); y_subject.extend(groups[test])
        cm += confusion_matrix(y[test], test_pred, labels=labels)

    y_true, y_pred, y_subject = map(np.asarray, (y_true, y_pred, y_subject))
    pooled_recall = per_class_recall(y_true, y_pred, labels)
    per_subject_recall = {
        subject: per_class_recall(y_true[y_subject == subject], y_pred[y_subject == subject], labels)
        for subject in subjects
    }
    class_diagnostics = {
        label: {
            "pooled_recall": pooled_recall[label],
            "subjects_with_recall_below_0_10": [
                s for s in subjects if per_subject_recall[s][label] < 0.10
            ],
            "subject_recall_min": min(per_subject_recall[s][label] for s in subjects),
            "subject_recall_max": max(per_subject_recall[s][label] for s in subjects),
        } for label in labels
    }
    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "pipeline": "per-channel RMS calibration from reps 1-2; relative MAV + other 40 original features; no feature selection; balanced 200-tree random forest",
        "scoring_windows": int(len(y)),
        "split": "LeaveOneGroupOut where group is subject ID; one complete subject held out per fold; all its windows/channels stay on the test side as feature rows",
        "split_audit": {
            "folds": len(fold_details),
            "each_fold_holds_one_complete_subject": True,
            "training_test_subject_overlap": False,
            "channels_are_feature_columns_not_split_groups": True,
            "calibration_note": "Held-out subject reps 1-2 provide only unlabeled channel RMS scales, matching the calibrated-use protocol; reps 3-10 are scored and never train the classifier.",
        },
        "pooled_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mean_subject_macro_f1": float(np.mean(list(per_subject_f1.values()))),
        "sd_subject_macro_f1": float(np.std(list(per_subject_f1.values()))),
        "subject_macro_f1_range": [float(min(per_subject_f1.values())), float(max(per_subject_f1.values()))],
        "per_subject_macro_f1": per_subject_f1,
        "mean_train_resubstitution_macro_f1": float(np.mean(train_scores)),
        "per_gesture_recall": pooled_recall,
        "per_subject_gesture_recall": per_subject_recall,
        "class_diagnostics": class_diagnostics,
        "confusion_matrix_true_rows": cm.tolist(),
        "fold_details": fold_details,
    }
    out = HERE / "emg_subject_loso_recall_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))

    VISUALS.mkdir(parents=True, exist_ok=True)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted gesture")
    ax.set_ylabel("True gesture")
    ax.set_title("Leave-one-subject-out confusion matrix\n(calibrated RMS + relative MAV, S1–S10)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > .55 else "black")
    fig.colorbar(im, ax=ax, label="Recall fraction within true gesture")
    png = VISUALS / "emg_subject_loso_confusion_s1_s10.png"
    fig.savefig(png, dpi=170)
    plt.close(fig)
    print(json.dumps({
        "split_audit": report["split_audit"],
        "pooled_macro_f1": report["pooled_macro_f1"],
        "mean_subject_macro_f1": report["mean_subject_macro_f1"],
        "sd_subject_macro_f1": report["sd_subject_macro_f1"],
        "per_gesture_recall": pooled_recall,
        "class_diagnostics": class_diagnostics,
        "mean_train_resubstitution_macro_f1": report["mean_train_resubstitution_macro_f1"],
        "report": str(out), "heatmap": str(png),
    }, indent=2))


if __name__ == "__main__":
    main()
