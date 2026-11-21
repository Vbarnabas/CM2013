"""Diagnose gesture recall, subject split spread, and random-window leakage."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = HERE.parent / "visuals"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tracks"))
from compare_emg_feature_selection import prepare_calibrated, CalibratedRelativeMAVTrack
from adapter import _transform


def score_classes(y_true, y_pred, labels):
    recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {label: float(value) for label, value in zip(labels, recall)}


def main():
    track = CalibratedRelativeMAVTrack()
    track.declare_cfg_keys("normalisation", "mav_feature")
    cache = ROOT / "data_cache" / "emg_ninapro"
    loaded = track.load(str(cache), exercise="E1")
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    records = prepare_calibrated(records)
    cfg = {"normalisation": "rms", "mav_feature": "relative", "select": "none",
           "seed": 0, "imbalance": "balanced"}
    X, y, subject = track.build_dataset(records, cfg=cfg)
    labels = np.asarray(track.meta.classes)

    # Honest subject-held-out CV. Also capture each fold's resubstitution score
    # to flag a train/test gap; it is descriptive, not an unbiased estimate.
    honest_true, honest_pred, honest_subject = [], [], []
    train_fold_f1, test_fold_f1 = [], []
    held_subject_f1 = {}
    honest_cm = np.zeros((len(labels), len(labels)), dtype=int)
    for train, test in GroupKFold(n_splits=5).split(X, y, subject):
        selector = track.select_features(X[train], y[train], cfg)
        Xt, Xv = _transform(selector, X[train]), _transform(selector, X[test])
        model = clone(track._baseline(cfg)).fit(Xt, y[train])
        train_pred = model.predict(Xt)
        test_pred = model.predict(Xv)
        train_fold_f1.append(float(f1_score(y[train], train_pred, average="macro", zero_division=0)))
        test_fold_f1.append(float(f1_score(y[test], test_pred, average="macro", zero_division=0)))
        honest_true.extend(y[test]); honest_pred.extend(test_pred); honest_subject.extend(subject[test])
        honest_cm += confusion_matrix(y[test], test_pred, labels=labels)
        for s in sorted(set(subject[test].tolist()), key=lambda x: int(x[1:])):
            mask = subject[test] == s
            held_subject_f1[s] = float(f1_score(y[test][mask], test_pred[mask],
                                                average="macro", zero_division=0))
    honest_true, honest_pred, honest_subject = map(np.asarray, (honest_true, honest_pred, honest_subject))

    # Deliberately invalid comparison: windows from the same person and
    # repetition can appear in train and test. Do not use as a deployment score.
    leak_true, leak_pred = [], []
    for train, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, y):
        selector = track.select_features(X[train], y[train], cfg)
        Xt, Xv = _transform(selector, X[train]), _transform(selector, X[test])
        model = clone(track._baseline(cfg)).fit(Xt, y[train])
        leak_true.extend(y[test]); leak_pred.extend(model.predict(Xv))
    leak_true, leak_pred = np.asarray(leak_true), np.asarray(leak_pred)

    honest_recall = score_classes(honest_true, honest_pred, labels)
    leak_recall = score_classes(leak_true, leak_pred, labels)
    subject_recall = {
        s: score_classes(honest_true[honest_subject == s], honest_pred[honest_subject == s], labels)
        for s in sorted(set(honest_subject.tolist()), key=lambda x: int(x[1:]))
    }
    class_summary = {
        label: {
            "honest_pooled_recall": honest_recall[label],
            "leaky_pooled_recall": leak_recall[label],
            "honest_subject_recall_min": min(r[label] for r in subject_recall.values()),
            "honest_subject_recall_max": max(r[label] for r in subject_recall.values()),
        } for label in labels
    }
    report = {
        "pipeline": "calibrated per-channel RMS, relative MAV, other 40 original features, no selection, balanced 200-tree RF",
        "subjects": sorted(set(subject.tolist()), key=lambda x: int(x[1:])),
        "windows": int(len(y)),
        "validation": "honest 5-fold GroupKFold by subject; two subjects held out each fold",
        "honest_subject_heldout": {
            "pooled_macro_f1": float(f1_score(honest_true, honest_pred, average="macro", zero_division=0)),
            "mean_subject_macro_f1": float(np.mean(list(held_subject_f1.values()))),
            "sd_subject_macro_f1": float(np.std(list(held_subject_f1.values()))),
            "subject_macro_f1_range": [float(min(held_subject_f1.values())), float(max(held_subject_f1.values()))],
            "per_subject_macro_f1": held_subject_f1,
            "per_gesture_recall": honest_recall,
            "per_subject_gesture_recall": subject_recall,
            "confusion_matrix_true_rows": honest_cm.tolist(),
        },
        "deliberately_leaky_random_window_5fold": {
            "pooled_macro_f1": float(f1_score(leak_true, leak_pred, average="macro", zero_division=0)),
            "per_gesture_recall": leak_recall,
            "warning": "Invalid for new-subject deployment; overlapping windows and windows from the same subjects/repetitions cross folds.",
        },
        "train_vs_test": {
            "mean_training_fold_macro_f1_resubstitution": float(np.mean(train_fold_f1)),
            "sd_training_fold_macro_f1": float(np.std(train_fold_f1)),
            "mean_test_fold_macro_f1": float(np.mean(test_fold_f1)),
            "sd_test_fold_macro_f1": float(np.std(test_fold_f1)),
            "note": "Training scores are on the same rows used to fit each fold model, so they are an optimistic overfit diagnostic, not a validation metric.",
        },
        "class_summary": class_summary,
        "gesture_labels": labels.tolist(),
    }
    out_json = HERE / "emg_recall_validation_diagnostic_s1_s10.json"
    out_json.write_text(json.dumps(report, indent=2))

    VISUALS.mkdir(parents=True, exist_ok=True)
    row_sums = honest_cm.sum(axis=1, keepdims=True)
    cm_norm = honest_cm / np.maximum(row_sums, 1)
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    image = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted gesture")
    ax.set_ylabel("True gesture")
    ax.set_title("Held-out-subject confusion matrix\n(calibrated RMS + relative MAV, S1–S10)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.55 else "black", fontsize=7)
    fig.colorbar(image, ax=ax, label="Recall fraction within true gesture")
    out_png = VISUALS / "emg_recall_confusion_s1_s10.png"
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    print(json.dumps({
        "honest": report["honest_subject_heldout"],
        "leaky": report["deliberately_leaky_random_window_5fold"],
        "train_vs_test": report["train_vs_test"],
        "classes": class_summary,
        "report": str(out_json), "heatmap": str(out_png),
    }, indent=2))


if __name__ == "__main__":
    main()
