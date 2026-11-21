"""Train on S1-S9, then evaluate S10 with no S10 data or calibration."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = ROOT / "outputs" / "visuals"
sys.path.insert(0, str(ROOT / "tracks"))
from adapter import Recording, default_baseline
from emg_ninapro import EMGNinaproTrack


def main():
    track = EMGNinaproTrack()
    records = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in records if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected S1-S10; found {len(records)}")

    xs, ys, groups = [], [], []
    for rec in records:
        reps = np.asarray(rec.meta["rep"])
        keep = np.isin(reps, np.arange(3, 11))
        cropped = Recording(group=rec.group, fs=rec.fs,
                            epochs={"emg": np.asarray(rec.epochs["emg"])[keep]},
                            labels=np.asarray(rec.labels)[keep],
                            meta={**rec.meta, "rep": reps[keep]})
        x, y, _ = track.extract_features(cropped)
        xs.append(x); ys.append(y); groups.extend([rec.group] * len(y))
    X, y, groups = np.vstack(xs), np.concatenate(ys), np.asarray(groups)

    # 50 features, same as baseline, but replace the ten absolute MAVs with
    # per-window shares. No subject-level scaling or calibration is applied.
    mav = X[:, 0::5]
    total = mav.sum(axis=1, keepdims=True)
    shares = np.divide(mav, total, out=np.zeros_like(mav), where=total > 1e-12)
    X_relative = X.copy()
    X_relative[:, 0::5] = shares

    train = groups != "S10"
    test = groups == "S10"
    assert set(groups[train]) == {f"S{i}" for i in range(1, 10)}
    assert set(groups[test]) == {"S10"}
    labels = np.asarray(track.meta.classes)
    models = {"absolute_mav": X, "relative_mav": X_relative}
    results, predictions = {}, {}
    for name, features in models.items():
        model = default_baseline(seed=0, imbalance="balanced")
        model.fit(features[train], y[train])
        pred = model.predict(features[test])
        predictions[name] = pred
        results[name] = {
            "accuracy": float(accuracy_score(y[test], pred)),
            "macro_f1": float(f1_score(y[test], pred, labels=labels,
                                        average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
            "cohens_kappa": float(cohen_kappa_score(y[test], pred)),
            "per_gesture": classification_report(y[test], pred, labels=labels,
                                                   output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(y[test], pred, labels=labels).tolist(),
        }

    VISUALS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, name, title in zip(axes, models, ("Absolute MAV baseline", "Relative MAV shares")):
        cm = np.asarray(results[name]["confusion_matrix"])
        # Row-normalised confusion matrix displays recall per gesture.
        row_sum = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{title}\nmacro-F1={results[name]['macro_f1']:.3f}")
        ax.set_xlabel("Predicted gesture"); ax.set_ylabel("True gesture")
        ax.set_xticks(np.arange(len(labels)), [str(x).replace("g", "") for x in labels], rotation=45)
        ax.set_yticks(np.arange(len(labels)), [str(x).replace("g", "") for x in labels])
    fig.colorbar(im, ax=axes, label="Recall per true gesture", shrink=.85)
    fig.suptitle("Zero-shot S10 · train on S1–S9 · no target-subject calibration")
    plot = VISUALS / "emg_relative_mav_zero_shot_s10_confusion.png"
    fig.savefig(plot, dpi=180); plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1; S1-S9 train, S10 test",
        "protocol": "Strict zero-shot for S10: no S10 samples, labels, or statistics used for training, scaling, feature selection, or calibration. Repetitions 1-2 excluded for every subject; train and score on repetitions 3-10.",
        "windowing": "Supplied EMG track defaults: 200 ms window, 150 ms step, 10-channel rectified low-pass envelope.",
        "normalisation": "None; notably no S10 RMS calibration.",
        "features": "Both versions use 50 features. Relative version replaces each channel's MAV with its MAV divided by total MAV across 10 channels in the same window; other 40 features unchanged.",
        "classifier": "Supplied balanced 200-tree random forest; seed 0.",
        "n_train_windows": int(train.sum()), "n_test_windows": int(test.sum()),
        "test_subject": "S10", "class_labels": labels.tolist(), "results": results,
        "plot": str(plot),
        "caution": "Single held-out subject; exploratory result, not a general estimate. This zero-shot protocol is not directly comparable to the earlier calibrated relative-MAV test.",
    }
    out = HERE / "emg_relative_mav_zero_shot_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"results": {n: {k: v for k, v in r.items() if k in ("accuracy", "macro_f1", "balanced_accuracy", "cohens_kappa")} for n, r in results.items()}, "train_windows": int(train.sum()), "test_windows": int(test.sum()), "plot": str(plot), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
