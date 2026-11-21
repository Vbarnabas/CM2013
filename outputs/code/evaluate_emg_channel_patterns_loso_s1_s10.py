"""Test whether 10-channel gesture activation patterns predict gestures in a held-out subject."""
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
sys.path.insert(0, str(ROOT / "tracks"))
sys.path.insert(0, str(HERE))
from adapter import default_baseline
from emg_ninapro import EMGNinaproTrack
from compare_emg_feature_selection import prepare_calibrated, CalibratedRelativeMAVTrack


def main():
    track = EMGNinaproTrack()
    records = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in records if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected S1-S10; found {len(records)} subjects")
    labels = np.asarray(track.meta.classes)
    subject_list = [r.group for r in records]

    features = {"raw_channel_MAV": ([], [], []),
                "calibration_RMS_scaled_MAV": ([], [], []),
                "relative_channel_MAV_shares": ([], [], [])}
    profiles = {}
    n_scored = {}
    for rec in records:
        emg = np.asarray(rec.epochs["emg"], dtype=float)  # window x sample x channel
        y = np.asarray(rec.labels)
        reps = np.asarray(rec.meta["rep"])
        cal = np.isin(reps, [1, 2])
        scored = np.isin(reps, np.arange(3, 11))
        if not cal.any() or not scored.any():
            raise ValueError(f"{rec.group} lacks calibration or scoring repetitions")
        calibration_rms = np.sqrt(np.mean(emg[cal] ** 2, axis=(0, 1)))
        calibration_rms[calibration_rms < 1e-12] = 1.0

        mav = np.mean(np.abs(emg[scored]), axis=1)
        ys = y[scored]
        subject = np.full(len(ys), rec.group)
        normalized = mav / calibration_rms[None, :]
        totals = mav.sum(axis=1, keepdims=True)
        relative = mav / np.maximum(totals, 1e-12)
        for name, X in [("raw_channel_MAV", mav),
                        ("calibration_RMS_scaled_MAV", normalized),
                        ("relative_channel_MAV_shares", relative)]:
            xs, lab, groups = features[name]
            xs.append(X); lab.append(ys); groups.append(subject)
        n_scored[rec.group] = int(len(ys))
        profiles[rec.group] = np.vstack([
            mav[ys == gesture].mean(axis=0) for gesture in labels
        ])

    model_base = default_baseline(seed=0, imbalance="balanced")
    results = {}
    for name, (xs, ys, gs) in features.items():
        X, y, groups = np.vstack(xs), np.concatenate(ys), np.concatenate(gs)
        pred, truth, held = [], [], []
        per_subject = {}
        fold_audit = []
        for train, test in LeaveOneGroupOut().split(X, y, groups):
            train_subjects, test_subjects = set(groups[train]), set(groups[test])
            assert len(test_subjects) == 1 and not (train_subjects & test_subjects)
            s = next(iter(test_subjects))
            fitted = clone(model_base).fit(X[train], y[train])
            p = fitted.predict(X[test])
            truth.extend(y[test]); pred.extend(p); held.extend(groups[test])
            per_subject[s] = float(f1_score(y[test], p, average="macro", zero_division=0))
            fold_audit.append({"held_out_subject": s, "train_subjects": sorted(train_subjects),
                               "test_windows": int(len(test))})
        truth, pred, held = map(np.asarray, (truth, pred, held))
        recalls = recall_score(truth, pred, labels=labels, average=None, zero_division=0)
        cm = confusion_matrix(truth, pred, labels=labels)
        results[name] = {
            "pooled_macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
            "mean_subject_macro_f1": float(np.mean(list(per_subject.values()))),
            "sd_subject_macro_f1": float(np.std(list(per_subject.values()))),
            "subject_macro_f1_range": [float(min(per_subject.values())), float(max(per_subject.values()))],
            "per_subject_macro_f1": per_subject,
            "per_gesture_pooled_recall": {g: float(v) for g, v in zip(labels, recalls)},
            "confusion_matrix_true_rows": cm.tolist(),
            "fold_audit": fold_audit,
        }

    # Matched reference: the notebook's selected 50-feature pipeline, same
    # subjects, scoring repetitions, calibration protocol, and LOSO folds.
    full_track = CalibratedRelativeMAVTrack()
    full_track.declare_cfg_keys("normalisation", "mav_feature")
    full_recs = prepare_calibrated(records)
    cfg = {"normalisation": "rms", "mav_feature": "relative", "select": "none",
           "seed": 0, "imbalance": "balanced"}
    X50, y50, groups50 = full_track.build_dataset(full_recs, cfg=cfg)
    pred50, truth50, held50 = [], [], []
    subj_f1_50 = {}
    for train, test in LeaveOneGroupOut().split(X50, y50, groups50):
        train_subjects, test_subjects = set(groups50[train]), set(groups50[test])
        assert len(test_subjects) == 1 and not (train_subjects & test_subjects)
        subject = next(iter(test_subjects))
        fitted = clone(model_base).fit(X50[train], y50[train])
        p = fitted.predict(X50[test])
        pred50.extend(p); truth50.extend(y50[test]); held50.extend(groups50[test])
        subj_f1_50[subject] = float(f1_score(y50[test], p, average="macro", zero_division=0))
    truth50, pred50, held50 = map(np.asarray, (truth50, pred50, held50))
    recall50 = recall_score(truth50, pred50, labels=labels, average=None, zero_division=0)
    cm50 = confusion_matrix(truth50, pred50, labels=labels)
    results["full_50_feature_calibrated_relative_MAV_reference"] = {
        "pooled_macro_f1": float(f1_score(truth50, pred50, average="macro", zero_division=0)),
        "mean_subject_macro_f1": float(np.mean(list(subj_f1_50.values()))),
        "sd_subject_macro_f1": float(np.std(list(subj_f1_50.values()))),
        "subject_macro_f1_range": [float(min(subj_f1_50.values())), float(max(subj_f1_50.values()))],
        "per_subject_macro_f1": subj_f1_50,
        "per_gesture_pooled_recall": {g: float(v) for g, v in zip(labels, recall50)},
        "confusion_matrix_true_rows": cm50.tolist(),
        "fold_audit": "Same S1-S10 LOSO folds; calibrated RMS from repetitions 1-2; score repetitions 3-10.",
    }

    # Heatmap: all 12 gestures against the 10 raw-amplitude channel patterns.
    VISUALS.mkdir(parents=True, exist_ok=True)
    panels = [(s, profiles[s]) for s in subject_list]
    group_profile = np.mean([profiles[s] for s in subject_list], axis=0)
    panels.append(("Across-subject mean", group_profile))
    vmax = max(float(x.max()) for _, x in panels)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, (title, values) in zip(axes.flat, panels):
        image = ax.imshow(values, aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks(range(10), [str(i) for i in range(1, 11)])
        ax.set_yticks(range(12), [f"G{i}" for i in range(1, 13)])
        ax.set_xlabel("Channel")
        ax.set_ylabel("Gesture")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Mean channel MAV (raw dataset units)", shrink=.9)
    fig.suptitle("Gesture × channel activation · scoring repetitions 3–10 · raw amplitudes")
    heatmap_path = VISUALS / "emg_all_gesture_channel_profiles_raw_s1_s10.png"
    fig.savefig(heatmap_path, dpi=170)
    plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "scoring_windows_per_subject": n_scored,
        "features": {
            "raw_channel_MAV": "mean absolute envelope amplitude per channel and 200 ms window, no amplitude normalization",
            "calibration_RMS_scaled_MAV": "same channel MAV divided by each subject/channel RMS from calibration repetitions 1-2",
            "relative_channel_MAV_shares": "per-window channel MAV divided by total MAV across all ten channels",
        },
        "classifier": "supplied 200-tree random forest, seed 0, balanced class weights",
        "validation": {
            "method": "LeaveOneGroupOut by subject; one subject completely held out per fold",
            "calibration": "repetitions 1-2 used only for per-channel RMS scales in the scaled variant",
            "scoring": "repetitions 3-10",
            "split_audit": "all windows from each test subject stay in test; no subject overlap between train and test",
        },
        "results": results,
        "raw_gesture_channel_profiles": {s: x.tolist() for s, x in profiles.items()},
        "heatmap": str(heatmap_path),
        "caution": "Five subjects only; exploratory. This tests window-level channel patterns, while the preceding line graph averages full gesture traces over repetitions. No channel reordering was applied.",
    }
    out = HERE / "emg_channel_pattern_recognition_loso_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"results": results,
                      "heatmap": str(heatmap_path), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
