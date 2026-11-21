"""Rerun the six feature-selection options using strict S1-S10 LOSO folds."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = HERE.parent / "visuals"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tracks"))
from adapter import _transform
from compare_emg_feature_selection import prepare_calibrated, CalibratedRelativeMAVTrack


def main():
    track = CalibratedRelativeMAVTrack()
    track.declare_cfg_keys("normalisation", "mav_feature")
    loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected S1-S10; found {len(records)} subjects")
    records = prepare_calibrated(records)
    base_cfg = {"normalisation": "rms", "mav_feature": "relative", "seed": 0,
                "select": "none", "imbalance": "balanced"}
    X, y, groups = track.build_dataset(records, cfg=base_cfg)
    methods = {
        "None": {"select": "none"},
        "Variance": {"select": "variance"},
        "ANOVA": {"select": "anova", "select_k": 20},
        "Mutual information": {"select": "mutual_info", "select_k": 20},
        "Tree": {"select": "tree"},
        "Lasso": {"select": "lasso", "select_C": 1.0},
    }
    labels = np.asarray(track.meta.classes)
    results = {}
    splits = list(LeaveOneGroupOut().split(X, y, groups))
    for name, options in methods.items():
        print(f"Running {name}...", flush=True)
        cfg = {**base_cfg, **options}
        truth, pred, held, fold_details, n_features = [], [], [], [], []
        for train, test in splits:
            train_subjects, test_subjects = set(groups[train]), set(groups[test])
            assert len(test_subjects) == 1 and not train_subjects.intersection(test_subjects)
            selector = track.select_features(X[train], y[train], cfg)
            X_train, X_test = _transform(selector, X[train]), _transform(selector, X[test])
            model = clone(track._baseline(cfg)).fit(X_train, y[train])
            p = model.predict(X_test)
            subject = next(iter(test_subjects))
            f1 = float(f1_score(y[test], p, labels=labels, average="macro", zero_division=0))
            fold_details.append({"held_out_subject": subject, "macro_f1": f1,
                                 "n_features": int(X_train.shape[1])})
            truth.extend(y[test]); pred.extend(p); held.extend(groups[test])
            n_features.append(X_train.shape[1])
        truth, pred, held = map(np.asarray, (truth, pred, held))
        per_subject = {
            s: float(f1_score(truth[held == s], pred[held == s], labels=labels,
                              average="macro", zero_division=0))
            for s in sorted(set(held.tolist()), key=lambda x: int(x[1:]))
        }
        scores = np.asarray(list(per_subject.values()))
        results[name] = {
            "pooled_macro_f1": float(f1_score(truth, pred, labels=labels,
                                              average="macro", zero_division=0)),
            "mean_subject_macro_f1": float(scores.mean()),
            "sd_subject_macro_f1": float(scores.std()),
            "subject_macro_f1_range": [float(scores.min()), float(scores.max())],
            "per_subject_macro_f1": per_subject,
            "features_per_fold": n_features,
            "fold_details": fold_details,
        }

    VISUALS.mkdir(parents=True, exist_ok=True)
    names = list(results)
    means = [results[name]["mean_subject_macro_f1"] for name in names]
    errors = [results[name]["sd_subject_macro_f1"] for name in names]
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    bars = ax.bar(range(len(names)), means, yerr=errors, capsize=4, color="#4C78A8")
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax.set_ylabel("Mean subject macro-F1 (± SD)")
    ax.set_title("Feature selection comparison · RF · LOSO · S1–S10")
    ax.set_ylim(0, max(means) + max(errors) + .08)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in means], padding=3)
    ax.grid(axis="y", alpha=.2)
    png = VISUALS / "emg_feature_selection_loso_s1_s10.png"
    fig.savefig(png, dpi=180)
    plt.close(fig)
    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "features": "50 calibrated features; per-channel RMS from repetitions 1-2; relative MAV; score repetitions 3-10",
        "classifier": "supplied balanced 200-tree random forest",
        "validation": "LeaveOneGroupOut by subject; feature selector fitted within each training fold",
        "methods": methods,
        "results": results,
        "plot": str(png),
        "caution": "Ten development subjects; exploratory feature-selection screen.",
    }
    out = HERE / "emg_feature_selection_loso_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"summary": {
        n: {"mean_subject_macro_f1": r["mean_subject_macro_f1"],
            "sd_subject_macro_f1": r["sd_subject_macro_f1"],
            "pooled_macro_f1": r["pooled_macro_f1"]}
        for n, r in results.items()}, "plot": str(png), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
