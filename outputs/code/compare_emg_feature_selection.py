"""Quick, fold-safe feature-selection comparison on the calibrated EMG setup."""
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tracks"))
from adapter import Recording, _transform
from emg_ninapro import EMGNinaproTrack


def prepare_calibrated(records):
    """Use repetitions 1-2 for channel scales; retain only reps 3-10 for CV."""
    out = []
    for rec in records:
        reps = np.asarray(rec.meta["rep"])
        cal = np.isin(reps, [1, 2])
        score = np.isin(reps, np.arange(3, 11))
        if not cal.any() or not score.any():
            raise ValueError(f"{rec.group} lacks calibration or scoring repetitions")
        rms = np.sqrt(np.mean(rec.epochs["emg"][cal] ** 2, axis=(0, 1)))
        rms[rms == 0] = 1.0
        meta = rec.meta.copy()
        meta["rep"] = reps[score]
        meta["channel_rms"] = rms
        out.append(Recording(
            group=rec.group, fs=rec.fs,
            epochs={"emg": rec.epochs["emg"][score]},
            labels=np.asarray(rec.labels)[score], meta=meta))
    return out


class CalibratedRelativeMAVTrack(EMGNinaproTrack):
    def preprocess(self, rec, cfg=None):
        cfg = self._cfg(cfg)
        if cfg.get("normalisation", "rms") != "rms":
            raise ValueError("This comparison is for the calibrated RMS pipeline.")
        epochs = rec.epochs.copy()
        epochs["emg"] = epochs["emg"] / rec.meta["channel_rms"]
        return rec.replace_epochs(epochs)

    def extract_features(self, rec, cfg=None):
        X, y, group = super().extract_features(rec, cfg)
        cfg = self._cfg(cfg)
        if cfg.get("mav_feature", "relative") == "relative":
            mav = X[:, 0::5].copy()
            total = mav.sum(axis=1, keepdims=True)
            total[total == 0] = 1.0
            X[:, 0::5] = mav / total
        return X, y, group


def main():
    track = CalibratedRelativeMAVTrack()
    track.declare_cfg_keys("normalisation", "mav_feature")
    cache = ROOT / "data_cache" / "emg_ninapro"
    loaded = track.load(str(cache), exercise="E1")
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected cached S1-S10 data; found {len(records)} subjects.")
    records = prepare_calibrated(records)

    methods = {
        "none": {},
        "variance": {"select": "variance"},
        "anova": {"select": "anova", "select_k": 20},
        "mutual_info": {"select": "mutual_info", "select_k": 20},
        "tree": {"select": "tree"},
        "lasso": {"select": "lasso", "select_C": 1.0},
    }
    X, y, groups = track.build_dataset(records, cfg={
        "normalisation": "rms", "mav_feature": "relative"})
    # Quick subject-independent screen: five fixed GroupKFold splits, reused by
    # every option. Fit each selector inside its training fold.
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    all_results = {}
    for name, selection in methods.items():
        cfg = {"normalisation": "rms", "mav_feature": "relative",
               "seed": 0, "select": "none", "imbalance": "balanced", **selection}
        print(f"Running {name}...", flush=True)
        truth, pred, held_subject = [], [], []
        counts = []
        for train_idx, test_idx in folds:
            selector = track.select_features(X[train_idx], y[train_idx], cfg)
            X_train = _transform(selector, X[train_idx])
            X_test = _transform(selector, X[test_idx])
            model = clone(track._baseline(cfg)).fit(X_train, y[train_idx])
            fold_pred = model.predict(X_test)
            truth.extend(y[test_idx]); pred.extend(fold_pred); held_subject.extend(groups[test_idx])
            counts.append(int(X_train.shape[1]))
        truth, pred, held_subject = map(np.asarray, (truth, pred, held_subject))
        per_subject = {
            s: float(f1_score(truth[held_subject == s], pred[held_subject == s],
                              average="macro", zero_division=0))
            for s in sorted(set(held_subject.tolist()), key=lambda x: int(x[1:]))
        }
        scores = np.asarray(list(per_subject.values()))
        all_results[name] = {
            "cfg": cfg,
            "new_subject": {
                "pooled_macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
                "mean_subject_macro_f1": float(scores.mean()),
                "sd_subject_macro_f1": float(scores.std()),
                "min_subject_macro_f1": float(scores.min()),
                "max_subject_macro_f1": float(scores.max()),
                "per_subject_macro_f1": per_subject,
            },
            "selected_feature_count_per_fold": counts,
            "selector_notes": list(track.notes or []),
        }

    # Produce compact metric summaries and paired deltas against no selection.
    summary = {}
    for name, result in all_results.items():
        summary[name] = result["new_subject"]
        if name != "none":
            summary[name]["delta_mean_subject_macro_f1_vs_none"] = (
                summary[name]["mean_subject_macro_f1"] -
                summary["none"]["mean_subject_macro_f1"])

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "scoring_windows": int(sum(len(r.labels) for r in records)),
        "features": "50 features; calibrated per-channel RMS plus relative MAV",
        "classifier": "supplied 200-tree random forest, seed 0, balanced class weights",
        "feature_selection": {
            "none": "all features",
            "variance": "remove zero-variance features",
            "anova": "SelectKBest, k=20",
            "mutual_info": "SelectKBest, k=20",
            "tree": "SelectFromModel random forest, median importance threshold",
            "lasso": "L1 LinearSVC, C=1.0",
        },
        "validation": {
            "mode": "new-subject only; 5-fold GroupKFold by subject on S1-S10 (two subjects held out per fold)",
            "calibration": "repetitions 1-2 only; scores/train use repetitions 3-10",
            "leakage_control": "selector is fitted by the project evaluator on each training fold only",
        },
        "summary": summary,
        "details": all_results,
        "caution": "Quick exploratory screen on ten development subjects. Uses fixed 5-fold subject GroupKFold rather than the notebook's 10-fold LOSO, so do not compare score levels directly with earlier results. Selector hyperparameters use project defaults; treat this as screening, not final performance.",
    }
    output = HERE / "emg_feature_selection_comparison_s1_s10.json"
    output.write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({"scoring_windows": report["scoring_windows"],
                      "summary": summary, "report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
