"""Gesture/channel activation heatmap and controlled classifier comparison."""
from pathlib import Path
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parents[1]
VISUALS_DIR = CODE_DIR.parent / "visuals"
sys.path.insert(0, str(ROOT / "tracks"))
from emg_ninapro import EMGNinaproTrack


class BalancedDistanceKNN(BaseEstimator, ClassifierMixin):
    """Distance-weighted k-NN with inverse-frequency class vote weights."""
    def __init__(self, n_neighbors=7):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.knn_ = KNeighborsClassifier(n_neighbors=self.n_neighbors,
                                         weights="distance")
        self.knn_.fit(X, y)
        self.classes_ = self.knn_.classes_
        self.y_fit_ = np.asarray(y)
        counts = np.array([(np.asarray(y) == c).sum() for c in self.classes_], dtype=float)
        self.class_weight_ = len(y) / (len(self.classes_) * counts)
        return self

    def predict(self, X):
        dists, idx = self.knn_.kneighbors(X)
        votes = np.zeros((len(X), len(self.classes_)), dtype=float)
        w = 1.0 / np.maximum(dists, 1e-10)
        for ci, c in enumerate(self.classes_):
            votes[:, ci] = (w * (self.y_fit_[idx] == c) * self.class_weight_[ci]).sum(axis=1)
        return self.classes_[votes.argmax(axis=1)]


def make_models(track):
    return {
        "Random Forest (supplied baseline)": track._baseline({"seed": 0, "imbalance": "balanced"}),
        "Balanced distance-weighted k-NN (k=7)": make_pipeline(
            StandardScaler(), BalancedDistanceKNN(n_neighbors=7)),
        "Linear SVM (class-weight balanced)": make_pipeline(
            StandardScaler(), LinearSVC(C=1.0, class_weight="balanced",
                                        random_state=0, max_iter=5000)),
        "Histogram gradient boosting (balanced)": HistGradientBoostingClassifier(
            max_iter=25, max_leaf_nodes=15, learning_rate=0.1,
            class_weight="balanced", early_stopping=False, random_state=0),
    }


def eval_model(model, X, y, subject, rep, mode):
    truth, pred, held = [], [], []
    if mode == "new_subject":
        splits = LeaveOneGroupOut().split(X, y, subject)
        for tr, te in splits:
            fitted = clone(model).fit(X[tr], y[tr])
            pred.extend(fitted.predict(X[te])); truth.extend(y[te]); held.extend([subject[te][0]] * len(te))
    else:
        for s in sorted(set(subject.tolist())):
            ids = np.flatnonzero(subject == s)
            folds = GroupKFold(n_splits=min(5, len(np.unique(rep[ids])))).split(
                X[ids], y[ids], rep[ids])
            for tr0, te0 in folds:
                tr, te = ids[tr0], ids[te0]
                fitted = clone(model).fit(X[tr], y[tr])
                pred.extend(fitted.predict(X[te])); truth.extend(y[te]); held.extend([s] * len(te))
    truth, pred, held = map(np.asarray, (truth, pred, held))
    by_subject = {}
    for s in sorted(set(held.tolist())):
        m = held == s
        by_subject[s] = {
            "macro_f1": float(f1_score(truth[m], pred[m], average="macro", zero_division=0)),
            "cohens_kappa": float(cohen_kappa_score(truth[m], pred[m])),
        }
    f1s = np.array([r["macro_f1"] for r in by_subject.values()])
    kappas = np.array([r["cohens_kappa"] for r in by_subject.values()])
    return {
        "pooled_macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "mean_subject_macro_f1": float(f1s.mean()), "sd_subject_macro_f1": float(f1s.std()),
        "subject_macro_f1_range": [float(f1s.min()), float(f1s.max())],
        "mean_subject_kappa": float(kappas.mean()), "sd_subject_kappa": float(kappas.std()),
        "per_subject": by_subject,
    }


def make_heatmap(recs, outdir):
    subjects = {}
    for rec in recs:
        wins = rec.epochs["emg"]
        # RMS per window/channel; aggregate windows by gesture.
        rms = np.sqrt(np.mean(wins ** 2, axis=1))
        subjects[rec.group] = np.vstack([
            np.mean(rms[np.asarray(rec.labels) == f"g{g:02d}"], axis=0)
            for g in range(1, 13)
        ])
    # Z-score each channel across the 12 gestures separately within each subject.
    standardized = {}
    for s, values in subjects.items():
        mu = values.mean(axis=0, keepdims=True)
        sd = values.std(axis=0, keepdims=True)
        standardized[s] = (values - mu) / np.where(sd > 1e-12, sd, 1.0)
    group_mean = np.mean(list(standardized.values()), axis=0)
    all_values = [group_mean, *standardized.values()]
    vmax = max(1.0, float(np.percentile(np.abs(np.concatenate([x.ravel() for x in all_values])), 98)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    images = []
    panels = [(axes.flat[0], "Across-subject mean", group_mean)]
    panels.extend((axes.flat[i + 1], s, standardized[s]) for i, s in enumerate(standardized))
    for ax, title, z in panels:
        im = ax.imshow(z, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       interpolation="nearest")
        images.append(im)
        ax.set_title(title)
        ax.set_xticks(range(10), [str(i) for i in range(1, 11)])
        ax.set_yticks(range(12), [f"g{i:02d}" for i in range(1, 13)])
        ax.set_xlabel("Channel")
        ax.set_ylabel("Gesture label")
    cbar = fig.colorbar(images[0], ax=axes[:2, :].ravel().tolist(), shrink=.82)
    cbar.set_label("Within-subject channel z-score of mean RMS")
    fig.suptitle("Ninapro DB1 E1 · gesture × channel activation pattern\n"
                 "Per-subject standardized RMS; rows are g01–g12", fontsize=15)
    fig.savefig(outdir / "emg_gesture_channel_rms_heatmap_s1_s5.png", dpi=170)
    plt.close(fig)
    return {
        "meaning": "Each cell is mean window RMS for one gesture/channel, z-scored across gestures within that subject and channel; group panel averages these subject-level z-scores.",
        "raw_mean_rms_by_subject_gesture_channel": {s: values.tolist() for s, values in subjects.items()},
        "standardized_mean_rms_by_subject_gesture_channel": {s: z.tolist() for s, z in standardized.items()},
        "group_mean_standardized_rms": group_mean.tolist(),
    }


def main():
    outdir = VISUALS_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    track = EMGNinaproTrack()
    recs = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    recs = sorted([r for r in recs if int(r.group[1:]) <= 5], key=lambda r: int(r.group[1:]))
    X, y, subject, rep = track._build(recs)
    models = make_models(track)
    heatmap = make_heatmap(recs, outdir)
    (CODE_DIR / "emg_gesture_channel_rms_heatmap_values.json").write_text(json.dumps(heatmap, indent=2))
    results = {mode: {name: eval_model(model, X, y, subject, rep, mode)
                      for name, model in models.items()}
               for mode in ("within_subject", "new_subject")}

    report = {
        "dataset": "Ninapro DB1 E1 (Exercise A), S1-S5; cached recordings",
        "windows": int(len(y)), "subjects": sorted(set(subject.tolist())),
        "features": "same supplied 50 original features per window (MAV, RMS, waveform length, variance, mean-frequency)",
        "classifier_comparison_count": len(models),
        "model_notes": {
            "Random Forest (supplied baseline)": "project default: 200 trees, balanced class weights, seed 0",
            "Balanced distance-weighted k-NN (k=7)": "standardized within fold; neighbor votes weighted by inverse training class frequency",
            "Linear SVM (class-weight balanced)": "standardized within fold; C=1.0; balanced class weights",
            "Histogram gradient boosting (balanced)": "25 iterations, 15 max leaf nodes, balanced class weights, early stopping off; no hyperparameter search (kept compact for runtime)",
        },
        "validation": {
            "within_subject": "GroupKFold by repetition separately within each subject",
            "new_subject": "LeaveOneGroupOut by subject",
            "preprocessing": "KNN/SVM scaling is fit inside each training fold; all features use the same folds and labels.",
        },
        "results": results,
        "heatmap": "../visuals/emg_gesture_channel_rms_heatmap_s1_s5.png",
        "heatmap_interpretation": heatmap["meaning"],
        "caution": "Only five subjects; compare per-subject spread, and treat these scores as exploratory rather than a definitive winner. The features come from the supplied rectified low-pass envelope.",
    }
    (CODE_DIR / "emg_classifier_comparison_s1_s5.json").write_text(json.dumps(report, indent=2))

    print(json.dumps({
        "windows": len(y),
        "results": {mode: {name: {"mean_subject_macro_f1": v["mean_subject_macro_f1"],
                                  "sd_subject_macro_f1": v["sd_subject_macro_f1"],
                                  "range": v["subject_macro_f1_range"],
                                  "mean_subject_kappa": v["mean_subject_kappa"]}
                           for name, v in table.items()} for mode, table in results.items()},
        "heatmap": str(VISUALS_DIR / "emg_gesture_channel_rms_heatmap_s1_s5.png"),
        "report": str(CODE_DIR / "emg_classifier_comparison_s1_s5.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
