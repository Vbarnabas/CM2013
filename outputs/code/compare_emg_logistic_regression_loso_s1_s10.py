"""Compare fold-scaled logistic regression with the supplied RF under LOSO."""
from pathlib import Path
import json
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = HERE.parent / "visuals"
sys.path.insert(0, str(ROOT / "tracks"))
sys.path.insert(0, str(HERE))
from adapter import default_baseline
from compare_emg_feature_selection import prepare_calibrated, CalibratedRelativeMAVTrack


def score_model(model, X, y, groups, labels):
    truth, pred, subjects = [], [], []
    fold_results = []
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        train_subjects, test_subjects = set(groups[train]), set(groups[test])
        assert len(test_subjects) == 1 and not train_subjects.intersection(test_subjects)
        subject = next(iter(test_subjects))
        fitted = clone(model).fit(X[train], y[train])
        p = fitted.predict(X[test])
        truth.extend(y[test]); pred.extend(p); subjects.extend(groups[test])
        fold_results.append({
            "held_out_subject": subject,
            "n_test_windows": int(len(test)),
            "macro_f1": float(f1_score(y[test], p, labels=labels,
                                        average="macro", zero_division=0)),
            "cohens_kappa": float(cohen_kappa_score(y[test], p)),
        })
    truth, pred, subjects = map(np.asarray, (truth, pred, subjects))
    per_subject = {}
    for subject in sorted(set(subjects.tolist()), key=lambda s: int(s[1:])):
        mask = subjects == subject
        per_subject[subject] = {
            "macro_f1": float(f1_score(truth[mask], pred[mask], labels=labels,
                                        average="macro", zero_division=0)),
            "cohens_kappa": float(cohen_kappa_score(truth[mask], pred[mask])),
        }
    scores = np.array([v["macro_f1"] for v in per_subject.values()])
    kappas = np.array([v["cohens_kappa"] for v in per_subject.values()])
    return {
        "pooled_macro_f1": float(f1_score(truth, pred, labels=labels,
                                          average="macro", zero_division=0)),
        "mean_subject_macro_f1": float(scores.mean()),
        "sd_subject_macro_f1": float(scores.std()),
        "subject_macro_f1_range": [float(scores.min()), float(scores.max())],
        "mean_subject_kappa": float(kappas.mean()),
        "per_subject": per_subject,
        "folds": fold_results,
    }


def main():
    track = CalibratedRelativeMAVTrack()
    track.declare_cfg_keys("normalisation", "mav_feature")
    loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected S1-S10; found {len(records)} subjects")
    records = prepare_calibrated(records)
    cfg = {"normalisation": "rms", "mav_feature": "relative",
           "seed": 0, "select": "none", "imbalance": "balanced"}
    X, y, groups = track.build_dataset(records, cfg=cfg)
    labels = np.asarray(track.meta.classes)

    models = {
        "random_forest": default_baseline(seed=0, imbalance="balanced"),
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="lbfgs", max_iter=3000,
                               class_weight="balanced", random_state=0)),
    }
    results = {}
    for name, model in models.items():
        print(f"Running {name}...", flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            results[name] = score_model(model, X, y, groups, labels)
        results[name]["convergence_warnings"] = [str(w.message) for w in caught
                                                  if issubclass(w.category, ConvergenceWarning)]

    VISUALS.mkdir(parents=True, exist_ok=True)
    plot_path = VISUALS / "emg_logistic_regression_vs_rf_loso_s1_s10.png"
    names = list(results)
    means = [results[n]["mean_subject_macro_f1"] for n in names]
    errors = [results[n]["sd_subject_macro_f1"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    bars = ax.bar(["Random forest", "Logistic regression"], means,
                  yerr=errors, capsize=6, color=["#4C78A8", "#F58518"])
    ax.set_ylabel("Mean subject macro-F1 (± SD)")
    ax.set_ylim(0, max(means) + max(errors) + .08)
    ax.set_title("New-subject gesture classification · LOSO · S1–S10")
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in means], padding=4)
    ax.text(.5, -.2, "Error bars show variation across the five held-out subjects.",
            transform=ax.transAxes, ha="center", fontsize=9)
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "features": "same 50 features: calibrated per-channel RMS and relative MAV; repetitions 1-2 calibration, 3-10 scored",
        "validation": "LeaveOneGroupOut by subject; same folds for both classifiers; no subject overlap",
        "class_weights": "balanced for both models, matching supplied baseline setting",
        "logistic_regression": "StandardScaler fit inside each training fold, then multinomial LogisticRegression (lbfgs, max_iter=3000, class_weight=balanced)",
        "results": results,
        "plot": str(plot_path),
        "caution": "Five subjects only; exploratory comparison, not a definitive model choice.",
    }
    out = HERE / "emg_logistic_regression_vs_rf_loso_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"results": results, "plot": str(plot_path), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
