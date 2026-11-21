"""Compare five learners on the same calibrated features and LOSO folds."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = HERE.parent / "visuals"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tracks"))
from adapter import default_baseline
from compare_emg_feature_selection import prepare_calibrated, CalibratedRelativeMAVTrack
from compare_emg_classifiers_and_heatmap import BalancedDistanceKNN
from compare_emg_logistic_regression_loso_s1_s10 import score_model


def main():
    track = CalibratedRelativeMAVTrack()
    track.declare_cfg_keys("normalisation", "mav_feature")
    loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected S1-S10; found {len(records)} subjects")
    records = prepare_calibrated(records)
    cfg = {"normalisation": "rms", "mav_feature": "relative", "select": "none",
           "seed": 0, "imbalance": "balanced"}
    X, y, groups = track.build_dataset(records, cfg=cfg)
    labels = np.asarray(track.meta.classes)

    models = {
        "Random forest": default_baseline(seed=0, imbalance="balanced"),
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=3000,
                                                 class_weight="balanced", random_state=0)),
        "Linear SVM": make_pipeline(
            StandardScaler(), LinearSVC(C=1.0, class_weight="balanced",
                                        random_state=0, max_iter=5000)),
        "Distance-weighted k-NN (k=7)": make_pipeline(
            StandardScaler(), BalancedDistanceKNN(n_neighbors=7)),
        "Histogram gradient boosting": HistGradientBoostingClassifier(
            max_iter=25, max_leaf_nodes=15, learning_rate=0.1,
            class_weight="balanced", early_stopping=False, random_state=0),
    }
    results = {}
    for name, model in models.items():
        print(f"Running {name}...", flush=True)
        results[name] = score_model(model, X, y, groups, labels)

    VISUALS.mkdir(parents=True, exist_ok=True)
    names = list(results)
    means = [results[name]["mean_subject_macro_f1"] for name in names]
    errors = [results[name]["sd_subject_macro_f1"] for name in names]
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    bars = ax.bar(np.arange(len(names)), means, yerr=errors, capsize=4,
                  color=["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"])
    ax.set_xticks(np.arange(len(names)), names, rotation=20, ha="right")
    ax.set_ylabel("Mean subject macro-F1 (± SD)")
    ax.set_title("Classifier comparison · calibrated features · LOSO · S1–S10")
    ax.set_ylim(0, max(means) + max(errors) + .08)
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in means], padding=3)
    ax.grid(axis="y", alpha=.2)
    png = VISUALS / "emg_classifiers_loso_s1_s10.png"
    fig.savefig(png, dpi=180)
    plt.close(fig)
    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "features": "same 50 features; per-channel RMS calibration from repetitions 1-2, relative MAV, scored repetitions 3-10",
        "validation": "LeaveOneGroupOut by subject; all models use identical folds",
        "imbalance": "Balanced weights where supported; balanced distance-weighted neighbor voting for k-NN",
        "models": {
            "Random forest": "supplied 200-tree baseline",
            "Logistic regression": "standardized inside each fold; lbfgs, max_iter=3000",
            "Linear SVM": "standardized inside each fold; LinearSVC C=1.0, max_iter=5000",
            "Distance-weighted k-NN (k=7)": "standardized inside each fold; distance-weighted and inverse-frequency class-weighted votes",
            "Histogram gradient boosting": "25 iterations, 15 max leaf nodes, learning rate .1; no hyperparameter search",
        },
        "results": results,
        "plot": str(png),
        "caution": "Ten development subjects; exploratory comparison. Hyperparameters were not tuned.",
    }
    out = HERE / "emg_classifiers_loso_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"summary": {
        name: {"mean_subject_macro_f1": value["mean_subject_macro_f1"],
              "sd_subject_macro_f1": value["sd_subject_macro_f1"],
              "pooled_macro_f1": value["pooled_macro_f1"]}
        for name, value in results.items()}, "plot": str(png), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
