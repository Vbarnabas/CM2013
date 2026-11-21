"""Test within-window EMG activation slopes under strict zero-shot LOSO."""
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


def get_window_slopes(windows, fs):
    """Signed least-squares envelope slope, per window and channel, amplitude/s."""
    x = np.asarray(windows, dtype=float)  # window x sample x channel
    t = np.arange(x.shape[1], dtype=float) / fs
    tc = t - t.mean()
    den = float(np.dot(tc, tc))
    return np.einsum("t,ntc->nc", tc, x) / den


def main():
    track = EMGNinaproTrack()
    loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if [r.group for r in records] != [f"S{i}" for i in range(1, 11)]:
        raise RuntimeError("Expected exactly S1-S10")

    feature_rows, slope_rows, labels, groups = [], [], [], []
    window_counts = {}
    for rec in records:
        reps = np.asarray(rec.meta["rep"])
        keep = np.isin(reps, np.arange(3, 11))
        windows = np.asarray(rec.epochs["emg"])[keep]
        cropped = Recording(group=rec.group, fs=rec.fs,
                            epochs={"emg": windows},
                            labels=np.asarray(rec.labels)[keep],
                            meta={**rec.meta, "rep": reps[keep]})
        feats, labs, _ = track.extract_features(cropped)
        slopes = get_window_slopes(windows, rec.fs)
        feature_rows.append(feats); slope_rows.append(slopes); labels.append(labs)
        groups.extend([rec.group] * len(labs))
        window_counts[rec.group] = int(len(labs))

    X_base = np.vstack(feature_rows)
    X_slope = np.column_stack([X_base, np.vstack(slope_rows)])
    y, groups = np.concatenate(labels), np.asarray(groups)
    variants = {"baseline_50": X_base, "baseline_plus_10_slopes": X_slope}
    classes = np.asarray(track.meta.classes)
    metrics = {name: {} for name in variants}
    all_y, all_pred = {name: [] for name in variants}, {name: [] for name in variants}
    cms = {name: np.zeros((len(classes), len(classes)), dtype=int) for name in variants}

    for train, test in LeaveOneGroupOut().split(X_base, y, groups):
        held = str(groups[test][0])
        assert len(set(groups[test])) == 1 and held not in set(groups[train])
        for name, X in variants.items():
            model = default_baseline(seed=0, imbalance="balanced")
            model.fit(X[train], y[train])
            pred = model.predict(X[test])
            metrics[name][held] = {
                "n_test_windows": int(len(test)),
                "macro_f1": float(f1_score(y[test], pred, labels=classes,
                                            average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(y[test], pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
                "cohens_kappa": float(cohen_kappa_score(y[test], pred)),
            }
            all_y[name].extend(y[test].tolist()); all_pred[name].extend(pred.tolist())
            cms[name] += confusion_matrix(y[test], pred, labels=classes)
        print(f"Completed zero-shot held-out {held}", flush=True)

    summary = {}
    for name in variants:
        vals = np.array([metrics[name][f"S{i}"]["macro_f1"] for i in range(1, 11)])
        summary[name] = {
            "mean_subject_macro_f1": float(vals.mean()),
            "sd_subject_macro_f1": float(vals.std()),
            "min_subject_macro_f1": float(vals.min()),
            "max_subject_macro_f1": float(vals.max()),
            "pooled_macro_f1": float(f1_score(all_y[name], all_pred[name],
                                               labels=classes, average="macro",
                                               zero_division=0)),
            "subjects_improved_vs_baseline": None,
            "per_subject": metrics[name],
            "pooled_confusion_matrix": cms[name].tolist(),
        }
    deltas = {f"S{i}": metrics["baseline_plus_10_slopes"][f"S{i}"]["macro_f1"] -
                       metrics["baseline_50"][f"S{i}"]["macro_f1"]
              for i in range(1, 11)}
    summary["baseline_plus_10_slopes"]["subjects_improved_vs_baseline"] = int(
        sum(d > 0 for d in deltas.values()))

    VISUALS.mkdir(parents=True, exist_ok=True)
    xx = np.arange(10)
    bvals = np.array([metrics["baseline_50"][f"S{i}"]["macro_f1"] for i in range(1, 11)])
    svals = np.array([metrics["baseline_plus_10_slopes"][f"S{i}"]["macro_f1"] for i in range(1, 11)])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [2, 1]})
    axes[0].plot(xx, bvals, "o-", label="Baseline 50 features", color="#4C78A8")
    axes[0].plot(xx, svals, "s-", label="Baseline + channel slopes", color="#F58518")
    axes[0].set_xticks(xx, [f"S{i}" for i in range(1, 11)])
    axes[0].set_ylabel("Held-out-subject macro-F1")
    axes[0].set_title("Per-subject result"); axes[0].grid(alpha=.25); axes[0].legend()
    axes[1].bar(xx, list(deltas.values()), color=["#54A24B" if d >= 0 else "#E45756" for d in deltas.values()])
    axes[1].axhline(0, color="black", linewidth=.8)
    axes[1].set_xticks(xx, [f"S{i}" for i in range(1, 11)])
    axes[1].set_ylabel("Slope features − baseline")
    axes[1].set_title(f"Mean change = {np.mean(list(deltas.values())):+.3f}")
    axes[1].grid(axis="y", alpha=.25)
    fig.suptitle("Zero-shot LOSO · train on 9, test on 1 · no calibration")
    plot = VISUALS / "emg_window_slope_zero_shot_loso_s1_s10.png"
    fig.savefig(plot, dpi=180); plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10 only",
        "protocol": "Strict zero-shot LOSO; each fold trains on nine subjects and scores the tenth. Held-out subject contributes no training examples, calibration, normalization/scaling statistics, feature selection, or tuning. Repetitions 1-2 excluded for all subjects; repetitions 3-10 scored.",
        "windowing": "Supplied EMG track defaults: 200 ms windows, 150 ms step; rectified low-pass envelope at 100 Hz.",
        "normalisation": "No per-subject RMS calibration or test-subject fitted statistics. The supplied model's scaler is fitted on training-fold features only.",
        "transition_feature": "Ten signed least-squares linear slopes, one per channel per 200 ms window, in envelope amplitude/second. Captures whether each channel is rising or falling within the window. No filtering, squaring, moving average, or fiducial detector added.",
        "comparison": "Same windows, labels, balanced random forest (200 trees, seed 0), and LOSO folds. Baseline uses existing 50 per-channel features. Candidate adds 10 slopes, for 60 total; no other feature changes.",
        "n_windows_per_subject": window_counts,
        "summary": summary,
        "per_subject_macro_f1_delta": deltas,
        "plot": str(plot),
        "caution": "Exploratory results on ten development subjects. S23-S27 not loaded or used.",
    }
    out = HERE / "emg_window_slope_zero_shot_loso_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"summary": {n: {k: v for k, v in d.items() if k in (
        "mean_subject_macro_f1", "sd_subject_macro_f1", "min_subject_macro_f1",
        "max_subject_macro_f1", "pooled_macro_f1", "subjects_improved_vs_baseline")}
        for n, d in summary.items()}, "per_subject_macro_f1_delta": deltas,
        "plot": str(plot), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
