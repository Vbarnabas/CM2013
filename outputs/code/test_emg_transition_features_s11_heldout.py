"""S11-only held-out test for slope/peak-width features; train on S1-S10."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix,
                             f1_score, recall_score)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data_cache" / "emg_ninapro"
VISUALS = ROOT / "outputs" / "visuals"
sys.path.insert(0, str(ROOT / "tracks"))
from adapter import Recording, default_baseline
from emg_ninapro import EMGNinaproTrack


def read_subject(subject, track):
    """Use only this subject's E1 file; do not invoke an all-subject loader."""
    mat = DATA / f"{subject}_A1_E1.mat"
    if not mat.exists():
        raise FileNotFoundError(mat)
    d = loadmat(mat)
    emg = np.asarray(d["emg"], dtype=float)
    lab = np.asarray(d["restimulus"]).ravel()
    rep = np.asarray(d["rerepetition"]).ravel()
    win, labels, reps = 20, [], []
    windows = []
    gestures = {int(g[1:]) for g in track.meta.classes}
    step = 15
    for start in range(0, len(emg) - win + 1, step):
        lw = lab[start:start + win]
        rw = rep[start:start + win]
        g = int(lw[0])
        if g in gestures and np.all(lw == g) and np.all(rw == rw[0]) and rw[0] > 0:
            windows.append(emg[start:start + win])
            labels.append(f"g{g:02d}")
            reps.append(int(rw[0]))
    return Recording(group=subject, fs=100.0,
                     epochs={"emg": np.asarray(windows)},
                     labels=np.asarray(labels), meta={"rep": np.asarray(reps)})


def make_features(rec, track):
    reps = np.asarray(rec.meta["rep"])
    raw = np.asarray(rec.epochs["emg"], dtype=float)
    cal = np.isin(reps, [1, 2])
    score = np.isin(reps, np.arange(3, 11))
    if not cal.any() or not score.any():
        raise ValueError(f"{rec.group}: missing calibration/scoring repetitions")
    # S11's reps 1-2 are used only for its declared, label-free calibration.
    scale = np.sqrt(np.mean(raw[cal] ** 2, axis=(0, 1)))
    scale[scale <= 1e-12] = 1.0
    windows = raw[score] / scale[None, None, :]
    labs = np.asarray(rec.labels)[score]
    cropped = Recording(group=rec.group, fs=rec.fs,
                        epochs={"emg": windows}, labels=labs,
                        meta={**rec.meta, "rep": reps[score], "channel_rms": scale})
    X, _, _ = track.extract_features(cropped)
    mav = X[:, 0::5].copy()
    total = mav.sum(axis=1, keepdims=True)
    X[:, 0::5] = np.divide(mav, total, out=np.zeros_like(mav), where=total > 1e-12)

    n, ns, nc = windows.shape
    t = np.arange(ns) / rec.fs
    tc = t - t.mean()
    slope = np.einsum("t,ntc->nc", tc, windows) / np.dot(tc, tc)
    max_ix = windows.argmax(axis=1)
    peak = windows.max(axis=1)
    rise = peak - windows[:, 0, :]
    low = windows.min(axis=1)
    threshold = low + .5 * (peak - low)
    above = windows >= threshold[:, None, :]
    width = np.zeros((n, nc), dtype=float)
    edge_touch = np.zeros((n, nc), dtype=bool)
    for i in range(n):
        for c in range(nc):
            k = int(max_ix[i, c]); left = right = k
            while left > 0 and above[i, left - 1, c]: left -= 1
            while right < ns - 1 and above[i, right + 1, c]: right += 1
            width[i, c] = (right - left + 1) / rec.fs
            edge_touch[i, c] = left == 0 or right == ns - 1
    return X, slope, width, labs, float(edge_touch.mean()), int(cal.sum()), int(score.sum())


def main():
    track = EMGNinaproTrack()
    train_subjects = [f"S{i}" for i in range(1, 11)]
    test_subject = "S11"
    records = {s: read_subject(s, track) for s in train_subjects + [test_subject]}
    prepared = {s: make_features(rec, track) for s, rec in records.items()}

    train_X, train_slope, train_width, train_y = [], [], [], []
    for s in train_subjects:
        X, slope, width, y, _, _, _ = prepared[s]
        train_X.append(X); train_slope.append(slope); train_width.append(width); train_y.append(y)
    test_X, test_slope, test_width, test_y, edge_fraction, _, n_test = prepared[test_subject]
    X0, S, W, ytrain = np.vstack(train_X), np.vstack(train_slope), np.vstack(train_width), np.concatenate(train_y)
    variants = {
        "baseline_50": (X0, test_X),
        "baseline_plus_slope_60": (np.column_stack([X0, S]), np.column_stack([test_X, test_slope])),
        "baseline_plus_peak_width_60": (np.column_stack([X0, W]), np.column_stack([test_X, test_width])),
        "baseline_plus_both_70": (np.column_stack([X0, S, W]), np.column_stack([test_X, test_slope, test_width])),
    }
    classes = np.asarray(track.meta.classes)
    results = {}
    cms = {}
    for name, (xtrain, xtest) in variants.items():
        model = default_baseline(seed=0, imbalance="balanced")
        model.fit(xtrain, ytrain)  # no S11 examples/statistics enter this fit
        pred = model.predict(xtest)
        cm = confusion_matrix(test_y, pred, labels=classes)
        cms[name] = cm.tolist()
        results[name] = {
            "n_test_windows": int(len(test_y)),
            "macro_f1": float(f1_score(test_y, pred, labels=classes,
                                        average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(test_y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(test_y, pred)),
            "cohens_kappa": float(cohen_kappa_score(test_y, pred)),
            "per_gesture_recall": {str(g): float(v) for g, v in zip(
                classes, recall_score(test_y, pred, labels=classes,
                                      average=None, zero_division=0))},
            "confusion_matrix": cm.tolist(),
        }
        print(f"Completed S11 test variant: {name}", flush=True)

    VISUALS.mkdir(parents=True, exist_ok=True)
    names = list(variants)
    plot_labels = ["Baseline", "+ Slope", "+ Peak width", "+ Both"]
    colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    f1s = [results[n]["macro_f1"] for n in names]
    bas = [results[n]["balanced_accuracy"] for n in names]
    x = np.arange(4); w = .36
    axes[0].bar(x-w/2, f1s, w, label="Macro-F1", color="#4C78A8")
    axes[0].bar(x+w/2, bas, w, label="Balanced accuracy", color="#F58518")
    axes[0].set_xticks(x, plot_labels, rotation=15, ha="right")
    axes[0].set_ylim(0, max(max(f1s),max(bas))+.08)
    axes[0].set_title("S11 held-out metrics"); axes[0].legend(); axes[0].grid(axis="y",alpha=.2)
    for j, (n, label, color) in enumerate(zip(names, plot_labels, colors)):
        recall = list(results[n]["per_gesture_recall"].values())
        axes[1].plot(np.arange(len(classes)), recall, marker="o", label=label, color=color)
    axes[1].set_xticks(np.arange(len(classes)), [str(c).replace("g","") for c in classes])
    axes[1].set_xlabel("Gesture"); axes[1].set_ylabel("Recall")
    axes[1].set_title("S11 per-gesture recall"); axes[1].legend(); axes[1].grid(alpha=.25)
    fig.suptitle("S11 test only · trained on S1–S10 · RMS calibration from S11 reps 1–2")
    plot = VISUALS / "emg_transition_features_s11_heldout.png"
    fig.savefig(plot,dpi=180); plt.close(fig)

    delta = {name: float(results[name]["macro_f1"] - results["baseline_50"]["macro_f1"])
             for name in names[1:]}
    report = {
        "dataset": "Ninapro DB1 E1; training S1-S10, held-out test subject S11",
        "protocol": "S11 is excluded from all model fitting, train-fold scaling, feature selection and tuning. This matches the calibrated evaluation: S11 repetitions 1-2 are used only to calculate per-channel RMS calibration scales; repetitions 3-10 are scored. S1-S10 use reps1-2 for their own calibration and reps3-10 for training. No S11 label or scored-window statistic is used for fitting.",
        "interpretation": "This is a calibrated held-out-subject test, not strict zero-shot. If no S11 information including calibration is allowed, this is not the appropriate protocol.",
        "model": "Same supplied balanced 200-tree random forest, seed 0, 50 baseline features (per-channel RMS, waveform length, variance, mean frequency and relative MAV shares). Scaler is fitted on training subjects only.",
        "added_features": "One signed least-squares envelope slope per channel/window; and/or one local half-height contiguous width per channel/window. All windows are 200 ms with 150 ms step.",
        "calibration_windows_s11": prepared[test_subject][5],
        "scored_windows_s11": n_test,
        "peak_width_edge_touch_fraction_s11": edge_fraction,
        "results": results,
        "macro_f1_change_vs_baseline": delta,
        "plot": str(plot),
        "limitation": "One held-out subject gives a case result, not a stable population estimate. S23-S27 were not used.",
    }
    out = HERE / "emg_transition_features_s11_heldout.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"results": {n: {k:v for k,v in r.items() if k in (
        "macro_f1","accuracy","balanced_accuracy","cohens_kappa")}
        for n,r in results.items()}, "macro_f1_change_vs_baseline": delta,
        "edge_touch_fraction": edge_fraction, "calibration_windows": prepared[test_subject][5],
        "scored_windows": n_test, "plot":str(plot),"report":str(out)},indent=2))

if __name__ == "__main__": main()
