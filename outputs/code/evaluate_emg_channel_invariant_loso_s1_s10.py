"""Strict zero-shot LOSO test of channel-order-invariant relative activation.

Every fold trains on nine subjects only. The held-out subject is not used for
fitting, scaling, feature selection, or calibration; only its test windows are
passed to predict. Repetitions 3-10 are scored, matching prior EMG comparisons.
"""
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
sys.path.insert(0, str(ROOT / "tracks"))
from adapter import Recording, default_baseline
from emg_ninapro import EMGNinaproTrack


def make_relative_order_invariant(X):
    """Sorted shares for Ch1-8 plus combined Ch9+10 share; no fitted stats."""
    mav = np.asarray(X)[:, 0::5]
    total = mav.sum(axis=1, keepdims=True)
    total[total <= 1e-12] = 1.0
    shares = mav / total
    first_eight_sorted = np.sort(shares[:, :8], axis=1)
    last_pair = shares[:, 8:10].sum(axis=1, keepdims=True)
    return np.concatenate([first_eight_sorted, last_pair], axis=1)


def main():
    track = EMGNinaproTrack()
    records = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in records if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected cached S1-S10; found {len(records)}")

    # Keep only reps 3-10 for both source training and held-out scoring. Reps
    # 1-2 are not used for any feature scaling or calibration in this test.
    Xs, ys, gs = [], [], []
    for rec in records:
        mask = np.isin(np.asarray(rec.meta["rep"]), np.arange(3, 11))
        rec = Recording(group=rec.group, fs=rec.fs,
                        epochs={"emg": np.asarray(rec.epochs["emg"])[mask]},
                        labels=np.asarray(rec.labels)[mask],
                        meta={**rec.meta, "rep": np.asarray(rec.meta["rep"])[mask]})
        X, y, group = track.extract_features(rec)
        Xs.append(X); ys.append(y); gs.append(np.full(len(y), group))
    X, y, groups = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
    X_inv = make_relative_order_invariant(X)
    X_combined = np.column_stack([X, X_inv])
    labels = np.asarray(track.meta.classes)
    base = default_baseline(seed=0, imbalance="balanced")
    variants = {"original_50_features": X,
                "invariant_9_features_only": X_inv,
                "original_plus_invariant_59_features": X_combined}
    scores = {name: {} for name in variants}
    preds = {name: [] for name in variants}
    truths = []
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        held = str(groups[test][0])
        assert len(set(groups[test])) == 1 and held not in set(groups[train])
        truths.extend(y[test])
        for name, features in variants.items():
            model = clone(base).fit(features[train], y[train])
            prediction = model.predict(features[test])
            preds[name].extend(prediction)
            scores[name][held] = float(f1_score(y[test], prediction, labels=labels,
                                                 average="macro", zero_division=0))
        print(f"Completed held-out {held}", flush=True)

    summary = {}
    for name, per_subject in scores.items():
        vals = np.array(list(per_subject.values()))
        summary[name] = {
            "mean_subject_macro_f1": float(vals.mean()),
            "sd_subject_macro_f1": float(vals.std()),
            "min_subject_macro_f1": float(vals.min()),
            "max_subject_macro_f1": float(vals.max()),
            "per_subject_macro_f1": per_subject,
            "pooled_macro_f1": float(f1_score(truths, preds[name], labels=labels,
                                               average="macro", zero_division=0)),
        }

    VISUALS.mkdir(parents=True, exist_ok=True)
    names = list(summary)
    means = [summary[n]["mean_subject_macro_f1"] for n in names]
    errors = [summary[n]["sd_subject_macro_f1"] for n in names]
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    bars = ax.bar(np.arange(len(names)), means, yerr=errors, capsize=5,
                  color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_xticks(np.arange(len(names)), ["Original 50", "Invariant 9", "Combined 59"],
                  rotation=12, ha="right")
    ax.set_ylabel("Mean held-out-subject macro-F1 (± SD)")
    ax.set_title("Zero-shot LOSO · train on 9 subjects, test on the 10th")
    ax.set_ylim(0, max(means) + max(errors) + .06)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in means], padding=3)
    ax.grid(axis="y", alpha=.2)
    plot = VISUALS / "emg_channel_invariant_loso_s1_s10.png"
    fig.savefig(plot, dpi=180)
    plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10 only",
        "protocol": "Strict zero-shot LOSO; each fold fits on nine subjects and predicts the tenth; no held-out subject data used for training, calibration, scaling, or feature selection.",
        "repetitions": "3-10 only; repetitions 1-2 excluded for all subjects",
        "classifier": "Same supplied balanced 200-tree random forest in all variants",
        "features": {
            "original_50_features": "Per-channel MAV, RMS, waveform length, variance, and mean frequency.",
            "invariant_9_features_only": "Per-window relative MAV shares: sorted values for channels 1-8 plus one combined share for channels 9+10. Sorting removes the identity/order of channels 1-8.",
            "original_plus_invariant_59_features": "Original 50 features concatenated with the 9 invariant activation features.",
        },
        "summary": summary,
        "plot": str(plot),
        "caution": "Exploratory comparison on ten subjects; no hyperparameter tuning.",
    }
    output = HERE / "emg_channel_invariant_loso_s1_s10.json"
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"summary": summary, "plot": str(plot), "report": str(output)}, indent=2))


if __name__ == "__main__":
    main()
