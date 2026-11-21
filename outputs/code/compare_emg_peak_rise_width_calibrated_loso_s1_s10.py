"""Compare peak-rise and peak-width window features with calibrated RMS LOSO."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, f1_score)
from sklearn.model_selection import LeaveOneGroupOut

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = ROOT / "outputs" / "visuals"
sys.path.insert(0, str(ROOT / "tracks"))
from adapter import Recording, default_baseline
from emg_ninapro import EMGNinaproTrack


def peak_rise_and_width(windows):
    """Return channelwise max-first rise and FWHM-like width per window.

    Width is the contiguous duration around the maximum above halfway from
    that window/channel's minimum to maximum. It is bounded/censored by the
    200-ms window boundaries.
    """
    x = np.asarray(windows, dtype=float)  # n x samples x channels
    n, ns, nc = x.shape
    maxima = x.argmax(axis=1)
    peak = x.max(axis=1)
    start = x[:, 0, :]
    low = x.min(axis=1)
    threshold = low + 0.5 * (peak - low)
    above = x >= threshold[:, None, :]
    width = np.zeros((n, nc), dtype=float)
    at_edge = np.zeros((n, nc), dtype=bool)
    for i in range(n):
        for c in range(nc):
            ix = int(maxima[i, c])
            left = ix
            right = ix
            while left > 0 and above[i, left - 1, c]:
                left -= 1
            while right < ns - 1 and above[i, right + 1, c]:
                right += 1
            width[i, c] = (right - left + 1) / 100.0  # fs = 100 Hz
            at_edge[i, c] = left == 0 or right == ns - 1
    rise = peak - start
    return rise, width, at_edge


def main():
    track = EMGNinaproTrack()
    loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if [r.group for r in records] != [f"S{i}" for i in range(1, 11)]:
        raise RuntimeError("Expected exactly S1-S10")

    Xs, rise_rows, width_rows, yrows, groups = [], [], [], [], []
    edge_counts = {}
    for rec in records:
        reps = np.asarray(rec.meta["rep"])
        cal = np.isin(reps, [1, 2])
        score = np.isin(reps, np.arange(3, 11))
        raw = np.asarray(rec.epochs["emg"], dtype=float)
        if not cal.any() or not score.any():
            raise ValueError(f"{rec.group}: calibration or scoring reps missing")
        # Explicitly calibrated setting: per-channel RMS from calibration reps
        # 1-2, selected only by rep index, with no movement labels consulted.
        scale = np.sqrt(np.mean(raw[cal] ** 2, axis=(0, 1)))
        scale[scale <= 1e-12] = 1.0
        windows = raw[score] / scale[None, None, :]
        cropped = Recording(group=rec.group, fs=rec.fs,
                            epochs={"emg": windows},
                            labels=np.asarray(rec.labels)[score],
                            meta={**rec.meta, "rep": reps[score], "channel_rms": scale})
        features, labs, _ = track.extract_features(cropped)
        # Use the chosen calibrated representation: ten relative MAV shares
        # plus the unchanged 40 other per-channel descriptors.
        mav = features[:, 0::5].copy()
        denominator = mav.sum(axis=1, keepdims=True)
        features[:, 0::5] = np.divide(mav, denominator,
                                      out=np.zeros_like(mav), where=denominator > 1e-12)
        rise, width, edge = peak_rise_and_width(windows)
        Xs.append(features); rise_rows.append(rise); width_rows.append(width)
        yrows.append(labs); groups.extend([rec.group] * len(labs))
        edge_counts[rec.group] = float(edge.mean())

    X_base = np.vstack(Xs)
    X_rise = np.column_stack([X_base, np.vstack(rise_rows)])
    X_width = np.column_stack([X_base, np.vstack(width_rows)])
    y, groups = np.concatenate(yrows), np.asarray(groups)
    variants = {"calibrated_baseline_50": X_base,
                "plus_peak_rise_60": X_rise,
                "plus_peak_width_60": X_width}
    class_labels = np.asarray(track.meta.classes)
    metrics = {name: {} for name in variants}
    all_truth = {name: [] for name in variants}
    all_pred = {name: [] for name in variants}
    for train, test in LeaveOneGroupOut().split(X_base, y, groups):
        held = str(groups[test][0])
        assert len(set(groups[test])) == 1 and held not in set(groups[train])
        for name, features in variants.items():
            model = default_baseline(seed=0, imbalance="balanced")
            model.fit(features[train], y[train])
            pred = model.predict(features[test])
            metrics[name][held] = {
                "n_test_windows": int(len(test)),
                "macro_f1": float(f1_score(y[test], pred, labels=class_labels,
                                            average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(y[test], pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
                "cohens_kappa": float(cohen_kappa_score(y[test], pred)),
            }
            all_truth[name].extend(y[test].tolist()); all_pred[name].extend(pred.tolist())
        print(f"Completed calibrated held-out {held}", flush=True)

    summary = {}
    for name in variants:
        values = np.array([metrics[name][f"S{i}"]["macro_f1"] for i in range(1, 11)])
        summary[name] = {
            "mean_subject_macro_f1": float(values.mean()),
            "sd_subject_macro_f1": float(values.std()),
            "min_subject_macro_f1": float(values.min()),
            "max_subject_macro_f1": float(values.max()),
            "pooled_macro_f1": float(f1_score(all_truth[name], all_pred[name],
                                               labels=class_labels,
                                               average="macro", zero_division=0)),
            "per_subject": metrics[name],
        }
    deltas = {
        name: {f"S{i}": metrics[name][f"S{i}"]["macro_f1"] -
                      metrics["calibrated_baseline_50"][f"S{i}"]["macro_f1"]
               for i in range(1, 11)}
        for name in ("plus_peak_rise_60", "plus_peak_width_60")
    }
    for name, per_subject in deltas.items():
        summary[name]["subjects_improved_vs_baseline"] = int(sum(v > 0 for v in per_subject.values()))

    VISUALS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    labels = ["Baseline", "+ Peak rise", "+ Peak width"]
    names = list(variants)
    x = np.arange(10)
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for name, label, color in zip(names, labels, colors):
        vals = [metrics[name][f"S{i}"]["macro_f1"] for i in range(1, 11)]
        axes[0].plot(x, vals, marker="o", label=label, color=color)
    axes[0].set_xticks(x, [f"S{i}" for i in range(1, 11)])
    axes[0].set_ylabel("Held-out-subject macro-F1")
    axes[0].set_title("Per-subject calibrated LOSO"); axes[0].grid(alpha=.25); axes[0].legend()
    delta_labels = ["Peak rise − baseline", "Peak width − baseline"]
    width = .36
    for j, name in enumerate(("plus_peak_rise_60", "plus_peak_width_60")):
        vals = list(deltas[name].values())
        axes[1].bar(x + (j - .5) * width, vals, width=width,
                    label=delta_labels[j], color=colors[j + 1])
    axes[1].axhline(0, color="black", linewidth=.8)
    axes[1].set_xticks(x, [f"S{i}" for i in range(1, 11)])
    axes[1].set_ylabel("Macro-F1 change vs baseline")
    axes[1].set_title("Difference by held-out subject"); axes[1].grid(axis="y", alpha=.25); axes[1].legend()
    fig.suptitle("RMS-calibrated LOSO · train on 9 subjects, test the 10th")
    plot = VISUALS / "emg_peak_rise_width_calibrated_loso_s1_s10.png"
    fig.savefig(plot, dpi=180); plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10 only",
        "protocol": "Calibrated new-subject LOSO. Each fold trains on nine subjects and evaluates the tenth. Every subject uses repetitions 1-2 for its own label-free per-channel RMS calibration; repetitions 3-10 are training/scoring windows. The held-out subject's repetitions 3-10 are never used to fit the model, scaler, feature selection, or tune parameters. This is a calibration setting, not zero-shot.",
        "windowing": "200 ms windows, 150 ms step, 100 Hz envelope.",
        "baseline_features": "50 features: per-channel RMS, waveform length, variance, mean frequency, and relative MAV shares after per-channel RMS calibration.",
        "peak_rise_feature": "Per channel/window: maximum normalized envelope minus first normalized sample. Ten added features; positive value indicates a rise from the window start to its peak.",
        "peak_width_feature": "Per channel/window: duration of the contiguous region around the maximum above halfway between that window's minimum and maximum. Ten added features; 200 ms-window boundaries censor widths when the region touches an edge. Edge-touch rate recorded by subject.",
        "classifier": "Supplied balanced 200-tree random forest, seed 0. Identical LOSO folds and labels across variants; no hyperparameter tuning.",
        "summary": summary,
        "per_subject_macro_f1_delta_vs_baseline": deltas,
        "peak_width_edge_touch_fraction_per_subject": edge_counts,
        "plot": str(plot),
        "caution": "Exploratory comparison on S1-S10, calibrated use only. S23-S27 were not loaded or used.",
    }
    out = HERE / "emg_peak_rise_width_calibrated_loso_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"summary": {name: {k: val for k, val in info.items() if k in (
        "mean_subject_macro_f1", "sd_subject_macro_f1", "min_subject_macro_f1",
        "max_subject_macro_f1", "pooled_macro_f1", "subjects_improved_vs_baseline")}
        for name, info in summary.items()}, "plot": str(plot), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
