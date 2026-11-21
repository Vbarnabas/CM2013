"""Compare original features and level-3 db2 DWT with calibrated S1-S10 LOSO."""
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
from adapter import default_baseline
from emg_ninapro import EMGNinaproTrack, _win_features
from compare_emg_dwt_windows import db2_level3_log_band_energy


def collect(records):
    matrices = {"original_50_relative_MAV": [], "db2_level3_40": []}
    ys, groups, counts = [], [], {}
    for rec in records:
        emg = np.asarray(rec.epochs["emg"], dtype=float)
        reps = np.asarray(rec.meta["rep"])
        cal, score = np.isin(reps, [1, 2]), np.isin(reps, np.arange(3, 11))
        scale = np.sqrt(np.mean(emg[cal] ** 2, axis=(0, 1)))
        scale[scale < 1e-12] = 1.0
        emg = emg[score] / scale[None, None, :]
        labels = np.asarray(rec.labels)[score]
        X_orig = np.asarray([_win_features(w, rec.fs) for w in emg])
        mav = X_orig[:, 0::5].copy()
        totals = mav.sum(axis=1, keepdims=True)
        X_orig[:, 0::5] = mav / np.maximum(totals, 1e-12)
        X_dwt = np.asarray([db2_level3_log_band_energy(w) for w in emg])
        matrices["original_50_relative_MAV"].append(X_orig)
        matrices["db2_level3_40"].append(X_dwt)
        ys.append(labels)
        groups.append(np.repeat(rec.group, len(labels)))
        counts[rec.group] = int(len(labels))
    return {k: np.vstack(v) for k, v in matrices.items()}, np.concatenate(ys), np.concatenate(groups), counts


def evaluate(model, X, y, groups, labels):
    truth, pred, held = [], [], []
    details = {}
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        train_groups, test_groups = set(groups[train]), set(groups[test])
        assert len(test_groups) == 1 and not train_groups.intersection(test_groups)
        subject = next(iter(test_groups))
        fitted = clone(model).fit(X[train], y[train])
        p = fitted.predict(X[test])
        details[subject] = float(f1_score(y[test], p, labels=labels,
                                          average="macro", zero_division=0))
        truth.extend(y[test]); pred.extend(p); held.extend(groups[test])
    scores = np.asarray([details[s] for s in sorted(details, key=lambda s: int(s[1:]))])
    return {
        "pooled_macro_f1": float(f1_score(truth, pred, labels=labels,
                                          average="macro", zero_division=0)),
        "mean_subject_macro_f1": float(scores.mean()),
        "sd_subject_macro_f1": float(scores.std()),
        "subject_macro_f1_range": [float(scores.min()), float(scores.max())],
        "per_subject_macro_f1": details,
    }


def main():
    track = EMGNinaproTrack()
    model = default_baseline(seed=0, imbalance="balanced")
    results, counts_by_length = {}, {}
    labels = np.asarray(track.meta.classes)
    for ms in (200, 500, 1000):
        loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"),
                            exercise="E1", window_ms=ms)
        records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                         key=lambda r: int(r.group[1:]))
        if len(records) != 10:
            raise RuntimeError(f"{ms} ms: expected S1-S10; found {len(records)}")
        Xs, y, groups, counts = collect(records)
        counts_by_length[str(ms)] = {
            "scoring_windows": int(len(y)),
            "samples_per_window": int(round(ms * 100 / 1000)),
            "scoring_windows_by_subject": counts,
        }
        results[str(ms)] = {}
        for name, X in Xs.items():
            print(f"{ms} ms · {name}...", flush=True)
            results[str(ms)][name] = evaluate(model, X, y, groups, labels)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    x = np.arange(3)
    width = .36
    original = [results[str(ms)]["original_50_relative_MAV"]["mean_subject_macro_f1"]
                for ms in (200, 500, 1000)]
    dwt = [results[str(ms)]["db2_level3_40"]["mean_subject_macro_f1"]
           for ms in (200, 500, 1000)]
    original_sd = [results[str(ms)]["original_50_relative_MAV"]["sd_subject_macro_f1"]
                   for ms in (200, 500, 1000)]
    dwt_sd = [results[str(ms)]["db2_level3_40"]["sd_subject_macro_f1"]
              for ms in (200, 500, 1000)]
    ax.bar(x - width/2, original, width, yerr=original_sd, capsize=3,
           label="50 original features + relative MAV", color="#4c78a8")
    ax.bar(x + width/2, dwt, width, yerr=dwt_sd, capsize=3,
           label="db2 level-3 log-band energy", color="#f58518")
    ax.set_xticks(x, ["200 ms", "500 ms", "1 s"])
    ax.set_ylabel("Mean subject macro-F1 ± SD")
    ax.set_title("Window length and feature comparison · calibrated LOSO · S1–S10")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    VISUALS.mkdir(parents=True, exist_ok=True)
    png = VISUALS / "emg_dwt_window_comparison_loso_s1_s10.png"
    fig.savefig(png, dpi=180)
    plt.close(fig)
    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "calibration": "per-channel RMS from repetitions 1-2; score repetitions 3-10",
        "validation": "LeaveOneGroupOut by subject; identical subject folds for all feature/window conditions",
        "sampling_rate_hz": 100, "window_step_ms": 150,
        "dwt": "db2, level 3, 40 channel-band features: log mean-square energy for A3, D3, D2, D1; symmetric boundary extension",
        "dwt_caveat": "At 200 ms (20 samples), level 3 exceeds the usual recommended maximum and is boundary-sensitive; interpret that condition cautiously.",
        "original_features": "50 features per window (MAV, RMS, waveform length, variance, mean frequency per channel); replace MAV with relative channel MAV shares",
        "classifier": "supplied balanced 200-tree random forest",
        "window_counts": counts_by_length,
        "results": results,
        "plot": str(png),
        "caution": "Ten development subjects; exploratory comparison.",
    }
    out = HERE / "emg_dwt_window_comparison_loso_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"summary": {
        ms: {name: {"mean_subject_macro_f1": value["mean_subject_macro_f1"],
                    "sd_subject_macro_f1": value["sd_subject_macro_f1"]}
             for name, value in conditions.items()}
        for ms, conditions in results.items()}, "plot": str(png), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
