"""Compare original, Welch bandpower, and combined features on calibrated S1-S10 LOSO."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import LeaveOneGroupOut

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = HERE.parent / "visuals"
sys.path.insert(0, str(ROOT / "tracks"))
from adapter import default_baseline
from emg_ninapro import EMGNinaproTrack, _win_features


def extract(records):
    base_parts, psd_parts, ys, groups = [], [], [], []
    for rec in records:
        emg = np.asarray(rec.epochs["emg"], dtype=float)
        reps = np.asarray(rec.meta["rep"])
        cal, score = np.isin(reps, [1, 2]), np.isin(reps, np.arange(3, 11))
        scale = np.sqrt(np.mean(emg[cal] ** 2, axis=(0, 1)))
        scale[scale < 1e-12] = 1.0
        emg = emg[score] / scale[None, None, :]
        labels = np.asarray(rec.labels)[score]
        base = np.asarray([_win_features(w, rec.fs) for w in emg])
        mav = base[:, 0::5].copy()
        base[:, 0::5] = mav / np.maximum(mav.sum(axis=1, keepdims=True), 1e-12)
        band_rows = []
        for wi, window in enumerate(emg):
            feats = []
            for ch in range(window.shape[1]):
                f, p = welch(window[:, ch], fs=rec.fs, nperseg=window.shape[0],
                             detrend="constant", scaling="density")
                for low in range(0, 50, 10):
                    mask = (f >= low) & ((f < low + 10) if low < 40 else (f <= 50))
                    feats.append(float(np.sum(p[mask])))
            band_rows.append(feats)
        base_parts.append(base)
        psd_parts.append(np.asarray(band_rows))
        ys.append(labels)
        groups.append(np.repeat(rec.group, len(labels)))
        print(f"Extracted {rec.group}: {len(labels)} scored windows", flush=True)
    base = np.vstack(base_parts)
    psd = np.vstack(psd_parts)
    return {
        "original_50_relative_MAV": base,
        "welch_PSD_bandpower_50": psd,
        "combined_100": np.column_stack((base, psd)),
    }, np.concatenate(ys), np.concatenate(groups)


def score(model, X, y, groups, labels):
    truth, pred, held, per_subject = [], [], [], {}
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        train_subjects, test_subjects = set(groups[train]), set(groups[test])
        assert len(test_subjects) == 1 and not train_subjects.intersection(test_subjects)
        subject = next(iter(test_subjects))
        fitted = clone(model).fit(X[train], y[train])
        p = fitted.predict(X[test])
        per_subject[subject] = float(f1_score(y[test], p, labels=labels,
                                              average="macro", zero_division=0))
        truth.extend(y[test]); pred.extend(p); held.extend(groups[test])
    vals = np.asarray([per_subject[s] for s in sorted(per_subject, key=lambda s: int(s[1:]))])
    return {
        "pooled_macro_f1": float(f1_score(truth, pred, labels=labels,
                                          average="macro", zero_division=0)),
        "mean_subject_macro_f1": float(vals.mean()),
        "sd_subject_macro_f1": float(vals.std()),
        "subject_macro_f1_range": [float(vals.min()), float(vals.max())],
        "per_subject_macro_f1": per_subject,
    }


def main():
    track = EMGNinaproTrack()
    loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1", window_ms=200)
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected S1-S10; found {len(records)} subjects")
    features, y, groups = extract(records)
    model = default_baseline(seed=0, n_estimators=200, imbalance="balanced")
    labels = np.asarray(track.meta.classes)
    results = {}
    for name, X in features.items():
        print(f"Fitting LOSO: {name}...", flush=True)
        results[name] = score(model, X, y, groups, labels)

    names = list(results)
    means = [results[n]["mean_subject_macro_f1"] for n in names]
    errors = [results[n]["sd_subject_macro_f1"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    bars = ax.bar(range(len(names)), means, yerr=errors, capsize=5,
                  color=["#4c78a8", "#f58518", "#54a24b"])
    ax.set_xticks(range(len(names)), ["Original + relative MAV", "PSD bandpower", "Combined"])
    ax.set_ylabel("Mean subject macro-F1 (± SD)")
    ax.set_title("PSD feature comparison · calibrated LOSO · S1–S10")
    ax.set_ylim(0, max(means) + max(errors) + .08)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in means], padding=3)
    ax.grid(axis="y", alpha=.2)
    VISUALS.mkdir(parents=True, exist_ok=True)
    png = VISUALS / "emg_psd_feature_comparison_loso_s1_s10.png"
    fig.savefig(png, dpi=180)
    plt.close(fig)
    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "window_ms": 200, "step_ms": 150, "scoring_windows": int(len(y)),
        "calibration": "per-channel RMS from repetitions 1-2; score repetitions 3-10",
        "validation": "LeaveOneGroupOut by subject; same folds for all three feature sets",
        "features": {
            "original_50_relative_MAV": "Original per-channel MAV, RMS, waveform length, variance, mean-frequency; MAV replaced with within-window relative channel shares.",
            "welch_PSD_bandpower_50": "Summed Welch PSD in five 10-Hz bands per channel (0-10 through 40-50 Hz).",
            "combined_100": "Concatenation of original 50 and PSD 50 features.",
        },
        "classifier": "supplied balanced 200-tree random forest, seed 0",
        "results": results,
        "plot": str(png),
        "note": "PSD is estimated from the provided rectified low-pass envelope, not raw bipolar EMG; 200 ms windows have coarse 5 Hz frequency resolution.",
    }
    out = HERE / "emg_psd_feature_comparison_loso_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"summary": {
        n: {"mean_subject_macro_f1": r["mean_subject_macro_f1"],
            "sd_subject_macro_f1": r["sd_subject_macro_f1"],
            "pooled_macro_f1": r["pooled_macro_f1"]}
        for n, r in results.items()}, "plot": str(png), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
