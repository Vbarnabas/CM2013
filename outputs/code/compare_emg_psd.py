"""Compare the supplied EMG features with PSD and combined features on S1-S5."""
from pathlib import Path
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch
from sklearn.base import clone
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

CODE_DIR = Path(__file__).resolve().parent
HERE = CODE_DIR.parents[1]
VISUALS_DIR = CODE_DIR.parent / "visuals"
sys.path.insert(0, str(HERE / "tracks"))
from emg_ninapro import EMGNinaproTrack, _win_features
from adapter import default_baseline


def featurize_recordings(recs):
    ys, subjects, reps = [], [], []
    base_rows, psd_rows, curves = [], [], {}
    common_keys = None
    for rec in recs:
        windows = rec.epochs["emg"]
        labels = np.asarray(rec.labels)
        rep_ids = np.asarray(rec.meta["rep"])
        base = np.asarray([_win_features(w, rec.fs) for w in windows])
        p_rows = []
        p_curves = []
        for w in windows:
            ch_psds = []
            band_features = []
            for ch in range(w.shape[1]):
                f, p = welch(w[:, ch], fs=rec.fs, nperseg=len(w),
                             detrend="constant", scaling="density")
                ch_psds.append(p)
                # Five broad bands, 10 Hz each, with the final band including 50 Hz.
                for low in range(0, 50, 10):
                    mask = (f >= low) & ((f < low + 10) if low < 40 else (f <= 50))
                    band_features.append(float(np.sum(p[mask])))
            p_rows.append(band_features)
            p_curves.append(np.asarray(ch_psds))

        p_curves = np.asarray(p_curves)  # windows x channels x frequency bins
        # Equal-weight each shared gesture/repetition, so long bouts do not dominate
        # the across-subject display.
        groups = {}
        for idx, (label, rep) in enumerate(zip(labels, rep_ids)):
            groups.setdefault((str(label), int(rep)), []).append(idx)
        curves[rec.group] = {k: p_curves[v].mean(axis=0) for k, v in groups.items()}
        keys = set(groups)
        common_keys = keys if common_keys is None else common_keys & keys
        ys.append(labels)
        subjects.append(np.repeat(rec.group, len(labels)))
        reps.append(rep_ids)
        base_rows.append(base)
        psd_rows.append(np.asarray(p_rows))
    return (np.vstack(base_rows), np.vstack(psd_rows), np.concatenate(ys),
            np.concatenate(subjects), np.concatenate(reps), curves, sorted(common_keys))


def evaluate(track, X, y, subject, rep, mode):
    cfg = track._cfg({"imbalance": "balanced", "seed": 0})
    # A smaller forest keeps this three-way x two-mode comparison practical;
    # every feature set uses the identical supplied baseline configuration.
    clf = default_baseline(seed=0, n_estimators=50, imbalance="balanced")
    truth, pred, held_groups = [], [], []
    if mode == "new_subject":
        splits = LeaveOneGroupOut().split(X, y, subject)
        for train, test in splits:
            fold_clf = clone(clf).fit(X[train], y[train])
            yp = fold_clf.predict(X[test])
            truth.extend(y[test]); pred.extend(yp)
            held_groups.extend([subject[test][0]] * len(test))
    else:
        for s in sorted(set(subject)):
            idx = np.flatnonzero(subject == s)
            n_splits = min(5, len(np.unique(rep[idx])))
            for train_local, test_local in GroupKFold(n_splits=n_splits).split(
                    X[idx], y[idx], rep[idx]):
                train, test = idx[train_local], idx[test_local]
                fold_clf = clone(clf).fit(X[train], y[train])
                yp = fold_clf.predict(X[test])
                truth.extend(y[test]); pred.extend(yp)
                held_groups.extend([s] * len(test))
    truth, pred, held_groups = map(np.asarray, (truth, pred, held_groups))
    per_subject = {}
    for s in sorted(set(held_groups)):
        m = held_groups == s
        per_subject[s] = {
            "macro_f1": float(f1_score(truth[m], pred[m], average="macro", zero_division=0)),
            "kappa": float(cohen_kappa_score(truth[m], pred[m])),
        }
    f1s = np.array([v["macro_f1"] for v in per_subject.values()])
    kappas = np.array([v["kappa"] for v in per_subject.values()])
    return {
        "pooled_macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "mean_subject_macro_f1": float(f1s.mean()),
        "sd_subject_macro_f1": float(f1s.std(ddof=0)),
        "subject_macro_f1_range": [float(f1s.min()), float(f1s.max())],
        "mean_subject_kappa": float(kappas.mean()),
        "sd_subject_kappa": float(kappas.std(ddof=0)),
        "subject_macro_f1": {s: float(v["macro_f1"]) for s, v in per_subject.items()},
    }


def main():
    out = VISUALS_DIR
    out.mkdir(parents=True, exist_ok=True)
    track = EMGNinaproTrack()
    recs = track.load(str(HERE / "data_cache" / "emg_ninapro"), exercise="E1")
    recs = sorted([r for r in recs if int(r.group[1:]) <= 5], key=lambda r: int(r.group[1:]))
    base, psd, y, subject, rep, curves, shared_keys = featurize_recordings(recs)
    features = {"Original time-domain + mean-frequency": base,
                "PSD bandpower (5 x 10 Hz bands/channel)": psd,
                "Original + PSD bandpower": np.column_stack([base, psd])}
    results = {mode: {name: evaluate(track, X, y, subject, rep, mode)
                      for name, X in features.items()}
               for mode in ("within_subject", "new_subject")}

    # Average the PSD for every matched gesture/repetition first, then average those
    # matched units equally for each subject.
    f, _ = welch(recs[0].epochs["emg"][0, :, 0], fs=recs[0].fs,
                 nperseg=recs[0].epochs["emg"].shape[1], detrend="constant")
    fig, axes = plt.subplots(5, 2, figsize=(15, 17), sharex=True, constrained_layout=True)
    for ch in range(10):
        ax = axes.flat[ch]
        for rec in recs:
            matched = [curves[rec.group][key][ch] for key in shared_keys]
            mean_psd = np.mean(matched, axis=0)
            ax.plot(f, mean_psd, marker="o", markersize=2.5, linewidth=1.5,
                    label=rec.group)
        ax.set_title(f"Channel {ch + 1}")
        ax.set_ylabel("PSD (signal units²/Hz)")
        ax.grid(True, alpha=.25)
        ax.legend(ncol=5, fontsize=8)
    for ax in axes[-1, :]:
        ax.set_xlabel("Frequency (Hz)")
    fig.suptitle("Ninapro DB1 E1: matched gesture/repetition mean PSD by channel\n"
                 "S1–S5 · Welch estimate from 200 ms windows", fontsize=15)
    fig.savefig(out / "emg_psd_channels_s1_s5.png", dpi=170)
    plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1 (Exercise A), S1-S5",
        "sampling_rate_hz": 100,
        "window_ms": 200,
        "step_ms": 150,
        "windows": int(len(y)),
        "shared_gesture_repetition_units_for_plot": len(shared_keys),
        "feature_sets": {
            "original": "50 features: MAV, RMS, waveform length, variance, mean-frequency; 5/channel",
            "psd": "50 features: summed Welch PSD in 0-10, 10-20, 20-30, 30-40, 40-50 Hz bands; 5/channel",
            "combined": "original 50 + PSD 50",
        },
        "classifier": "same supplied balanced Random Forest (50 trees, seed 0) for all feature sets; reduced from 200 trees to keep the six-run comparison practical",
        "results": results,
        "psd_plot": "../visuals/emg_psd_channels_s1_s5.png",
        "note": "PSD is from the provided rectified low-pass envelope, not raw bipolar EMG.",
    }
    (CODE_DIR / "emg_psd_feature_comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved {out / 'emg_psd_channels_s1_s5.png'}")


if __name__ == "__main__":
    main()
