"""Compare 3-level db2 wavelet sub-band features across EMG window lengths."""
from pathlib import Path
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parents[1]
VISUALS_DIR = CODE_DIR.parent / "visuals"
sys.path.insert(0, str(ROOT / "tracks"))
from emg_ninapro import EMGNinaproTrack, _win_features
from adapter import default_baseline
sys.path.insert(0, str(CODE_DIR))
from compare_emg_classifiers_and_heatmap import eval_model


# PyWavelets' db2 decomposition filters. The explicit symmetric indexing below
# supplies whole-sample symmetric extension at the recording-window boundaries.
DB2_LO = np.array([-0.12940952255126034, 0.2241438680420134,
                   0.8365163037378079, 0.48296291314453416])
DB2_HI = np.array([-0.48296291314453416, 0.8365163037378079,
                   -0.2241438680420134, -0.12940952255126034])


def _symmetric_index(i, n):
    if n <= 1:
        return 0
    period = 2 * n
    q = i % period
    return q if q < n else period - 1 - q


def _dwt_once(x, filt):
    n = len(x)
    out_n = (n + len(filt) - 1) // 2
    out = np.empty(out_n, dtype=float)
    first_offset = -(len(filt) // 2 - 1)
    for k in range(out_n):
        start = 2 * k + first_offset
        out[k] = sum(filt[j] * x[_symmetric_index(start + j, n)]
                     for j in range(len(filt)))
    return out


def db2_level3_log_band_energy(window):
    """40 channel-band features: log mean-square coeffs for A3,D3,D2,D1."""
    bands = [[] for _ in range(window.shape[1])]
    for ch in range(window.shape[1]):
        a = np.asarray(window[:, ch], dtype=float)
        details = []
        for _ in range(3):
            a, d = _dwt_once(a, DB2_LO), _dwt_once(a, DB2_HI)
            details.append(d)
        coeff_bands = [a, details[2], details[1], details[0]]  # A3, D3, D2, D1
        bands[ch] = [float(np.log(np.mean(c * c) + 1e-12)) for c in coeff_bands]
    # Channel-major order: A3,D3,D2,D1 for channels 1..10.
    return np.asarray([v for ch_bands in bands for v in ch_bands])


def collect(recs):
    X_time, X_dwt, ys, subjects, reps = [], [], [], [], []
    for rec in recs:
        wins = rec.epochs["emg"]
        X_time.append(np.asarray([_win_features(w, rec.fs) for w in wins]))
        X_dwt.append(np.asarray([db2_level3_log_band_energy(w) for w in wins]))
        ys.append(np.asarray(rec.labels))
        subjects.append(np.repeat(rec.group, len(rec.labels)))
        reps.append(np.asarray(rec.meta["rep"]))
    return (np.vstack(X_time), np.vstack(X_dwt), np.concatenate(ys),
            np.concatenate(subjects), np.concatenate(reps))


def main():
    track = EMGNinaproTrack()
    cache = ROOT / "data_cache" / "emg_ninapro"
    clf = default_baseline(seed=0, n_estimators=200, imbalance="balanced")
    results = {}
    window_counts = {}

    for ms in (200, 500, 1000):
        recs = track.load(str(cache), exercise="E1", window_ms=ms)
        recs = sorted([r for r in recs if int(r.group[1:]) <= 5],
                      key=lambda r: int(r.group[1:]))
        X_time, X_dwt, y, subject, rep = collect(recs)
        window_counts[str(ms)] = {
            "windows": int(len(y)),
            "samples_per_window": int(round(ms * 100 / 1000)),
            "dwt_band_feature_count": int(X_dwt.shape[1]),
            "original_feature_count": int(X_time.shape[1]),
        }
        results[str(ms)] = {}
        for name, X in (("original", X_time), ("db2_level3", X_dwt)):
            results[str(ms)][name] = {
                mode: eval_model(clf, X, y, subject, rep, mode)
                for mode in ("within_subject", "new_subject")
            }
        print(f"Finished {ms} ms ({len(y)} windows)", flush=True)

    report = {
        "dataset": "Ninapro DB1 E1, subjects S1-S5",
        "sampling_rate_hz": 100,
        "window_step_ms": 150,
        "window_counts": window_counts,
        "dwt": {
            "wavelet": "Daubechies db2",
            "levels": 3,
            "extension": "symmetric extension at each window boundary",
            "implementation_note": "PyWavelets was not installed in the local Python environment, so this run used the standard db2 analysis filter coefficients in an explicit symmetric-extension DWT implementation; confirm against PyWavelets before treating small score differences as definitive.",
            "features": "per channel, log mean-square coefficient for A3, D3, D2, D1 (40 features total)",
            "caveat": "For 20 samples, db2's recommended maximum level is 2; level 3 is computed as requested but is boundary-dominated. 50 and 100 samples support 3 levels under the usual maximum-level criterion.",
        },
        "original_features": "the same supplied 50 features at each window size: MAV, RMS, waveform length, variance, mean-frequency per channel",
        "classifier": "supplied balanced Random Forest, 200 trees, seed 0",
        "plot": "../visuals/emg_dwt_window_comparison_s1_s5.png",
        "validation": {
            "within_subject": "GroupKFold by repetition, separately within each subject",
            "new_subject": "LeaveOneGroupOut by subject",
            "scaling": "the supplied classifier pipeline fits scaling within each training fold",
        },
        "results": results,
    }
    (CODE_DIR / "emg_dwt_window_comparison_s1_s5.json").write_text(json.dumps(report, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True, constrained_layout=True)
    x = np.arange(3)
    labels = ["200 ms", "500 ms", "1 s"]
    for ax, mode, title in zip(
            axes, ("within_subject", "new_subject"),
            ("Within subject · held-out repetitions", "New subject · held-out person")):
        time_means = [results[str(ms)]["original"][mode]["mean_subject_macro_f1"]
                      for ms in (200, 500, 1000)]
        time_sds = [results[str(ms)]["original"][mode]["sd_subject_macro_f1"]
                    for ms in (200, 500, 1000)]
        dwt_means = [results[str(ms)]["db2_level3"][mode]["mean_subject_macro_f1"]
                     for ms in (200, 500, 1000)]
        dwt_sds = [results[str(ms)]["db2_level3"][mode]["sd_subject_macro_f1"]
                   for ms in (200, 500, 1000)]
        width = .36
        ax.bar(x - width/2, time_means, width, yerr=time_sds, capsize=3,
               label="Original features", color="#4c78a8")
        ax.bar(x + width/2, dwt_means, width, yerr=dwt_sds, capsize=3,
               label="db2 level 3", color="#f58518")
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1)
        ax.set_title(title)
        ax.set_ylabel("Mean subject macro-F1 ± SD")
        ax.grid(axis="y", alpha=.25)
    axes[0].legend()
    fig.suptitle("Window length and feature comparison · Ninapro DB1 E1 · S1–S5")
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(VISUALS_DIR / "emg_dwt_window_comparison_s1_s5.png", dpi=170)
    plt.close(fig)

    print(f"Saved {VISUALS_DIR / 'emg_dwt_window_comparison_s1_s5.png'}")
    print(f"Saved {CODE_DIR / 'emg_dwt_window_comparison_s1_s5.json'}")


if __name__ == "__main__":
    main()
