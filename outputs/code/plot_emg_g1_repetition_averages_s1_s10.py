"""Plot raw-amplitude G1 traces averaged over repetitions, S1-S10."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
CODE = Path(__file__).resolve().parent
VISUALS = CODE.parent / "visuals"
SUBJECTS = [f"S{i}" for i in range(1, 11)]
N_PHASE = 101


def extract_rep_traces(path, gesture=1):
    d = loadmat(path)
    emg = np.asarray(d["emg"], dtype=float)
    labels = np.asarray(d["restimulus"]).ravel()
    reps = np.asarray(d["rerepetition"]).ravel()
    result, raw_lengths = {}, {}
    for rep in sorted(int(x) for x in np.unique(reps[(labels == gesture) & (reps > 0)])):
        ix = np.flatnonzero((labels == gesture) & (reps == rep))
        if len(ix) < 2 or np.any(np.diff(ix) != 1):
            raise ValueError(f"Gesture {gesture}, repetition {rep} is not one contiguous segment in {path.name}")
        raw_lengths[rep] = len(ix)
        # Resample the time axis only, retaining the original EMG amplitudes.
        old_phase = np.linspace(0.0, 1.0, len(ix))
        new_phase = np.linspace(0.0, 1.0, N_PHASE)
        result[rep] = np.column_stack([
            np.interp(new_phase, old_phase, emg[ix, ch]) for ch in range(emg.shape[1])
        ])
    return result, raw_lengths


def main():
    mean_by_subject = {}
    durations = {}
    rep_counts = {}
    for subject in SUBJECTS:
        path = ROOT / "data_cache" / "emg_ninapro" / f"{subject}_A1_E1.mat"
        traces, raw_lengths = extract_rep_traces(path)
        if len(traces) != 10:
            raise ValueError(f"{subject}: expected 10 G1 repetitions, found {len(traces)}")
        mean_by_subject[subject] = np.mean(np.stack(list(traces.values())), axis=0)
        rep_counts[subject] = len(traces)
        durations[subject] = {
            str(rep): {"samples": int(raw_lengths[rep]), "duration_s": float(raw_lengths[rep] / 100.0)}
            for rep in traces
        }

    # Shared subject colors across all channel panels.
    colors = dict(zip(SUBJECTS, plt.get_cmap("tab10").colors[:10]))
    fig, axes = plt.subplots(5, 2, figsize=(13, 15), sharex=True)
    phase = np.linspace(0, 100, N_PHASE)
    shared_ymax = max(float(values.max()) for values in mean_by_subject.values()) * 1.05
    for ch, ax in enumerate(axes.flat, start=1):
        for subject in SUBJECTS:
            ax.plot(phase, mean_by_subject[subject][:, ch - 1],
                    color=colors[subject], linewidth=1.8, label=subject)
        ax.set_title(f"Channel {ch}")
        ax.set_ylabel("EMG amplitude (dataset units)")
        ax.set_ylim(0, shared_ymax)
        ax.grid(alpha=0.25)
        if ch in (9, 10):
            ax.set_xlabel("Gesture progress (%)")
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, title="Subject", ncol=5, fontsize=9,
               loc="upper center", bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("Gesture G1 · mean of 10 repetitions per subject · raw amplitude (shared y-scale)\n"
                 "Time axis resampled to gesture progress; amplitudes are not normalized", fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    VISUALS.mkdir(parents=True, exist_ok=True)
    png = VISUALS / "emg_g1_repetition_averages_s1_s10_10channels.png"
    fig.savefig(png, dpi=180)
    plt.close(fig)

    data = {
        "gesture": "g01",
        "subjects": SUBJECTS,
        "repetitions_per_subject": rep_counts,
        "sampling_rate_hz": 100,
        "phase_points": N_PHASE,
        "amplitude_normalization": "none; original EMG envelope amplitudes retained",
        "time_alignment": "each repetition linearly resampled along time to 0-100% gesture progress before averaging; duration is not represented on the x-axis",
        "mean_trace_by_subject_channel": {
            subject: mean_by_subject[subject].T.tolist() for subject in SUBJECTS
        },
        "gesture_segment_duration_by_subject_repetition": durations,
        "figure": str(png),
    }
    out = CODE / "emg_g1_repetition_averages_s1_s10.json"
    out.write_text(json.dumps(data, indent=2))
    print(json.dumps({"figure": str(png), "data": str(out),
                      "repetitions_per_subject": rep_counts,
                      "duration_range_s": {
                          s: [min(x["duration_s"] for x in durations[s].values()),
                              max(x["duration_s"] for x in durations[s].values())]
                          for s in SUBJECTS
                      }}, indent=2))


if __name__ == "__main__":
    main()
