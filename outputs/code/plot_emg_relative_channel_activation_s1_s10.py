"""Plot calibrated relative channel activation by gesture for S1-S10."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VISUALS = HERE.parent / "visuals"
sys.path.insert(0, str(ROOT / "tracks"))
from emg_ninapro import EMGNinaproTrack


def main():
    track = EMGNinaproTrack()
    loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted((r for r in loaded if 1 <= int(r.group[1:]) <= 10),
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected S1-S10; got {len(records)}")
    labels = list(track.meta.classes)
    profiles = {}
    windows_used = {}
    for rec in records:
        emg = np.asarray(rec.epochs["emg"], dtype=float)
        reps = np.asarray(rec.meta["rep"])
        calibration = np.isin(reps, [1, 2])
        scoring = np.isin(reps, np.arange(3, 11))
        channel_rms = np.sqrt(np.mean(emg[calibration] ** 2, axis=(0, 1)))
        channel_rms[channel_rms < 1e-12] = 1.0
        # Per-window calibrated channel MAV, then divide by total activity.
        mav = np.mean(np.abs(emg[scoring]), axis=1) / channel_rms[None, :]
        relative = mav / np.maximum(mav.sum(axis=1, keepdims=True), 1e-12)
        y = np.asarray(rec.labels)[scoring]
        profiles[rec.group] = np.vstack([
            relative[y == gesture].mean(axis=0) for gesture in labels
        ])
        windows_used[rec.group] = {g: int(np.sum(y == g)) for g in labels}

    subjects = [r.group for r in records]
    mean_profile = np.mean([profiles[s] for s in subjects], axis=0)
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(4, 3, figsize=(15, 14), sharex=True, sharey=True,
                             constrained_layout=True)
    channels = np.arange(1, 11)
    for gi, ax in enumerate(axes.flat):
        for si, subject in enumerate(subjects):
            ax.plot(channels, 100 * profiles[subject][gi], marker="o", markersize=2.8,
                    linewidth=1.2, alpha=.72, color=colors[si], label=subject)
        ax.plot(channels, 100 * mean_profile[gi], color="black", linewidth=2.6,
                marker="o", markersize=3.5, label="Mean")
        ax.set_title(f"Gesture {labels[gi].upper()}")
        ax.set_xticks(channels)
        ax.grid(alpha=.23)
        if gi // 3 == 3:
            ax.set_xlabel("Channel")
        if gi % 3 == 0:
            ax.set_ylabel("Share of total activation (%)")
    handles, legend_labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(.5, 1.015))
    fig.suptitle("Relative channel activation by gesture · S1–S10\n"
                 "Per-channel RMS calibrated on repetitions 1–2; profiles average repetitions 3–10",
                 fontsize=15, y=1.065)
    VISUALS.mkdir(parents=True, exist_ok=True)
    png = VISUALS / "emg_relative_channel_activation_by_gesture_s1_s10.png"
    fig.savefig(png, dpi=180, bbox_inches="tight")
    plt.close(fig)

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "calibration": "per-channel RMS from repetitions 1-2",
        "scoring_repetitions": list(range(3, 11)),
        "quantity": "For each scoring window, channel MAV divided by that subject's calibration RMS for the channel, then divided by the sum across all 10 channels. Values are averaged over windows by gesture.",
        "channel_order": "dataset channel order; no shifting or reordering",
        "profiles_fraction": {s: p.tolist() for s, p in profiles.items()},
        "across_subject_mean_fraction": mean_profile.tolist(),
        "windows_per_subject_gesture": windows_used,
        "figure": str(png),
        "limitation": "Relative shares compare within-recording activity distribution; they do not establish anatomical equivalence between channel numbers across subjects.",
    }
    out = HERE / "emg_relative_channel_activation_by_gesture_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"figure": str(png), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
