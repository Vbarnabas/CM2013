"""Plot one five-subject channel profile per Ninapro E1 gesture."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
VISUALS_DIR = CODE_DIR.parent / "visuals"
VISUALS_DIR.mkdir(parents=True, exist_ok=True)
data = json.loads((CODE_DIR / "emg_gesture_channel_rms_heatmap_values.json").read_text())
subject_values = data["standardized_mean_rms_by_subject_gesture_channel"]
subjects = [f"S{i}" for i in range(1, 6)]
colors = {s: plt.get_cmap("tab10")(i) for i, s in enumerate(subjects)}
channels = np.arange(1, 11)

# 12 panels share axes so profiles are comparable across gestures.
fig, axes = plt.subplots(4, 3, figsize=(14, 14), sharex=True, sharey=True,
                         constrained_layout=True)
for gi, ax in enumerate(axes.flat):
    for subject in subjects:
        profile = np.asarray(subject_values[subject][gi])
        ax.plot(channels, profile, marker="o", markersize=3.5,
                linewidth=1.6, color=colors[subject], label=subject)
    ax.axhline(0, color="black", linewidth=.8, alpha=.45)
    ax.set_title(f"Gesture g{gi + 1:02d}")
    ax.set_xticks(channels)
    ax.grid(True, alpha=.22)
    if gi // 3 == 3:
        ax.set_xlabel("Channel")
    if gi % 3 == 0:
        ax.set_ylabel("Within-subject RMS z-score")

handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
           bbox_to_anchor=(.5, 1.015))
fig.suptitle("Ninapro DB1 E1 · channel profile for each gesture\n"
             "Five subject lines per panel · standardized within each subject and channel",
             fontsize=15, y=1.065)
fig.savefig(VISUALS_DIR / "emg_gesture_channel_profiles_s1_s5.png", dpi=180,
            bbox_inches="tight")
print(VISUALS_DIR / "emg_gesture_channel_profiles_s1_s5.png")
