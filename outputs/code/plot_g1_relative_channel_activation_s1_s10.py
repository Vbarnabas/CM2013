"""Show G1 relative channel activation for S1-S10 in original channel order."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
VISUALS = HERE.parent / "visuals"
SOURCE = HERE / "emg_relative_channel_activation_by_gesture_s1_s10.json"


def main():
    source = json.loads(SOURCE.read_text())
    subjects = [f"S{i}" for i in range(1, 11)]
    channels = np.arange(1, 11)
    rows = {}
    fig, axes = plt.subplots(5, 2, figsize=(14, 18), sharey=True,
                             constrained_layout=True)
    for ax, subject in zip(axes.flat, subjects):
        shares = np.asarray(source["profiles_fraction"][subject][0], dtype=float)
        order = np.argsort(-shares, kind="stable")
        ranked_channels = channels[order]
        ranked_percent = 100 * shares[order]
        ranks = np.empty(10, dtype=int)
        ranks[order] = np.arange(1, 11)
        rows[subject] = {
            "channels_high_to_low": [int(c) for c in ranked_channels],
            "relative_activation_percent_high_to_low": [float(x) for x in ranked_percent],
            "rank_by_channel": {f"ch{c}": int(ranks[c - 1]) for c in channels},
        }
        channel_order = np.argsort(channels)
        channel_percent = 100 * shares[channel_order]
        ax.bar(channels, channel_percent,
               color=plt.get_cmap("tab10")(int(subject[1:]) - 1))
        ax.set_xticks(channels, [f"Ch {c}" for c in channels], rotation=45, ha="right")
        ax.set_title(f"{subject} · G1")
        ax.set_xlabel("Channel (original order)")
        ax.grid(axis="y", alpha=.25)
        for channel, value in zip(channels, channel_percent):
            ax.text(channel, value, f"{value:.0f}%", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("Share of total calibrated activation (%)")
    fig.suptitle("G1 relative channel activation · S1–S10 · channels in original order · no averaging")
    VISUALS.mkdir(parents=True, exist_ok=True)
    png = VISUALS / "emg_g1_relative_channel_activation_s1_s10_original_order.png"
    fig.savefig(png, dpi=180)
    plt.close(fig)
    report = {
        "gesture": "g01",
        "subjects": subjects,
        "comparison": "Each subject's ten mean calibrated relative activation shares are plotted in original channel order; no across-subject average, sorting, or alignment is performed.",
        "calibration": "per-channel RMS from repetitions 1-2; gesture profiles average repetitions 3-10",
        "rankings": rows,
        "source_profiles": str(SOURCE),
        "figure": str(png),
    }
    out = HERE / "emg_g1_relative_channel_activation_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"rankings": {
        s: [f"Ch{c} ({v:.1f}%)" for c, v in zip(x["channels_high_to_low"],
                                                 x["relative_activation_percent_high_to_low"])]
        for s, x in rows.items()}, "figure": str(png), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
