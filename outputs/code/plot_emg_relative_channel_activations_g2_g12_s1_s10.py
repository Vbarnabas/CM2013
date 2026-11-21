"""Create separate original-order activation plots and rank summaries for G2-G12."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
VISUALS = HERE.parent / "visuals"
SOURCE = HERE / "emg_relative_channel_activation_by_gesture_s1_s10.json"
SUBJECTS = [f"S{i}" for i in range(1, 11)]
CHANNELS = np.arange(1, 11)


def main():
    source = json.loads(SOURCE.read_text())
    all_summaries = {}
    figure_paths = {}

    for gi in range(1, 12):  # G2 through G12; G1 already has its own figure.
        gesture = f"g{gi + 1:02d}"
        rows = {}
        top_counts = {"top1": np.zeros(10, dtype=int),
                      "top3": np.zeros(10, dtype=int),
                      "top5": np.zeros(10, dtype=int)}
        fig, axes = plt.subplots(5, 2, figsize=(14, 18), sharey=True,
                                 constrained_layout=True)
        for ax, subject in zip(axes.flat, SUBJECTS):
            shares = np.asarray(source["profiles_fraction"][subject][gi], dtype=float)
            order = np.argsort(-shares, kind="stable")
            ranks = np.empty(10, dtype=int)
            ranks[order] = np.arange(1, 11)
            for key, n in (("top1", 1), ("top3", 3), ("top5", 5)):
                top_counts[key][order[:n]] += 1
            rows[subject] = {
                "activation_share_percent_by_channel_in_channel_order":
                    [float(x * 100) for x in shares],
                "channel_order_high_to_low": [int(CHANNELS[i]) for i in order],
                "rank_by_channel": {f"ch{c}": int(ranks[c - 1]) for c in CHANNELS},
            }

            color = plt.get_cmap("tab10")(int(subject[1:]) - 1)
            ax.bar(CHANNELS, shares * 100, color=color)
            ax.set_xticks(CHANNELS, [f"Ch {c}" for c in CHANNELS], rotation=45, ha="right")
            ax.set_title(subject)
            ax.set_xlabel("Channel (original order)")
            ax.set_ylabel("Share of total calibrated activation (%)")
            ax.grid(axis="y", alpha=.25)
            for channel, value in zip(CHANNELS, shares * 100):
                ax.text(channel, value, f"{value:.0f}%", ha="center", va="bottom", fontsize=7)

        def counts_as_dict(array):
            return {f"ch{c}": int(array[c - 1]) for c in CHANNELS}

        count_dicts = {name: counts_as_dict(values) for name, values in top_counts.items()}
        gesture_summary = {
            "subjects": rows,
            "subject_counts_by_channel": count_dicts,
            "majority_top3_channels": [f"ch{c}" for c in CHANNELS
                                       if top_counts["top3"][c - 1] >= 5],
            "majority_top5_channels": [f"ch{c}" for c in CHANNELS
                                       if top_counts["top5"][c - 1] >= 5],
            "most_common_top3_channels": [f"ch{c}" for c in CHANNELS
                                           if top_counts["top3"][c - 1] == top_counts["top3"].max()],
        }
        all_summaries[gesture.upper()] = gesture_summary

        fig.suptitle(f"{gesture.upper()} relative channel activation · S1–S10\n"
                     "Channels in original order · subjects shown separately · no averaging",
                     fontsize=15)
        png = VISUALS / f"emg_{gesture}_relative_channel_activation_s1_s10_original_order.png"
        fig.savefig(png, dpi=160)
        plt.close(fig)
        figure_paths[gesture.upper()] = str(png)
        print(f"Saved {gesture.upper()}: {png}", flush=True)

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "gestures": "G2-G12; G1 is saved separately",
        "activation_definition": source["quantity"],
        "plot_layout": "One image per gesture; 10 subject panels; channels stay in original 1-10 order; no cross-subject average.",
        "pattern_summary_method": "Count subjects in which each channel ranks in the top 1, top 3, or top 5 for that gesture. A majority means at least 5 of 10 subjects.",
        "gesture_summaries": all_summaries,
        "figures": figure_paths,
        "caution": "These are descriptive relative-activation patterns. Consistent top-ranked channels do not establish shared muscle locations or guarantee gesture recognition in a new subject.",
    }
    out = HERE / "emg_relative_channel_patterns_g2_g12_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "summary": {g: {
            "majority_top3_channels": v["majority_top3_channels"],
            "majority_top5_channels": v["majority_top5_channels"],
            "top3_counts": v["subject_counts_by_channel"]["top3"],
        } for g, v in all_summaries.items()},
        "report": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
