"""Rank channels within each gesture for S1, then summarize ranks."""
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
    profiles = np.asarray(source["profiles_fraction"]["S1"], dtype=float)
    gestures = [f"G{i:02d}" for i in range(1, profiles.shape[0] + 1)]
    channels = np.arange(1, profiles.shape[1] + 1)

    # Rank 1 is the largest activation share for that gesture.
    orders = np.argsort(-profiles, axis=1, kind="stable")
    ranks = np.empty_like(orders)
    for gi, order in enumerate(orders):
        ranks[gi, order] = np.arange(1, len(channels) + 1)

    mean_rank = ranks.mean(axis=0)
    modal_rank, modal_count = [], []
    for ci in range(len(channels)):
        counts = np.bincount(ranks[:, ci], minlength=len(channels) + 1)[1:]
        modal_rank.append(int(np.flatnonzero(counts == counts.max())[0] + 1))
        modal_count.append(int(counts.max()))

    per_gesture = {}
    for gi, gesture in enumerate(gestures):
        per_gesture[gesture] = {
            "channel_order_high_to_low": [int(channels[i]) for i in orders[gi]],
            "activation_share_percent_by_channel": {
                f"ch{channels[ci]}": float(100 * profiles[gi, ci])
                for ci in range(len(channels))
            },
            "rank_by_channel": {
                f"ch{channels[ci]}": int(ranks[gi, ci])
                for ci in range(len(channels))
            },
        }

    summary = {
        f"ch{channels[ci]}": {
            "mean_rank_across_gestures": float(mean_rank[ci]),
            "most_frequent_rank": int(modal_rank[ci]),
            "gestures_at_most_frequent_rank": int(modal_count[ci]),
        }
        for ci in range(len(channels))
    }
    mean_order = [int(channels[i]) for i in np.argsort(mean_rank, kind="stable")]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 7),
                                 gridspec_kw={"width_ratios": [1.45, 1]},
                                 constrained_layout=True)
    im = ax.imshow(ranks, aspect="auto", cmap="viridis_r", vmin=1, vmax=10)
    ax.set_xticks(range(10), [f"Ch {c}" for c in channels], rotation=45, ha="right")
    ax.set_yticks(range(len(gestures)), gestures)
    ax.set_title("Per-gesture channel ranks\n(1 = highest relative activation)")
    ax.set_xlabel("Channel")
    ax.set_ylabel("Gesture")
    for gi in range(len(gestures)):
        for ci in range(len(channels)):
            ax.text(ci, gi, str(ranks[gi, ci]), ha="center", va="center",
                    color="white" if ranks[gi, ci] <= 3 or ranks[gi, ci] >= 8 else "black",
                    fontsize=8)
    fig.colorbar(im, ax=ax, shrink=.8, label="Rank (1 = most active)")

    sort_ix = np.argsort(mean_rank)
    bx.barh([f"Ch {channels[i]}" for i in sort_ix], mean_rank[sort_ix],
            color="#4c78a8")
    bx.invert_yaxis()
    bx.set_xlim(1, 10)
    bx.set_xticks(range(1, 11))
    bx.set_xlabel("Mean rank across 12 gestures (lower = usually more active)")
    bx.set_title("Average channel rank")
    bx.grid(axis="x", alpha=.25)
    fig.suptitle("S1 only · relative channel activation rank by gesture", fontsize=15)

    VISUALS.mkdir(parents=True, exist_ok=True)
    png = VISUALS / "emg_channel_activation_rank_by_gesture_s1.png"
    fig.savefig(png, dpi=180)
    plt.close(fig)
    report = {
        "subject": "S1 only",
        "gesture_count": len(gestures),
        "ranking": "Within each gesture, sort mean calibrated relative activation share from highest to lowest; rank 1 is highest.",
        "summary_method": "Report each channel's average rank and most frequent rank across gestures; rank 1 is strongest.",
        "mean_rank_order_high_to_low_activation": mean_order,
        "mean_rank_order_note": "Order channels by average rank from strongest (lowest mean rank) to weakest.",
        "per_channel_summary": summary,
        "per_gesture": per_gesture,
        "source_profiles": str(SOURCE),
        "figure": str(png),
        "caution": "This ranks activation within S1 only. A stable average order across gestures is not itself a gesture classifier or proof that channel locations match across people.",
    }
    out = HERE / "emg_channel_activation_rank_by_gesture_s1.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"per_gesture_orders": {
        g: " > ".join(f"Ch{c}" for c in x["channel_order_high_to_low"])
        for g, x in per_gesture.items()},
        "mean_rank_order": mean_order,
        "per_channel_summary": summary,
        "figure": str(png), "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
