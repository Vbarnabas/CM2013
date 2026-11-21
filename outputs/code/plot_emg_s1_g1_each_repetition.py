"""Plot every raw S1/G1 repetition separately across all 10 EMG channels."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_cache" / "emg_ninapro" / "S1_A1_E1.mat"
OUT = ROOT / "outputs" / "visuals" / "emg_s1_g1_each_repetition.png"
FS = 100.0
GESTURE = 1


def main():
    mat = loadmat(DATA)
    emg = np.asarray(mat["emg"], dtype=float)
    labels = np.asarray(mat["restimulus"]).ravel()
    reps = np.asarray(mat["rerepetition"]).ravel()
    rep_ids = sorted(int(r) for r in np.unique(reps[(labels == GESTURE) & (reps > 0)]))
    if emg.ndim != 2 or emg.shape[1] != 10:
        raise ValueError(f"Expected 10 EMG channels, got shape {emg.shape}")
    if not rep_ids:
        raise ValueError("No G1 repetitions found for S1")

    traces = {}
    for rep in rep_ids:
        idx = np.flatnonzero((labels == GESTURE) & (reps == rep))
        if not len(idx) or np.any(np.diff(idx) != 1):
            raise ValueError(f"G1 repetition {rep} is not a contiguous segment")
        traces[rep] = (idx - idx[0]) / FS, emg[idx]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(5, 2, figsize=(13, 16), sharex=False, sharey=True)
    colors = plt.get_cmap("tab10").colors
    ymax = max(float(values.max()) for _, values in traces.values())
    for ch, ax in enumerate(axes.flat):
        for i, (rep, (time_s, values)) in enumerate(traces.items()):
            ax.plot(time_s, values[:, ch], color=colors[i % len(colors)],
                    linewidth=1.1, label=f"Rep {rep}")
        ax.set_title(f"Channel {ch + 1}")
        ax.set_xlabel("Time from gesture start (s)")
        if ch % 2 == 0:
            ax.set_ylabel("Raw envelope amplitude (dataset units)")
        ax.set_ylim(0, ymax * 1.03)
        ax.grid(alpha=0.25)
    handles, labels_legend = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, title="Repetition", ncol=5,
               loc="upper center", bbox_to_anchor=(0.5, 0.94), frameon=False,
               columnspacing=1.2)
    fig.suptitle(
        f"Subject 1 · Gesture 1 · individual repetitions by channel\n"
        f"{len(rep_ids)} repetitions · original amplitudes and sample times · no averaging or normalization",
        fontsize=14, y=0.99)
    fig.subplots_adjust(top=0.89, hspace=0.42, wspace=0.2)
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT}")
    print(f"Repetitions: {rep_ids}")
    print(f"Duration range: {min(len(v) for _, v in traces.values()) / FS:.2f}–"
          f"{max(len(v) for _, v in traces.values()) / FS:.2f} s")


if __name__ == "__main__":
    main()
