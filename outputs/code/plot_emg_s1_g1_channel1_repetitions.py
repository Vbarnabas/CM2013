"""Plot the ten raw S1/G1 repetition traces for channel 1 only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data_cache" / "emg_ninapro" / "S1_A1_E1.mat"
OUT = ROOT / "outputs" / "visuals" / "emg_s1_g1_channel1_each_repetition.png"
FS = 100.0


def main():
    mat = loadmat(DATA)
    emg = np.asarray(mat["emg"], dtype=float)
    labels = np.asarray(mat["restimulus"]).ravel()
    reps = np.asarray(mat["rerepetition"]).ravel()
    rep_ids = sorted(int(r) for r in np.unique(reps[(labels == 1) & (reps > 0)]))
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    colors = plt.get_cmap("tab10").colors
    ymax = 0.0
    for i, rep in enumerate(rep_ids):
        idx = np.flatnonzero((labels == 1) & (reps == rep))
        if not len(idx) or np.any(np.diff(idx) != 1):
            raise ValueError(f"G1 repetition {rep} is not a contiguous segment")
        signal = emg[idx, 0]
        time_s = np.arange(len(signal)) / FS
        ymax = max(ymax, float(signal.max()))
        color = colors[i % len(colors)]
        smooth = savgol_filter(signal, window_length=7, polyorder=2, mode="interp")
        ax.plot(time_s, signal, color=color, linewidth=0.7, alpha=0.22)
        ax.plot(time_s, smooth, color=color, linewidth=1.8,
                label=f"Rep {rep}")
    ax.set_title("Subject 1 · Gesture 1 · Channel 1\n10 separate repetitions · light 70 ms smoothing · no averaging/normalization")
    ax.set_xlabel("Time from gesture start (s)")
    ax.set_ylabel("Raw envelope amplitude (dataset units)")
    ax.set_ylim(0, ymax * 1.05)
    ax.grid(alpha=0.25)
    ax.legend(title="Repetition (faint = raw, solid = smoothed)", ncol=5, frameon=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT}")
    print(f"Repetitions: {rep_ids}")


if __name__ == "__main__":
    main()
