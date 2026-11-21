"""Rerun the notebook's no-normalisation vs calibrated channel-RMS table."""
from pathlib import Path
import json
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tracks"))
from adapter import Recording
from emg_ninapro import EMGNinaproTrack


def prepare(records):
    output = []
    for rec in records:
        reps = np.asarray(rec.meta["rep"])
        cal = np.isin(reps, [1, 2])
        score = np.isin(reps, np.arange(3, 11))
        rms = np.sqrt(np.mean(np.asarray(rec.epochs["emg"])[cal] ** 2, axis=(0, 1)))
        rms[rms < 1e-12] = 1.0
        meta = rec.meta.copy()
        meta["rep"] = reps[score]
        meta["channel_rms"] = rms
        output.append(Recording(
            group=rec.group, fs=rec.fs,
            epochs={k: np.asarray(v)[score] for k, v in rec.epochs.items()},
            labels=np.asarray(rec.labels)[score], meta=meta))
    return output


class CalibratedTrack(EMGNinaproTrack):
    def preprocess(self, rec, cfg=None):
        method = self._cfg(cfg).get("normalisation", "none")
        if method == "none":
            return rec
        if method != "rms":
            raise ValueError(method)
        epochs = rec.epochs.copy()
        epochs["emg"] = epochs["emg"] / rec.meta["channel_rms"]
        return rec.replace_epochs(epochs)


def main():
    track = CalibratedTrack()
    track.declare_cfg_keys("normalisation")
    loaded = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    records = sorted([r for r in loaded if 1 <= int(r.group[1:]) <= 10],
                     key=lambda r: int(r.group[1:]))
    if len(records) != 10:
        raise RuntimeError(f"Expected S1-S10, found {len(records)} subjects")
    records = prepare(records)
    assert sum(len(r.labels) for r in records) == 21802

    settings = {"Baseline": "none", "Channel RMS": "rms"}
    runs = []
    results = {}
    for name, method in settings.items():
        cfg = {"normalisation": method, "seed": 0, "select": "none",
               "imbalance": "balanced"}
        print(f"Running {name}...", flush=True)
        start = time.time()
        results[name] = track.evaluate_modes(records, cfg=cfg)
        runs.append({
            "name": name, "cfg": cfg, "seconds": time.time() - start,
            "modes": {mode: {
                "split_unit": value["split_unit"],
                "spread": value["spread"]["macro_f1"],
                "per_subject": value["per_group"],
            } for mode, value in results[name].items()},
        })
        for mode, value in results[name].items():
            print(f"  {mode}: {value['summary']}", flush=True)
    for mode in ("within_subject", "new_subject"):
        assert np.array_equal(results["Baseline"][mode]["y_true"],
                              results["Channel RMS"][mode]["y_true"])
    report = {
        "rerun_date": "2026-11-20",
        "dataset": "Ninapro DB1 E1, subjects S1-S10",
        "window_ms": 200, "step_ms": 150,
        "calibration_repetitions": [1, 2],
        "scoring_repetitions": list(range(3, 11)),
        "scoring_windows": int(sum(len(r.labels) for r in records)),
        "protocol": "No-normalisation vs per-channel RMS using calibration data only; same windows and folds; 50 original features; supplied balanced 200-tree RF.",
        "results": runs,
        "matched_labels_groups_folds": True,
    }
    out = HERE / "emg_channel_normalisation_rerun_s1_s10.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    print("Saved", out)


if __name__ == "__main__":
    main()
