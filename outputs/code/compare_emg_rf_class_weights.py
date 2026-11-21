"""Matched comparison of unweighted and balanced random-forest class weights."""
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.metrics import f1_score

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parents[1]
sys.path.insert(0, str(ROOT / "tracks"))
from emg_ninapro import EMGNinaproTrack


def evaluate(model, X, y, subject, rep, mode):
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

    truths, preds, held = [], [], []
    if mode == "new_subject":
        splits = LeaveOneGroupOut().split(X, y, subject)
        for tr, te in splits:
            fitted = clone(model).fit(X[tr], y[tr])
            preds.extend(fitted.predict(X[te])); truths.extend(y[te])
            held.extend([subject[te][0]] * len(te))
    else:
        for s in sorted(set(subject.tolist())):
            ids = np.flatnonzero(subject == s)
            n_splits = min(5, len(np.unique(rep[ids])))
            for tr0, te0 in GroupKFold(n_splits=n_splits).split(X[ids], y[ids], rep[ids]):
                tr, te = ids[tr0], ids[te0]
                fitted = clone(model).fit(X[tr], y[tr])
                preds.extend(fitted.predict(X[te])); truths.extend(y[te])
                held.extend([s] * len(te))
    truths, preds, held = map(np.asarray, (truths, preds, held))
    by_subject = {
        s: float(f1_score(truths[held == s], preds[held == s], average="macro", zero_division=0))
        for s in sorted(set(held.tolist()))
    }
    vals = np.array(list(by_subject.values()))
    return {
        "pooled_macro_f1": float(f1_score(truths, preds, average="macro", zero_division=0)),
        "mean_subject_macro_f1": float(vals.mean()),
        "sd_subject_macro_f1": float(vals.std()),
        "subject_macro_f1_range": [float(vals.min()), float(vals.max())],
        "per_subject_macro_f1": by_subject,
    }


def main():
    track = EMGNinaproTrack()
    recs = track.load(str(ROOT / "data_cache" / "emg_ninapro"), exercise="E1")
    recs = sorted((r for r in recs if int(r.group[1:]) <= 5), key=lambda r: int(r.group[1:]))
    X, y, subject, rep = track._build(recs)
    models = {
        "unweighted": track.baseline({"seed": 0, "imbalance": "none"}),
        "balanced": track.baseline({"seed": 0, "imbalance": "balanced"}),
    }
    results = {mode: {name: evaluate(model, X, y, subject, rep, mode)
                      for name, model in models.items()}
               for mode in ("within_subject", "new_subject")}
    for mode, table in results.items():
        a, b = table["unweighted"], table["balanced"]
        table["balanced_minus_unweighted_mean_subject_macro_f1"] = (
            b["mean_subject_macro_f1"] - a["mean_subject_macro_f1"])
        table["per_subject_delta_balanced_minus_unweighted"] = {
            s: b["per_subject_macro_f1"][s] - a["per_subject_macro_f1"][s]
            for s in a["per_subject_macro_f1"]}
    report = {
        "dataset": "Ninapro DB1 E1, S1-S5; cached recordings",
        "windows": int(len(y)),
        "features": "same supplied 50 per-window features",
        "classifier": "same supplied 200-tree Random Forest, seed 0; only class_weight setting differs",
        "class_weight_settings": {"unweighted": "none", "balanced": "balanced"},
        "validation": {
            "within_subject": "GroupKFold by repetition, separately within each subject",
            "new_subject": "LeaveOneGroupOut by subject",
            "scoring": "macro-F1 calculated over held-out predictions; per-subject mean and spread reported",
        },
        "results": results,
        "interpretation_note": "Macro-F1 gives each gesture class equal weight in the score. This tests the weighting option; it does not change the number of training examples.",
    }
    out = CODE_DIR / "emg_rf_class_weight_comparison_s1_s5.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"windows": len(y), "results": results, "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
