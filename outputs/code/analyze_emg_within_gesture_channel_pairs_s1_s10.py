"""Find repeatable within-gesture channel-share differences across S1-S10."""
from pathlib import Path
import itertools
import json

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "emg_relative_channel_activation_by_gesture_s1_s10.json"


def main():
    data = json.loads(SOURCE.read_text())
    subjects = [f"S{i}" for i in range(1, 11)]
    labels = [f"G{i:02d}" for i in range(1, 13)]
    per_gesture = {}

    for gi, gesture in enumerate(labels):
        # Percent of total calibrated activity for each subject × channel.
        values = np.asarray([data["profiles_fraction"][s][gi] for s in subjects]) * 100.0
        relations = []
        for i, j in itertools.combinations(range(10), 2):
            diffs = values[:, i] - values[:, j]
            n_i_higher = int(np.sum(diffs > 0))
            n_j_higher = int(np.sum(diffs < 0))
            if n_i_higher >= 8:
                high, low, directed_gap = i + 1, j + 1, diffs
                consistency = n_i_higher
            elif n_j_higher >= 8:
                high, low, directed_gap = j + 1, i + 1, -diffs
                consistency = n_j_higher
            else:
                continue
            median_gap = float(np.median(directed_gap))
            if median_gap < 3.0:
                continue
            relations.append({
                "higher_channel": int(high),
                "lower_channel": int(low),
                "subjects_same_direction": consistency,
                "subjects_tested": 10,
                "median_gap_percentage_points": median_gap,
                "subjects_with_gap_at_least_5_points": int(np.sum(directed_gap >= 5.0)),
                "gap_by_subject_percentage_points": {
                    s: float(gap) for s, gap in zip(subjects, directed_gap)
                },
            })
        relations.sort(key=lambda r: (-r["subjects_same_direction"],
                                     -r["median_gap_percentage_points"]))
        per_gesture[gesture] = {
            "pair_relations_meeting_screen": relations,
            "top_candidate_relations": relations[:3],
            "screen_rule": "Same direction in at least 8/10 subjects and median within-subject gap at least 3 percentage points.",
        }

    report = {
        "dataset": "Ninapro DB1 E1, S1-S10",
        "quantity": "Within each subject and gesture, subtract one channel's mean calibrated relative activation share from another's. Gaps are expressed in percentage points.",
        "calibration_and_scoring": "Per-channel RMS from repetitions 1-2; gesture profiles average repetitions 3-10.",
        "selection_note": "Pairwise channel relations are screened within each gesture, not from pooled/averaged subject profiles. Top candidates are exploratory because 45 pairs are inspected per gesture.",
        "per_gesture": per_gesture,
    }
    out = HERE / "emg_within_gesture_channel_pair_patterns_s1_s10.json"
    out.write_text(json.dumps(report, indent=2))
    concise = {}
    for gesture, details in per_gesture.items():
        concise[gesture] = [
            f"Ch{r['higher_channel']} > Ch{r['lower_channel']} in "
            f"{r['subjects_same_direction']}/10; median gap "
            f"{r['median_gap_percentage_points']:.1f} pp"
            for r in details["top_candidate_relations"]
        ]
    print(json.dumps({"screen_rule": ">=8/10 same direction; median gap >=3 pp",
                      "top_relations_by_gesture": concise,
                      "report": str(out)}, indent=2))


if __name__ == "__main__":
    main()
