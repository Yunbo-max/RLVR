"""Within-seed paired analysis by official test problem, in percentage points."""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text())


def paired(base, arm):
    def values(d):
        rows = d["rows"]
        if len({x["problem_id"] for x in rows}) != len(rows):
            raise ValueError("duplicate problem")
        return {
            (x["problem_id"], x["source_id"], x["total_tests"]): (
                int(x["all_pass"]),
                x["passes"] / x["total_tests"],
            )
            for x in rows
        }

    a, b = values(base), values(arm)
    if not a or a.keys() != b.keys():
        raise ValueError("unpaired evaluation")
    diff = np.array([b[i] for i in a]) - np.array(list(a.values()))
    wins = int(sum(diff[:, 0] > 0))
    losses = int(sum(diff[:, 0] < 0))
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    rng = np.random.default_rng(1701)
    ci = np.percentile(
        100 * diff[rng.integers(len(a), size=(10000, len(a)))].mean(1),
        [2.5, 97.5],
        axis=0,
    )
    return {
        "new": wins,
        "regressed": losses,
        "mcnemar_exact_p": p,
        "delta_pp": (100 * diff.mean(0)).tolist(),
        "paired_95pct_by_metric": ci.T.tolist(),
    }


def summarize(root, arms):
    ref = "original" if "original" in arms else arms[0]

    def plan(arm):
        d = read(root / arm / "plan.json")
        if d.pop("arm") != arm:
            raise ValueError("wrong arm")
        return d

    identity = plan(ref)
    frozen = read(root / ref / "frozen.json")
    reference = read(root / ref / "complete.json")
    result = {
        "reference": ref,
        "metrics": ["pass_at_1", "mean_test_pass_fraction"],
        "arms": {},
    }
    for name in arms:
        folder = root / name
        if plan(name) != identity or read(folder / "frozen.json") != frozen:
            raise ValueError(
                "different plans or frozen outputs, inspect before pooling"
            )
        final = read(folder / "complete.json")
        if len(final["rows"]) != identity["evaluation"]:
            raise ValueError("incomplete cohort")
        rounds = [
            read(folder / f"round_{i}" / "summary.json")
            for i in range(identity["rounds"])
        ]
        result["arms"][name] = {
            "scores_pct": [100 * final[m] for m in result["metrics"]],
            "vs_frozen": paired(frozen, final),
            "vs_reference": paired(reference, final),
            "steps": sum(x["step"] for x in rounds),
            "training_hours": sum(x["wall_s"] for x in rounds) / 3600,
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("arms", nargs="+")
    a = p.parse_args()
    print(json.dumps(summarize(a.root, a.arms), indent=2))
