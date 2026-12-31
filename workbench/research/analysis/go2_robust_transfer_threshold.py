"""Cross-seed checks of sparse transfer feedback on already executed training pairs."""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_robust_transfer_refit import inputs, evaluate, require, read
from ..experiments.go2_robust_context import head


def calibrate(rows, parent):
    """Preserve the learned state response unless all informative pairs agree.

    A strict threshold is projected onto the interval of successful decisions.
    Contradictions at the same observation are infeasible and preserve the parent.
    A second estimator tests whether state dependence is warranted at all.
    """
    projected, constant = parent.copy(), parent.copy()
    diagnostics = {}
    for h in sorted({r["head"] for r in rows}):
        targets = []
        for r in rows:
            if r["head"] != h:
                continue
            x = np.asarray(r["features"])
            require(x[0] == x[-1] == 1 and head(2, x) == h, "wrong transfer context")
            a, b = r["off"], r["on"]
            require(a["decision"] == b["decision"] and a["release"] == b["release"]
                    and a["command"] == b["command"] and r["first"] >= a["decision"],
                    "unpaired choice")
            if a["passed"] != b["passed"]:
                targets.append((float(parent[h] @ x), int(b["passed"])))
        low = max((-score+1.e-8 for score, y in targets if y), default=-np.inf)
        high = min((-score-1.e-8 for score, y in targets if not y), default=np.inf)
        if low <= high:
            projected[h, 0] += np.clip(0., low, high)
        labels = {y for _, y in targets}
        if len(labels) == 1:
            constant[h, :] = 0.
            constant[h, 0] = 2*next(iter(labels))-1
        diagnostics[str(h)] = dict(informative=len(targets), feasible=bool(low <= high),
                                   unanimous=len(labels)==1,
                                   offset=float(projected[h, 0]-parent[h, 0]))
    return dict(projected=projected, constant=constant), diagnostics


def run(root):
    data = {i: inputs(root/f"ur{i:02}") for i in range(1, 5)}
    result = {}
    for i, (rows, models) in data.items():
        j = i+2 if i <= 2 else i-2
        other = data[j][0]
        def worlds(n):
            return {(c["seed"], c["noise_seed"]) for c in read(root/f"ur{n:02}/plans/ur{n:02}.json")}
        require(worlds(i).isdisjoint(worlds(j)) and len(rows) == len(other) == 64, "cross-seed overlap")
        policies, diagnostics = calibrate(rows, models["parent"])
        trial = evaluate(dict(models, **policies), other)
        trial["train"] = diagnostics
        for name, metrics in trial["summary"].items():
            outcomes = [r["outcome"][name] for r in trial["rows"]]
            metrics["worst_tracking"] = max(r["tracking"] for r in outcomes)
            metrics["low_support"] = sum(r["low_support"] for r in outcomes)
            metrics["worst_hold"] = min(r["hold"] for r in outcomes)
            metrics["switches"] = sum(r["decisions"][name]!=r["decisions"]["parent"] for r in trial["rows"])
        result[f"{i}-on-{j}"] = trial
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    outcomes = run(root)
    (root/"checks/threshold-transfer.json").write_text(json.dumps(outcomes, indent=1, allow_nan=False)+"\n")
    for pair, trial in outcomes.items():
        print(pair, {k:(v["passed"], v["wins"], v["losses"],v["switches"],round(v["tracking"],5))
                     for k,v in trial["summary"].items()})
