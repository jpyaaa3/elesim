"""Conservative single-decision update on the published CT/XC training pairs.

The second training block uses the original walk policy, so the two blocks
cannot be summed as a joint rollout. Never use a validation stream here.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .go2_compound_score import commanded, velocity
from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_out_of_sample import REPORTS
from ..experiments.go2_robust_context import SHAPE, head, matched


def measure(rows, cmd, n):
    """Training proxy only. Final hold alone cannot certify Stand or nonrevocation."""
    require(len(rows) > 350 and n >= 350, "missing tracking observations")
    active = cmd != 0.
    ratio = velocity(rows)[150:350].mean(0)[active] / cmd[active]
    error = float(np.max(abs(ratio - 1.)) * 100)
    stable = len(rows) == n + 221 and np.all(rows[-100:, 9] > 0.)
    safe = np.max(abs(rows[:, 4:6])) <= 10.
    safe = safe and not rows[:, 7:9].any() and np.min(rows[:, 3]) >= .20
    return error, bool(stable and safe and error <= 10. + 1e-8)


def pairs(folder, seed):
    path = folder / "checks/training.json"
    require(fingerprint(path) == REPORTS[folder.name], "changed public report")
    report = read(path)
    require(report["stats"]["seed"] == seed, "unexpected training seed")

    def checked(name):
        f = folder / name
        require(fingerprint(f) == report["files"][str(f.relative_to(folder.parent))], name)
        return f

    plan = read(checked("plans/" + folder.name + ".json"))
    cases = {c["name"]: c for c in plan}
    groups = defaultdict(list)
    for trial in report["trials"]:
        if not trial["used"]:
            continue
        c = cases[trial["case"]]
        base = "results/" + c["name"]
        with np.load(checked(base + ".credit.npz"), allow_pickle=False) as z:
            credit = dict(z)
        with np.load(checked(base + ".npz"), allow_pickle=False) as z:
            error, good = measure(z["rows"], commanded(c, 1)[0], c["n"])
        i, = credit["experiment"]
        o = credit["options"][i]
        tick = int(o[0])
        walk = float(credit["reward"][tick:c["n"]].sum())
        total = float(credit["returns"][i])
        require(abs(credit["reward"][tick:].sum() - total) < 1e-8, "wrong return")
        groups[c["robust"]["noise"]].append((
            (c, credit), o, walk, total, error, good and not trial.get("issues") and not trial["fault"]))
    for group in groups.values():
        require(len(group) == 2 and matched([x[0] for x in group])[1] == ["", ""], "unmatched")
        off, on = sorted(group, key=lambda x: x[1][2])
        c = on[0][0]
        o = on[1]
        require(off[1][2] == 0 and o[2] == 1 and (o[0] >= c["n"]) == bool(c["train_block"]),
                "wrong action phase")
        yield dict(block=c["train_block"], head=head(int(o[1]), o[7:]), x=o[7:],
                   walk=on[2]-off[2], total=on[3]-off[3], tracking=on[4]-off[4],
                   loss=off[5] and not on[5], rescue=on[5] and not off[5])


def approve(rows):
    """A single deletion must preserve a strict majority in every objective."""
    if len(rows) < 3 or any(r["loss"] for r in rows):
        return False
    metrics = [lambda r: r["total"] > 0]
    if not rows[0]["block"]:
        metrics += [lambda r: r["walk"] > 0, lambda r: r["tracking"] <= 0]
    return all(2 * (sum(test(r) for r in rows) - 1) > len(rows) - 1 for test in metrics)


def update(rows):
    weights = np.zeros(SHAPE)
    groups = defaultdict(list)
    for row in rows:
        groups[row["head"]].append(row)
    for key, group in groups.items():
        require(len({r["block"] for r in group}) == 1, "mixed phase")
        if not approve(group):
            continue
        x = np.asarray([r["x"] for r in group])
        y = np.array([1. if r["total"] > 0 and (r["block"] or
                      (r["walk"] > 0 and r["tracking"] <= 0)) else -1. for r in group])
        weights[key] = np.linalg.solve(x.T @ x + .5 * np.eye(SHAPE[1]), x.T @ y)
    return weights


def score(weights, held):
    rows = [r for r in held if weights[r["head"]] @ r["x"] > 0.]
    return dict(available=len(held), selected=len(rows),
                walk=sum(r["walk"] for r in rows), total=sum(r["total"] for r in rows),
                tracking_delta_pp=sum(r["tracking"] for r in rows),
                worse_tracking=sum(r["tracking"] > 0 for r in rows),
                loss=sum(r["loss"] for r in rows), rescue=sum(r["rescue"] for r in rows),
                worst=min([0.] + [r["total"] for r in rows]))


def evaluate(root):
    for train, test in [(("ct01", "xc01"), "ct03"), (("ct02", "xc02"), "ct04")]:
        examples = [r for j in train for r in pairs(root/j, 1216201)]
        weights = update(examples)
        held = list(pairs(root/test, 1216202))
        for block in (0, 1):
            training = [r for r in examples if r["block"] == block]
            sample = [r for r in held if r["block"] == block]
            # One CT01 brake pair was not credited in the frozen registration.
            expected = (140, 111 if test == "ct03" else 112)
            require(len(training) == expected[block]
                    and len(sample) == (48 if block else 60), "missing samples")
            yield dict(train=train, test=test, block=block, train_pairs=len(training),
                       heads=sorted({r["head"] for r in training if weights[r["head"]].any()}),
                       **score(weights, sample))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(list(evaluate(parser.parse_args().root)), allow_nan=False, indent=2))
