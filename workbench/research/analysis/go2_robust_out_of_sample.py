"""Cross-fit one walking intervention from published CT/XC training credits only."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_return_split import audit, summary
from ..experiments.go2_robust_context import DECISIONS, FAMILIES, FEATURES

# Each training report binds the registration and individual credit files.
REPORTS = {
    "ct01": "9902493ff278840366366acb514060e8a45889fb023a36a757a61fa432243409",
    "ct02": "59098ea4912dac2638738f303f1fcc614c66358b9662af5030ef5ae3bdbc5179",
    "ct03": "d26348fcf56b59d793a0448b7a04c7fd0a3ccf3321fea5e3bc66ee07246bac60",
    "ct04": "fd3994bd7cb6dc78ff80ec8bba42a5abeae039178cf60d97d0b6683351d47b2d",
    "xc01": "4e2de20182a1dd61a8bb082834784dcf3aa4a678c17922cf7e7b401428f02b01",
    "xc02": "62d94e39f551b7dadeae978d34c3cb2a8664e7140b159216268d12d9c822e833",
}


def state(row):
    return row["head"], tuple(row["observation"])


def predict(train, held):
    """Use only sensor features for prediction. A missing head keeps zero action."""
    groups = defaultdict(list)
    for row in train:
        groups[row["head"]].append(row)
    weights = {}
    for head, examples in groups.items():
        x = np.asarray([r["observation"] for r in examples])
        y = np.asarray([[r["walk"], r["total"]] for r in examples])
        weights[head] = np.linalg.solve(x.T @ x + .5*np.eye(x.shape[1]), x.T @ y)
    return np.array([r["observation"] @ weights[r["head"]] if r["head"] in weights
                     else (0., 0.) for r in held])


def score(held, selected):
    results = np.array([[r["walk"], r["brake"], r["total"]] for r in held])
    values = results[selected]
    return dict(selected=len(values), walk=float(values[:, 0].sum()),
                brake=float(values[:, 1].sum()), total=float(values[:, 2].sum()),
                walk_losses=int((values[:, 0] < 0).sum()),
                worst=float(values[:, 2].min(initial=0.)),
                total_matches=int((selected == (results[:, 2] > 0)).sum()))


def fold(groups, training, test, *, purge=False):
    require(test not in training and training and len(set(training)) == len(training),
            "invalid training fold")
    held = groups[test]
    train = [r for job in training for r in groups[job]]
    require(held and train, "empty fold")
    known = {state(r) for r in train}
    overlap = sum(state(r) in known for r in held)
    if purge:
        held_states = {state(r) for r in held}
        train = [r for r in train if state(r) not in held_states]
    walk, total = predict(train, held).T
    heads = {r["head"] for r in train}
    by_head = {}
    for h in sorted({r["head"] for r in held}):
        family, decision = divmod(h, len(DECISIONS))
        indices = [i for i, r in enumerate(held) if r["head"] == h]
        by_head[FAMILIES[family]+"/"+DECISIONS[decision]] = score(
            [held[i] for i in indices], total[indices] > 0)
    return dict(test=test, training=training, purge=purge, n_train=len(train), n_test=len(held),
                shared_before_purge=overlap, unsupported=sum(r["head"] not in heads for r in held),
                different_choices=int(((walk > 0) != (total > 0)).sum()),
                total=score(held, total > 0), total_by_head=by_head, walk=score(held, walk > 0),
                both=score(held, (walk > 0) & (total > 0)))


def evaluate(root):
    groups, stats, seeds = {}, {}, {}
    for job, expected in REPORTS.items():
        path = root/job/"checks/training.json"
        require(fingerprint(path) == expected, "changed training evidence "+job)
        seeds[job] = read(path)["stats"]["seed"]
        rows = audit(root/job)
        require(len(rows) == len({r["pair"] for r in rows}) == (80 if job.startswith("xc") else 60)
                and all(len(r["observation"]) == len(FEATURES) for r in rows), "walking coverage")
        groups[job] = rows
        stats[job] = summary(rows)
    folds = []
    for jobs in (("ct01", "ct03", "xc01"), ("ct02", "ct04", "xc02")):
        for test in jobs:
            others = [name for name in jobs if name != test]
            for training in ([others[0]], [others[1]], others):
                for purge in (False, True):
                    row = fold(groups, training, test, purge=purge)
                    row["independent_seed"] = all(seeds[j] != seeds[test] for j in training)
                    folds.append(row)
    return dict(reports=REPORTS, stats=stats, folds=folds)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root), indent=2, allow_nan=False))
