"""Audit XB against the original public XC registration and both saved updates."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from . import go2_robust_varied_audit as audit
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_crossed_coverage import summarize
from .go2_robust_crossed_pair import paired, write_pair
from ..experiments.go2_robust_brake_first import brake_first
from ..experiments.go2_robust_context import DECISIONS, SHAPE, load
from ..experiments.go2_robust_plan import SEEDS

XC_PLANS = {
    "xc01": "e7131f862b15b925610c6151be47bafed7e37afccf2924255dc82b5ab305b032",
    "xc02": "5b9fcb2ad942994277ef289659208038b1f9471621d1033d7b48a6c19d15878f",
    "xc03": "475558ffcba739f667d88e306f25e57748d108c559ed9a513ebc949ffd5eb743",
    "xc04": "03cce4d4a6d8211f8aa8001452263bd427924c9acbad5afc84e73bc6dc2d8359",
}


def verify_order(original, reversed_plan):
    # Reverse entire blocks, including their spare lists, without changing
    # which mate, sample clock, physical scene or intervention noise is used.
    expected = sorted(original, key=lambda case: case["train_block"], reverse=True)
    require(len(expected) == len(reversed_plan) == 576, "wrong schedule size")
    for old, new in zip(expected, reversed_plan, strict=True):
        block = old["train_block"]
        prefix, suffix = old["name"].split(f"-b{block}-")
        require(new == dict(old, train_block=1-block, name=f"{prefix}-b{1-block}-{suffix}"),
                "changed XC case or ordering")


def verify_updates(first, second):
    w1, v1, step1 = first
    w2, v2, step2 = second
    require((step1, step2) == (1, 2), "unexpected checkpoint order")
    brake = np.isin(np.arange(SHAPE[0]) % len(DECISIONS), (3, 4, 5, 6))
    for label, before, after in (("actor", w1, w2), ("critic", v1, v2)):
        require(not before[~brake].any(), "walking head updated before brake in "+label)
        require(np.array_equal(before[brake], after[brake]), "changed braking head in "+label)
    require(w1[brake].any() and w2[~brake].any(), "missing actor update")
    return dict(braking_heads=int(w1[brake].any(axis=1).sum()),
                walking_heads=int(w2[~brake].any(axis=1).sum()))


def replay_pair(root, seed):
    first = 1 + 2*SEEDS.index(seed)
    folders, runs, coverage, updates = [], [], [], {}
    for number, random in ((first, True), (first+1, False)):
        folder = root/f"xb{number:02d}"
        source = f"xc{number:02d}"
        original = read(checked_path(root/source, f"plans/{source}.json", XC_PLANS[source]))
        plan = brake_first(root, seed, random, fingerprint(folder/"plans/initial.npz"))
        verify_order(original, plan)
        run = audit.one(folder, plan, brake_first=True)
        role, _, _, files = run
        checkpoints = []
        for step in (1, 2):
            path = folder/"results"/f"{role}-v{step}.npz"
            checkpoints.append(load(path, files[str(path.relative_to(root))]))
        updates[role] = verify_updates(*checkpoints)
        folders.append(folder)
        runs.append(run)
        coverage.append(summarize(plan, run))
    require(paired(*runs) == [76064, 94864], "wrong brake-first budgets")
    return dict(write_pair(seed, folders, runs, coverage), updates=updates)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    print(json.dumps(replay_pair(args.root, args.seed), indent=2, allow_nan=False))
