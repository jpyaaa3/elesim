"""Replay both registered training arms and count shared measured decision cells."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

from . import go2_robust_varied_audit as audit
from .go2_robust_acceptance_registry import fingerprint, require
from .go2_robust_crossed_coverage import summarize
from ..experiments.go2_robust_crossed_plan import crossed, SEEDS


def paired(dr, nominal):
    a, b = dr[1], nominal[1]
    require(a.randomized and not b.randomized and not a.teacher and not b.teacher
            and a.seed == b.seed and a.architecture == b.architecture
            and a.initialization == b.initialization and a.steps == b.steps
            and a.updates == b.updates == a.update_opportunities == b.update_opportunities == 2,
            "incomparable training arms")
    blocks = []
    for block in range(2):
        ticks = [sum(t["steps"] for t in arm[2] if t["block"] == block) for arm in (dr, nominal)]
        require(ticks[0] == ticks[1] > 0, "unequal update budgets")
        blocks.append(ticks[0])
    require(sum(blocks) == a.steps, "unexpected block")
    return blocks


def replay_pair(root, seed):
    start = 1 + 2*SEEDS.index(seed)
    folders = [root/f"xc{i:02d}" for i in (start, start+1)]
    runs, reports = [], []
    for folder, random in zip(folders, (True, False), strict=True):
        initial = fingerprint(folder/"plans/initial.npz")
        plan = crossed(root, seed, random, initial)
        result = audit.one(folder, plan)
        reports.append(summarize(plan, result))
        runs.append(result)
    return write_pair(seed, folders, runs, reports)


def write_pair(seed, folders, runs, reports):
    ticks = paired(*runs)
    shared = dict(seed=seed, ticks_per_update=ticks)
    for key in ("used_pairs", "used_without_physical_issue"):
        sets = [{(c["head"], c["family"]) for c in r["cells"] if c[key]} for r in reports]
        shared[key] = dict(dr=len(sets[0]), nominal=len(sets[1]), common=len(sets[0] & sets[1]),
                           dr_only=sorted(sets[0]-sets[1]), nominal_only=sorted(sets[1]-sets[0]))
    for folder, run, coverage in zip(folders, runs, reports, strict=True):
        role, report, trials, files = run
        shared[role] = report.actor
        record = dict(role=role, stats=asdict(report), trials=trials, files=files)
        for name, value in (("training", record), ("coverage", coverage)):
            (folder/"checks"/f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    return shared


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    print(json.dumps(replay_pair(args.root, args.seed), indent=2, allow_nan=False))
