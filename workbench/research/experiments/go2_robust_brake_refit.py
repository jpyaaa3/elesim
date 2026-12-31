"""Register a fresh XB braking block on the verified walking checkpoint."""
from pathlib import Path

import numpy as np

from . import go2_robust_context as context
from .go2_robust_brake_first import brake_first
from .go2_robust_plan import SEEDS
from ..analysis import go2_robust_varied_audit as audit
from ..analysis.go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from ..analysis.go2_robust_brake_first import XC_PLANS, verify_order, verify_updates
from ..analysis.go2_robust_compare import matched_pair

BUDGET = 76064


def jobs(seed, prefix):
    index = 1+2*SEEDS.index(seed)
    return (f"{prefix}{index:02d}", f"{prefix}{index+1:02d}")


def _prior(root, job, seed, randomized, record):
    """Bind the paired report to the original plan, raw files and both updates."""
    folder = root/job
    files = record["files"]
    role, stats = record["role"], record["stats"]
    source = "xc"+job[2:]
    original = read(checked_path(root/source, f"plans/{source}.json", XC_PLANS[source]))
    expected = brake_first(root, seed, randomized, stats["initialization"])
    verify_order(original, expected)
    path = folder/"plans"/(job+".json")
    branch, _, _, blocks = audit._registration(read(path), expected, stats["initialization"],
                                               brake_first=True)
    require(branch == role and stats["steps"] == 170928 and
            stats["updates"] == stats["update_opportunities"] == 2, "unverified prior training")
    tracked = {}
    _, arch = audit._inputs(folder, path, tracked)
    require(arch == stats["architecture"], "different XB architecture")
    initial = folder/"plans/initial.npz"
    sha = stats["initialization"]
    w, v, step = context.load(initial, sha)
    require(step == 0 and not w.any() and not v.any(), "nonzero XB initialization")
    log = folder/"results"/(role+".json")
    tracked[str(log.relative_to(root))] = fingerprint(log)
    stages = []
    trials = iter(record["trials"])
    valid = discarded = 0
    reasons = set()
    for j, (cases, row) in enumerate(zip(blocks, read(log), strict=True)):
        remaining = cases[0]["train_budget"]
        require(row["from_sha256"] == sha and row["batch"] == j and row["steps"] == remaining
                and row["plan_hash"] == fingerprint(path), "broken parent chronology")
        batch = []
        measures = []
        for i, item in enumerate(row["trajectories"]):
            c = cases[i]
            trial = next(trials, None)
            require(trial and item["name"] == trial["case"] == c["name"]
                    and trial["registration_sha256"] == digest(c)
                    and trial["block"] == j and 0 < trial["steps"] == item["steps"] <= remaining,
                    "changed parent trajectory")
            remaining -= item["steps"]
            raw = f'{job}/results/{c["name"]}.npz'
            checked_path(root, raw, item["sha256"])
            tracked[raw] = item["sha256"]
            credit = raw[:-4]+".credit.npz"
            with np.load(checked_path(root, credit, files[credit]), allow_pickle=False) as z:
                batch.append((c, dict(z)))
            tracked[credit] = files[credit]
            measures.append(trial)
        require(not remaining, "incomplete XB budget")
        _, exclusions = context.matched(batch)
        for trial, reason in zip(measures, exclusions, strict=True):
            require(trial["used"] is (not reason) and trial["discard_reason"] == reason,
                    "changed parent credit")
            if reason:
                discarded += 1
                reasons.add(reason)
            else:
                valid += 1
        a, b, fit = context.improve(batch, w, v)
        audit._compare(row["statistics"], fit, "prior statistics")
        require(digest(row["coverage"]) == digest(context.coverage(cases, batch, fit)),
                "changed prior coverage")
        sha = row["to_sha256"]
        file = f"{job}/results/{role}-v{j+1}.npz"
        tracked[file] = sha
        weights = context.load(checked_path(root, file, sha), sha)
        stages.append(weights)
        w, v, step = weights
        audit._compare(w, a, "prior actor")
        audit._compare(v, b, "prior critic")
    verify_updates(*stages)
    require(next(trials, None) is None and stats["valid"] == valid and stats["discarded"] == discarded
            and stats["discard_reasons"] == sorted(reasons) and stats["actor"] == sha
            and files == tracked, "incomplete XB report")
    return blocks[0]


def _continuation(block, sha, reports):
    """The worker numbers batches locally but reads the update index from V2."""
    return [dict(case, name=case["name"]+"-refit", robust=dict(case["robust"], sha256=sha),
                 xb_reports=reports) for case in block]


def registered(root, seed):
    root = Path(root)
    parents = jobs(seed, "xb")
    paths = [root/j/"checks/training.json" for j in parents]
    require(all(p.is_file() and not p.is_symlink() for p in paths), "paired XB training.json required")
    records = [read(p) for p in paths]
    require(matched_pair(*records) == seed, "different parent seed")
    hashes = {j: fingerprint(p) for j, p in zip(parents, paths, strict=True)}
    plans = []
    for j, randomized, record in zip(parents, (True, False), records, strict=True):
        block = _prior(root, j, seed, randomized, record)
        plans.append(_continuation(block, record["stats"]["actor"], hashes))
    return plans, records


def plan_pair(root, seed):
    """Return random and nominal schedules together. Never use unpaired summaries."""
    return registered(root, seed)[0]
