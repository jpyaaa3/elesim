"""Replay individual training processes and pool signed trials, never per-plant weights."""
import json
from pathlib import Path
import sys

from .go2_robust_brake_refit import (_trial, audit, checked_path, context, digest, fingerprint,
                                     read, require, verify_refit)
from ..experiments.go2_robust_payload_plan import BUDGET, registered


def pool(root, last, preview=False):
    require(last in (7, 8, 15, 16), "invalid branch end")
    batch, schedule, measures, files = [], [], [], {}
    anchor = None
    for i in range(last-6 if last%8 else last, last+1):
        job = f"um{i:02}"
        folder = root/job
        path = folder/"plans"/(job+".json")
        cases, parent = registered(root, job)
        require(read(path) == cases, "unregistered payload plan")
        feet, arch = audit._inputs(folder, path, files, repeat=True)
        role = cases[0]["branch"]
        sha = cases[0]["robust"]["sha256"]
        initial = checked_path(folder, "plans/initial.npz", sha)
        before = context.load(initial, sha)
        require(before[2] == 2 and anchor in (None, (arch, sha, role, parent)), "mixed parents")
        anchor = (arch, sha, role, parent)
        schedule.extend(cases)
        if preview:
            continue
        log = folder/"results"/(role+".json")
        files[str(log.relative_to(root))] = fingerprint(log)
        row, = read(log)
        remaining = cases[0]["train_budget"]
        require(row["steps"] == remaining and row["batch"] == 0 and row["from_sha256"] == sha
                and row["plan_hash"] == fingerprint(path), "incorrect shard budget or actor")
        local = []
        for index, item in enumerate(row["trajectories"]):
            c, _, credit, m = _trial(folder, cases[index], item, remaining, row,
                                     initial, feet, *before[:2], files, repeat=True)
            local.append((c, credit))
            measures.append(m)
            remaining -= m["steps"]
        require(remaining == 0, "missing payload trials")
        w, v, stats = context.improve(local, *before[:2])
        audit._compare(stats, row["statistics"], "assembly statistics")
        require(digest(context.coverage(cases, local, stats)) == digest(row["coverage"]), "assembly coverage")
        target = checked_path(folder, f"results/{role}-v3.npz", row["to_sha256"])
        verify_refit(before, context.load(target, row["to_sha256"]), (w, v), repeat=True)
        batch.extend(local)
    require(len(schedule) == 256 and sum(c["n"]+220 for c in schedule if not c["train_reserve"]) == BUDGET,
            "wrong combined budget")
    if preview:
        return
    batch.sort(key=lambda pair: pair[0]["train_slot"])
    actor, critic, stats = context.improve(batch, *before[:2])
    checkpoint = folder/"checks"/"pooled.npz"
    if not checkpoint.exists():
        context.save(checkpoint, actor, critic, 3)
    saved = fingerprint(checkpoint)
    changed = verify_refit(before, context.load(checkpoint, saved), (actor, critic), repeat=True)
    report = dict(parent=sha, actor=saved, architecture=arch, role=role, steps=BUDGET, changed=changed,
                  coverage=context.coverage(schedule, batch, stats), trials=measures, files=files)
    (folder/"checks"/"pooled.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(role, saved, changed, report["coverage"]["fitted_pairs"])


if __name__ == "__main__":
    pool(Path(sys.argv[1]), int(sys.argv[2]), "--preview" in sys.argv[3:])
