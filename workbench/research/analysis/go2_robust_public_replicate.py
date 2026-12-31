"""Verify exposed 20-case controls across update orders and independent seeds.

This report cannot qualify a checkpoint for selection or held-out testing.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_public_summary import public, GROUPS
from .go2_robust_acceptance_registry import fingerprint, read, require

TRAINING = {"aligned": ("xc01", "xc02", 1216201),
            "settle1": ("zt01", "zt02", 1216201),
            "settle2": ("zt03", "zt04", 1216202),
            "phase1": ("zq01", "zq02", 1216201),
            "phase2": ("zq03", "zq04", 1216202),
            "refit": ("xr01", "xr02", 1216201),
            "brake-first": ("xb01", "xb02", 1216201),
            "second": ("xc03", "xc04", 1216202)}


def ledger(root, group):
    dr, nom, seed = TRAINING[group]
    steps, updates = (246992, 3) if group in ("refit","phase1","phase2","settle1","settle2") else (170928, 2)
    rows = {}
    for job, kind in ((dr, "dr"), (nom, "nominal")):
        report = read(root/job/"checks/training.json")
        s = report["stats"]
        require(s["seed"] == seed and report["role"] == f"{kind}-{seed}"
                and s["steps"] == steps and s["updates"] == s["update_opportunities"] == updates
                and not s["teacher"] and s["randomized"] == (kind == "dr"), "changed training")
        weights = root/job/"results"/(report["role"]+f"-v{updates}.npz")
        require(fingerprint(weights) == s["actor"], "changed weights")
        for folder in GROUPS[group]:
            require(fingerprint(root/folder/"plans"/(job+".npz")) == s["actor"], "stale actor")
        rows[kind] = s
    return rows


def controls(root, group):
    for i, name in enumerate(GROUPS[group]):
        directory = root/name
        plan = read(directory/"plans"/(name+".json"))
        if i == 0:
            scores = {r["condition"]: r["sha256"] for r in read(
                directory/"checks/assessment.json")["rows"] if r["role"] == "off"}
        else:
            scores = {r["condition"]: r["scores"]["off"]["sha256"] for r in read(
                directory/"checks/domains.json")["rows"]}
        masked = [c for c in plan if c.get("ablate") == "off"]
        require(len(masked) == len(scores) == (6,7,2,5)[i], "incomplete off branch")
        for case in masked:
            trial = directory/"results"/(case["name"]+".npz")
            key = case["name"].split("-")[1] if i == 0 else case["condition"]
            require(fingerprint(trial) == scores[key], "changed control result")
            yield {k:v for k,v in case.items() if k not in ("name","robust")}, trial


def compare_control(a, b):
    for field in ("rows", "write", "stages", "landing_log", "route_log", "fault",
                  "rl_clock", "rl_sensors"):
        np.testing.assert_array_equal(a[field], b[field], err_msg=field)


def compare(root, group):
    training = {key: ledger(root, key) for key in ("aligned", group)}
    for field in ("architecture", "initialization"):
        require(len({s[field] for pair in training.values() for s in pair.values()}) == 1,
                "unmatched "+field)
    pairs = list(zip(controls(root,"aligned"), controls(root,group), strict=True))
    require(len(pairs) == 20, "missing development control")
    for (left,x), (right,y) in pairs:
        require(left == right, "different physical scenarios")
        with np.load(x, allow_pickle=False) as a, np.load(y, allow_pickle=False) as b:
            compare_control(a,b)
    result = public(root,group)
    return dict(training=training, self_check=group == "aligned", identical_controls=len(pairs), **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=tuple(TRAINING))
    args = parser.parse_args()
    result = compare(args.root, args.group)
    out = args.root/"checks"/("replication-"+args.group+".json")
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["identical_controls"], result["summary"])
