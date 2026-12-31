"""Cross-registration, opposite-command diagnostics for public braking credits."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_brake_first import verify_order
from .go2_robust_out_of_sample import REPORTS as FIRST_SEED
from ..experiments.go2_robust_context import DECISIONS, head, load, matched

REPORTS = {**FIRST_SEED,
           "xc03": "6987ad1ebd55e1caf0a0c778e1714e707b7002c3e691be04980948ac1c14be65",
           "xc04": "cbd9dcb858a11687615065b4dcac22795be0e95aa8eb6ca31304529accdbcdf6"}
XB = {"xb01": "cd2ec38d739549119d258f715e170a52dd7ec7d02307c41f675a39c58a8b8d9b",
      "xb02": "4989ca39e5ce32d595d59c1831e3b1b6c0a778d3c59989990a85cc709880d7ff"}
CHANNELS = DECISIONS[3:7]


def samples(root, job):
    early = job in XB
    report = read(checked_path(root/job, "checks/first-update-replay.json" if early else
                               "checks/training.json", XB[job] if early else REPORTS[job]))
    files = report["files"]
    plan = f"{job}/plans/{job}.json"
    cases = read(checked_path(root, plan, files[plan]))
    if early:
        parent = "xc"+job[2:]
        old = read(checked_path(root/parent, "checks/training.json", REPORTS[parent]))
        original = f"{parent}/plans/{parent}.json"
        verify_order(read(checked_path(root, original, old["files"][original])), cases)
    block = 0 if early else 1
    role = report["role"]
    checkpoint = f"{job}/plans/initial.npz" if early else f"{job}/results/{role}-v1.npz"
    walk, critic, stage = load(root/checkpoint, files[checkpoint])
    brakes = np.isin(np.arange(len(walk)) % len(DECISIONS), (3, 4, 5, 6))
    require(stage == block and not walk[brakes].any() and not critic[brakes].any()
            and bool(walk.any()) == bool(block), "unexpected preceding policy")
    batch = []
    for c in cases:
        if c["train_block"] != block:
            continue
        path = f'{job}/results/{c["name"]}.credit.npz'
        if path not in files:
            require(c["train_reserve"], "missing primary")
            continue
        require(c["split"] == "train" and c["branch"] == role
                and c["robust"]["explore"] in range(3, 7), "not a braking intervention")
        with np.load(checked_path(root, path, files[path]), allow_pickle=False) as z:
            batch.append((c, dict(z)))
    _, reasons = matched(batch)
    valid = {}
    for (case, data), reason in zip(batch, reasons, strict=True):
        if reason:
            continue
        i, = data["experiment"]
        opt = data["options"][i]
        actor_row = head(int(opt[1]), opt[7:])
        require(brakes[actor_row] and opt[0] >= case["n"], "wrong decision")
        noise = case["robust"]["noise"]
        pair = valid.setdefault(noise, {})
        pair[int(opt[2])] = (float(data["returns"][i]), tuple(opt[7:]), actor_row, case["key"])
    rows = []
    for noise, pair in valid.items():
        off, on = pair[0], pair[1]
        require(off[1:] == on[1:] and np.isfinite([off[0], on[0]]).all(), "unmatched returns")
        rows.append(dict(noise=noise, cmd=on[3], head=on[2], x=on[1], gain=on[0]-off[0]))
    require(len(rows) == (report["pairs"] if early else sum(t["used"] for t in report["trials"]
                                               if "-b1-" in t["case"])//2), "different sample count")
    if early:
        require(len(batch) == report["episodes"] and Counter(reasons) == report["reasons"],
                "changed first update exclusions")
    return rows, dict(seed=int(role.split("-")[1]), role=role, walk_sha=files[checkpoint],
                      pairs=len(rows), discarded=dict(Counter(r for r in reasons if r)))


def cross(groups, training, test):
    """Purge the entire test registration's observations and each test command."""
    require(training and len(training) == len(set(training)) and test not in training, "fold leak")
    held = groups[test]
    seen = {r["x"] for r in held}
    train = [r for j in training for r in groups[j]]
    require(held and train, "empty fold")
    predictions = []
    for row in held:
        same = [r for r in train if r["head"] == row["head"]]
        opposite = [r for r in same if r["cmd"] != row["cmd"]]
        fit = [r for r in opposite if r["x"] not in seen]
        score = 0.
        if fit:
            x = np.asarray([r["x"] for r in fit])
            y = np.asarray([r["gain"] for r in fit])
            score = row["x"] @ np.linalg.solve(x.T @ x+.5*np.eye(x.shape[1]), x.T @ y)
        predictions.append(dict(channel=DECISIONS[row["head"] % len(DECISIONS)], gain=row["gain"],
                                on=bool(score > 0), support=len(fit),
                                same_command=len(same)-len(opposite), shared=len(opposite)-len(fit)))
    return predictions


def summary(rows):
    results = {}
    for channel in CHANNELS:
        subset = [r for r in rows if r["channel"] == channel]
        gains = [r["gain"] for r in subset if r["on"]]
        results[channel] = dict(n=len(subset), unsupported=sum(not r["support"] for r in subset),
                                purged_command_edges=sum(r["same_command"] for r in subset),
                                purged_observation_edges=sum(r["shared"] for r in subset),
                                positive=sum(r["gain"] > 0 for r in subset),
                                correct=sum((r["gain"] > 0) == r["on"] for r in subset if r["support"]),
                                enabled=len(gains), losses=sum(g < 0 for g in gains),
                                selected=sum(gains), always_on=sum(r["gain"] for r in subset),
                                worst=min([0., *gains]))
    return results


def paired_walk_change(a, b):
    paired = []
    old = {r["noise"]: r for r in a}
    for row in b:
        if row["noise"] not in old:
            continue
        base = old[row["noise"]]
        require((base["cmd"], base["head"]) == (row["cmd"], row["head"]), "different intervention")
        paired.append((base, row))
    result = {}
    for channel in CHANNELS:
        group = [(u, v) for u, v in paired if DECISIONS[u["head"] % len(DECISIONS)] == channel]
        result[channel] = dict(pairs=len(group), same_input=sum(u["x"] == v["x"] for u, v in group),
                               sign_flips=sum(u["gain"]*v["gain"] < 0 for u, v in group))
    return result


def evaluate(root):
    jobs = (*FIRST_SEED, "xb01")
    rows, info = {}, {}
    for job in jobs:
        rows[job], info[job] = samples(root, job)
    folds, independent = {}, {}
    for branch in (("ct01", "xc01", "xb01", "ct03"), ("ct02", "xc02", "ct04")):
        pooled = []
        for test in branch:
            others = [j for j in branch if j != test]
            for train in [[j] for j in others]+[others]:
                label = "+".join(train)+"->"+test
                folds[label] = dict(independent_seed=all(info[j]["seed"] != info[test]["seed"]
                                                         for j in train),
                                    channels=summary(cross(rows, train, test)))
            # One evaluation per pair. Hold out both same-seed XC and XB
            # whenever the target belongs to their shared training seed.
            train = [j for j in others if info[j]["seed"] != info[test]["seed"]]
            pooled.extend(cross(rows, train, test))
        independent[info[branch[0]]["role"].split("-")[0]] = summary(pooled)
    paired = paired_walk_change(rows["xc01"], rows["xb01"])
    require(sum(v["pairs"] for v in paired.values()) == 63, "missing common decisions")
    return dict(independent=independent, xc_vs_xb=paired, registrations=info, folds=folds)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root), indent=2, allow_nan=False))
