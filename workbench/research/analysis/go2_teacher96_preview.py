"""Validate the live support forecast against measured contacts on its own branch.

Only offline scoring may look ahead. A frozen-mask counterfactual at the same
tick is a contact prediction baseline, not a second physical intervention.
Run after go2_teacher96_collection --out DIRECTORY, using --root DIRECTORY.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np

from .go2_teacher96_compare import _data, contents, require
from ..experiments.go2_teacher96_action import confirmed_support


def history(feedback, phases):
    support = np.array([confirmed_support(obs, feedback[k-1] if k else None, str(phases[k]))
                        for k, obs in enumerate(feedback)])
    ages = np.arange(len(support))[:, None]
    ages = ages - np.maximum.accumulate(np.where(support, -1, ages), axis=0)
    return support, np.minimum(1., ages / 6.)


def check(packet, mask, gate):
    k = packet["k"]
    forecast = packet["preview"]
    contacts = np.array(forecast["contacts"])
    feet = np.array(forecast["footholds"])
    require(contacts.shape == (12, 4) and np.isin(contacts, (0, 1)).all()
            and np.array_equal(contacts[0], mask[k]) and mask[k].sum() >= 2
            and (contacts.sum(1) >= 2).all()
            and feet.shape == (4, 3) and np.isfinite(feet).all(), "bad forecast")
    slot = np.arange(12)[:, None]
    touch, release = (np.asarray(forecast[key]) for key in ("touchdown", "release"))
    require(touch.shape == release.shape == (4,)
            and np.array_equal((slot >= touch) & (slot < release), contacts),
            "inconsistent support schedule")
    if packet["status"] == "finite":
        load = np.asarray(packet["loads"])
        expected = np.zeros_like(load, dtype=float)
        expected[0] = gate[k]
        for stage in range(1, 12):
            expected[stage] = contacts[stage] * np.minimum(1., expected[stage-1] + 1./3.)
        require(np.allclose(load, expected, rtol=0, atol=1.e-12)
                and np.max(np.abs(np.array(packet["forces"])[contacts == 0]), initial=0.) <= 1.1e-4,
                "wrong load ramp or force on predicted swing")
    return contacts.astype(bool)


def score(z, packets, *, loaded_restart=False, one_cycle=False):
    obs, phase = z["robust_feedback"], z["robust_phase"]
    mask, gate = history(obs, phase)
    require(np.array_equal(mask, z["teacher_support"]), "unknown support history")
    action = z["teacher_action"].any(axis=1)
    require(not action[(phase != "walk") | (z["robust_targets"][:, 1] != 0)
                       | ~obs[:, :3].any(axis=1)].any(), "new request under stop authority")
    if loaded_restart:
        from ..experiments.go2_teacher96_handoff import RestartTransfer
        observer = RestartTransfer(one_cycle=one_cycle)
        allowed = [observer.update(f, p, m) for f, p, m in zip(obs, phase, mask, strict=True)]
        require(not action[~np.asarray(allowed)].any(), "new request outside restart transfer")
    counts = dict(queries=len(packets), changed=0, landing=0, release=0, stale=0,
                  written=int(z["teacher_active"].sum()))
    errors = []
    authorized = np.zeros(len(action), dtype=bool)
    for index, packet in enumerate(packets):
        k = packet["k"]
        contacts = check(packet, mask, gate)
        counts["changed"] += int(np.any(contacts != mask[k]))
        counts["landing"] += int((contacts & ~mask[k]).any())
        counts["release"] += int((~contacts & mask[k]).any())
        end = min(k+8, len(action), packets[index+1]["k"] if index+1 < len(packets) else len(action))
        if packet["status"] == "finite":
            for u in range(k, end, 2):
                if not np.array_equal(contacts[(u-k)//2], mask[u]):
                    counts["stale"] += 1
                    break
                authorized[u] = True
        load = gate[k]
        for stage, predicted in enumerate(contacts[1:], 1):
            t = k+2*stage
            if t >= len(mask):
                break
            # Compare permission fractions against *confirmed* load ages on
            # this branch. They are dimensionless, not vertical forces in N.
            held_load = mask[k] * np.minimum(1., gate[k]+stage/3.)
            load = predicted * np.minimum(1., load+1./3.)
            errors.append(dict(tick=k, stage_ms=20*stage, phase=str(phase[k]),
                               held=int(np.count_nonzero(mask[k] != mask[t])),
                               preview=int(np.count_nonzero(predicted != mask[t])),
                               held_load_mae=float(np.mean(abs(held_load-gate[t]))),
                               preview_load_mae=float(np.mean(abs(load-gate[t])))))
    require(not action[~authorized].any(), "execution after forecast expiry")
    return counts, errors


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    version = json.loads(contents(args.root/"report.json"))["handoff"]
    require(version is not None, "not a handoff study")
    counts, errors = [], []
    for study, folder in (("live", "combined"), ("transition", "transition-raw")):
        src = args.root/study/"report.json"
        if not src.exists():
            continue
        for record in json.loads(contents(src))["records"]:
            if record["status"] == "missing":
                continue
            require(record["status"] == "compared", "unaudited pair")
            path = args.root/folder/f"{record['rank']:03d}"
            for mode in ("high", "low"):
                branch = record[mode]
                require(branch["status"] == "compared" and branch["replay_equal"]
                        and branch["prefix_equal"], "unmatched branch")
                z, _ = _data(path/(mode+".npz"), branch["sha256"])
                packets = json.loads(contents(path/(mode+".json"), branch["solver"]["sha256"]))
                tag = dict(study=study, rank=record["rank"], mode=mode)
                totals, rows = score(z, packets, loaded_restart=version["loaded_restart"],
                                     one_cycle=version.get("one_cycle", False))
                counts.append(dict(tag, **totals))
                errors.extend(dict(tag, **row) for row in rows)
    require(counts and errors, "no evaluated forecast")
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("activity", counts), ("errors", errors)):
        with (args.out/(name+".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
