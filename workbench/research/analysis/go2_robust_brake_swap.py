"""Matched factorial test on disclosed RFixed trajectories. No sealed selection."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from ..experiments.go2_robust_straight_trials import PARENT, immutable
from .go2_robust_acceptance_registry import checked_path, require, fingerprint, read
from .go2_robust_straight_probes import check_pair
from .go2_robust_foot_roll import reconstruct
from . import go2_robust_vertical as v

# Closest alternative signatures for three FL and three RR failures, plus self-swap.
STARTS = ("111", "124", "082", "049", "092", "084", "009")
MODES = ("base", "lead", "stand", "both")


def plan(prior):
    meta = read(prior/"sealed/freeze.json")
    require(meta["id"] == PARENT, "wrong parent")
    old = {r["name"]: r for r in read(checked_path(prior, "sealed/oldR.json",
                                                 meta["files"]["sealed/oldR.json"]))}
    result = []
    for i, suffix in enumerate(STARTS):
        c = old["full-R-RFixed-W-"+suffix]
        require(c["boot"] and not c["r_research_arm"] and c["n"] == 1452 and c["phase"] == 6,
                "wrong input")
        for mode in MODES[i%4:] + MODES[:i%4]:
            result.append(dict(c, r_swap=mode, name=mode+"-"+c["name"]))
    return result


def assess(folder, prior, dry):
    roster = plan(prior)
    path = folder/"plans"/(folder.name+".json")
    require(roster == read(path), "different cases")
    hashes = {p: h for h,p in map(str.split, (prior/"logs/oldBoth.outputs").read_text().splitlines())}
    ref = v._load(folder/"src/home_gait/loaded_stand.npz")
    results = []
    for c in roster:
        mode, name = c["name"].split("-", 1)
        file = "results/"+name+".npz"
        base = checked_path(prior, file, hashes[file])
        z0 = v._load(base)
        d = z0["r_distances"].flatten()
        i = int(d.argmin())
        require((i == 113) == name.endswith("-009") and d[113]-d[i] < .008, "unexpected neighbour")
        indices = [i, 113 if mode in ("lead","both") else i, 113 if mode in ("stand","both") else i]
        trial = base if dry else folder/"results"/(c["name"]+".npz")
        z = z0 if dry else v._load(trial)
        n = c["n"]
        if not dry:
            require(json.loads(str(z["case"])) == c and str(z["plan_hash"]) == fingerprint(path),
                    "different physical trial")
            np.testing.assert_array_equal(z["r_swap_indices"], indices)
            np.testing.assert_array_equal(z["r_distances"], z0["r_distances"])
        effect = check_pair(z,z0,n,not dry and mode != "base" and i != 113)
        if effect["first_write"] is not None:
            k = effect["first_write"]
            require(20 <= k < 30 if mode == "stand" else k == 7, "unexpected change point")
        score, issues = v.home_score(trial,c,n)
        if score["completed"]:
            ready = v.measured_stop(z["rows"],ref)
            np.testing.assert_array_equal(ready,z["rows"][:,9])
            hold, extra = v.stand_window(ready[n+1:],n)
            issues.extend(extra)
            score.update(hold)
        feet = list(reconstruct(z,n,straight=True))
        results.append(dict(name=c["name"], indices=indices, score=score, violations=sorted(issues),
                            passed=bool(score["completed"] and not issues), feet=feet, effect=effect,
                            sha256=fingerprint(trial)))
    return results


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("prior",type=Path)
    cli.add_argument("--prepare",action="store_true")
    cli.add_argument("--dry",action="store_true")
    args = cli.parse_args()
    folder = args.folder
    if args.prepare:
        (folder/"plans").mkdir(parents=True,exist_ok=True)
        print(immutable(folder/"plans"/(folder.name+".json"), plan(args.prior), create=True))
    else:
        rows = assess(folder,args.prior,args.dry)
        out = folder/"checks"/("dry.json" if args.dry else "assessment.json")
        out.write_text(json.dumps(rows,indent=1,allow_nan=False,default=lambda x:x.item())+"\n")
        print(len(rows), sum(r["passed"] for r in rows))
