"""Distinguish a later first Stand from earlier stable Stand across changed plants."""
import json
from pathlib import Path
import sys

import numpy as np
from .go2_gen2_pair import require, verify
from .go2_gen2_public_record import frozen


def timeline(rows, release):
    after = rows[release+1:,9].astype(bool)
    require(len(after)==220 and np.isin(rows[:,9],[0,1]).all(),"incomplete Stand signal")
    entry = np.flatnonzero(after)
    drop = np.flatnonzero(after[:-1] & ~after[1:])+2
    count = int(np.cumprod(after[::-1]).sum())
    return dict(first=int(entry[0]+1) if entry.size else None,
                stable=221-count if count else None, continuous=count, revoked=drop.tolist())


def compare(root, tag):
    jobs = [root/("jobs-"+p+tag) for p in ("","aligned16-")]
    for job in jobs:
        require(verify(job/"optimized")["accepted"],"unverified training set")
    a,b = [json.loads((job/"training-motion.json").read_text()) for job in jobs]
    require(set(a)==set(b) and len(a)==120,"training scenes")
    changed = {}
    for name,x in a.items():
        y = b[name]
        if x["status"] == y["status"]:
            continue
        old,new = [job/"optimized/work/trials/results"/(name+".npz") for job in jobs]
        with np.load(old) as l, np.load(new) as r:
            c,d = [json.loads(str(z["case"])) for z in (l,r)]
            for k in ("cmd","n","tail","switch","key","stratum","train_block","gen2_probe"):
                require(c.get(k)==d.get(k),"changed "+k)
            for k in ("sigma","noise","sign"):
                require(c["robust"][k]==d["robust"][k],"exploration")
            left,right = l["rows"],r["rows"]
            np.testing.assert_array_equal(left[:,56:59],right[:,56:59])
            before,after = [timeline(rows,c["n"]) for rows in (left,right)]
            for t,s in [(before,x),(after,y)]:
                require((t["first"],t["stable"],t["continuous"]) ==
                        (s["first_stand"],s["stable_tick"],s["final_hold"]),"different stand timer")
            changed[name]=dict(before=before,after=after,status=[x["status"],y["status"]],
                updates=int(l["rl_updates"]),same_weights=str(l["rl_checkpoint"])==str(r["rl_checkpoint"]),
                initial_load_delta_n=(right[0,10:14]-left[0,10:14]).tolist(),
                same_start=np.array_equal(left[0],right[0]),damping_ticks=y["damping"]["ticks"],
                braking_delta_mm=y["brake_peak_mm"]-x["brake_peak_mm"])
    return dict(scope="exploration across changed arm support",policy_credit=False,changes=changed)


if __name__=="__main__":
    root=Path(sys.argv[1])
    report=compare(root,sys.argv[2])
    frozen(root/("jobs-aligned16-"+sys.argv[2])/"exploration-delta.json",report)
    for name,c in report["changes"].items():
        print(name,c["before"]["stable"],c["after"]["stable"],c["same_start"],c["same_weights"])
