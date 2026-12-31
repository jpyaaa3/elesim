"""Paired exploration accounting, not the held-out evaluation of the trained actors."""
import json
from pathlib import Path
import sys

import numpy as np
from .go2_gen2_pair import require, write_json, verify


def check_clocks(c,d,s,t):
    from ..experiments.go2_gen2_credit_clock import contract
    if any(x.get("train_budget")==15360 or x.get("stratum") in ("load_arm","arm_switch","load") for x in (c,d)):
        a,b=c["train_parent"],d["train_parent"]
        require(c["stratum"]==d["stratum"] in ("load_arm","arm_switch","load","retain","edge") and a["updates"]==b["updates"]
                and (a["updates"]!=3 or a["sha256"]==b["sha256"]),
                "unpaired loaded parents")
        nominal_source=c["branch"] if a["updates"]>3 else d["branch"]
    else:
        nominal_source=d["branch"]
    require(c["branch"].startswith("nom") and d["branch"].startswith("dr")
            and c["branch"][-6:]==d["branch"][-6:]
            and c["parent_source"]==nominal_source and d["parent_source"]==d["branch"],
            "wrong training roles")
    for case,score in ((c,s),(d,t)):
        rules = contract(case)
        require(score.get("training_only") is True and score["criteria_version"]==2
                and score["scored_tail"]==rules.tail and score["profile"]==rules.name
                and score["guard_ticks"]==case["tail"]-rules.tail
                and score["ticks"]==case["n"]+case["tail"] and score["release"]==case["n"]
                and not score["fault"],"incomplete paired clocks")
        if case.get("dynamic"):
            require(score["arm_track"] and score["reached"],"arm exposure missing")


def compare(root,seed,*,aligned=False,continuation=False):
    require(not (continuation and aligned),"ambiguous training generation")
    prefix = "jobs-continue21-" if continuation else "jobs-aligned16-" if aligned else "jobs-"
    labels=[prefix+str(seed) for prefix in ("nom","dr")]
    def load(label):
        job=root/(prefix+label)
        m=verify(job/"optimized")
        require(m["accepted"],"incomplete job")
        results=job/"optimized/work/trials/results"
        log=json.loads((results/(label+".json")).read_text())
        audited=json.loads((job/"training-audit.json").read_text())
        require(len(log)==3 and sum(row["steps"] for row in log)==76800
                and [e["to_sha256"] for e in log]==[e["sha256"] for e in audited["gradient"]],
                "missing credited updates")
        scores=json.loads((job/"training-motion.json").read_text())
        rows=[(results/(t["name"]+".npz"),scores[t["name"]]) for b in log for t in b["trajectories"]]
        return log,rows,m
    (left,a,ma),(right,b,mb)=map(load,labels)
    require(left[0]["from_sha256"]==right[0]["from_sha256"],"different initialization")
    if continuation:
        from ..support.go2_gen2_continue import pair,digest
        parent,_ = pair(root,seed)
        require(left[0]["from_sha256"]==digest(parent) and all(
            m["inputs"]["parent"]["."]["sha256"]==digest(parent) for m in (ma,mb)),
            "different registered common parent")
    for key in ("sim_source","model","engine","research","sim_yaml","protocol_source"):
        require(ma["inputs"][key]==mb["inputs"][key],"different source "+key)
    require(len(a)==len(b)==120,"budget cut, pair each exogenous schedule separately")
    report=[]
    for (x,s),(y,t) in zip(a,b,strict=True):
        with np.load(x) as p,np.load(y) as q:
            c,d=[json.loads(str(z["case"])) for z in (p,q)]
            for key in ("key","cmd","switch","n","tail","train_block","train_budget","training_limit","stratum"):
                require(c.get(key)==d.get(key),"different "+key)
            for key in ("sigma","noise","sign","mode"):
                require(c["robust"][key]==d["robust"][key],"different exploration law")
            require(not c.get("dynamic") and bool(d.get("dynamic"))==(d["stratum"]=="arm"),"wrong factor")
            if continuation:
                check_clocks(c,d,s,t)
            else:
                require(s["ticks"]==t["ticks"]==c["n"]+220,"not a full paired horizon")
            np.testing.assert_array_equal(p["rows"][:,56:59],q["rows"][:,56:59])
            initial=np.array_equal(p["rows"][0],q["rows"][0])
            same_writes=np.array_equal(p["write"],q["write"])
            same_motion=np.array_equal(p["rows"],q["rows"])
            if d["train_block"]==0 and d["stratum"]!="arm":
                require(initial and same_writes and same_motion,"pre-update control drift")
            report.append(dict(nom=c["name"],dr=d["name"],block=d["train_block"],
                               stratum=d["stratum"],same_initial=initial,same_writes=same_writes,
                               same_motion=same_motion,nominal=s["status"],random=t["status"],
                               nominal_error=s["tracking_error"],random_error=t["tracking_error"]))
    summary={}
    for key in ("arm","switch","retain","failure"):
        rows=[r for r in report if r["stratum"]==key]
        summary[key]=dict(total=len(rows),nominal_pass=sum(r["nominal"]=="PASS" for r in rows),
                          random_pass=sum(r["random"]=="PASS" for r in rows),
                          same_start=sum(r["same_initial"] for r in rows),
                          same_motion=sum(r["same_motion"] for r in rows))
    return dict(scope="exploration only",seed=seed,summary=summary,rows=report)


if __name__=="__main__":
    root,seed=Path(sys.argv[1]),int(sys.argv[2])
    result=compare(root,seed)
    write_json(root/f"paired-{seed}.json",result)
    print(result["summary"])
