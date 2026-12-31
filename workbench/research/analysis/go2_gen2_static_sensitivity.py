"""Re-audit completed payload groups without imputing unexecuted trials."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_gen2_public_record import frozen
from .go2_gen2_screen import STAND, STAND_FILE, digest, require, rescore
from .go2_gen2_static_review import COMMANDS, GROUPS, VARIANTS, panel
from .go2_gen2_threshold_review import review, summarize
from .go2_robust_acceptance_independent import _motion


def assess(root, registry, variant, groups):
    require(variant in VARIANTS and groups and len(set(groups))==len(groups)
            and set(groups)<=set(GROUPS), "unknown or duplicate static panel")
    require(digest(STAND_FILE)==STAND,"changed Stand")
    with np.load(STAND_FILE) as z:
        ref=dict(z)
    details={}
    pins={}
    for group in groups:
        folder=root/("jobs-"+variant+group)
        plan=registry/("carry17"+group)/"plans/d2.json"
        records=panel(root,variant,group,float(np.degrees(ref["rpy"][1])))
        cases=json.loads(plan.read_text())
        pin=digest(plan)
        require(len(cases)==8 and {c["key"] for c in cases}==COMMANDS
                and all(x["plan"]==pin for x in records.values()), "incomplete plan")
        pins[group]=dict(plan=pin,report=digest(folder/"carry.json"))
        evidence=json.loads((folder/"carry.json").read_text())["results"]
        for c in cases:
            name=c["name"]
            require(name not in details,"repeated scene")
            path=folder/"optimized/work/trials/results"/(name+".npz")
            score=rescore(path,c,ref,"D2",v2=True)
            with np.load(path) as z:
                require(json.loads(str(z["case"]))==dict(c,boot=True),"changed controller")
                _motion(z,c,score,ref)
            result=records[c["key"]]
            require([list(t) for t in score["violations"]]==result["violations"]
                    and np.isclose(score["roll"],result["roll"])
                    and np.isclose(score["pitch"],result["pitch"]), "mismatched audit")
            score.update(reached=evidence[c["key"]]["evidence"]["bounded"],passed=result["passed"])
            details[name]=dict(review(score),sha256=result["sha256"])
    return dict(diagnostic_only=True,promotion=False,variant=variant,inputs=pins,
                missing_groups=[g for g in GROUPS if g not in groups],
                summary=summarize(list(details.values())),details=details)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("registry",type=Path)
    parser.add_argument("variant",choices=VARIANTS)
    parser.add_argument("groups",nargs="+",choices=GROUPS)
    args=parser.parse_args()
    result=assess(args.root,args.registry,args.variant,args.groups)
    frozen(args.root/(args.variant+"-"+"-".join(args.groups)+"-review.json"),result)
    print(result["summary"],"missing",result["missing_groups"])
