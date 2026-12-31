"""Reject a failed 16-scene exploratory screen without consuming the next batch."""
from collections import Counter
import json
from pathlib import Path
import sys

from .go2_gen2_public_record import ROLES, frozen
from .go2_gen2_screen import digest, require
from ..experiments.go2_robust_factor_design import COMMANDS
from ..support.go2_gen2_stage_two import PANELS, SEEDS


def inspect(groups):
    roles = ROLES | {"prev"+str(seed) for seed in SEEDS}
    require(0<len(groups)<=16,"screen size")
    counts=Counter()
    for name,(key,group) in groups.items():
        require(key in COMMANDS and set(group)==roles,"unpaired screen")
        counts[key]+=1
        for field in ("initial_hash","command_hash","environment_hash"):
            pins={x[field] for x in group.values()}
            require(len(pins)==1 and all(pins),"unpaired "+field)
        for x in group.values():
            require(x["criteria_version"]==2 and x["profile"]=="random"
                    and x["independent"] and x["solver_free"],"wrong evaluation path")
            require(x["passed"]==(x["execution"]=="finished" and not x["fault"]
                    and not x["violations"] and x["reached"] and x.get("final_hold",0)>=100),
                    "unexplained screen verdict")
    require(max(counts.values())<=2,"overrepresented direction")
    decisions={}
    for seed in map(str,SEEDS):
        failed,lost,unsafe=[],[],[]
        for name,(_,group) in groups.items():
            x=group["dr"+seed]
            if not x["passed"]:
                failed.append(name)
                if any(group[tag]["passed"] for tag in ("base","off"+seed,"prev"+seed)):
                    lost.append(name)
                if (x["fault"] or not x["reached"] or x["execution"]!="finished"
                        or (x.get("final_hold") or 0)<100
                        or any(r!="tracking" for _,r in x["violations"])):
                    unsafe.append(name)
        reject=bool(lost or unsafe or len(failed)>1)
        decisions[seed]=dict(passed=len(groups)-len(failed),lost=lost,unsafe=unsafe,
                             failed=failed,reject=reject)
    stop=any(v["reject"] for v in decisions.values())
    return dict(promote=False,executed=len(groups),missing=16-len(groups),seeds=decisions,
                stop=stop,eligible_for_A=not stop and len(groups)==16)


def collect(root,names):
    groups={}
    weights=None
    pins={}
    for trial in names:
        path=root/trial/"plans/public.json"
        source=root/("jobs-"+trial)/"transport.json"
        d=json.loads(source.read_text())
        require(digest(path)==PANELS[trial] and d["trial"]==trial and d["public_only"]
                and not d["promote"] and d["plan"]==digest(path.with_name("d2.json")),
                "unbound screen")
        pins[trial]=digest(source)
        if weights is None:
            weights=d["weights"]
        require(weights==d["weights"],"changed actors")
        for c in json.loads(path.read_text()):
            key=c["name"]
            require(key not in groups,"duplicate screen")
            group=d["records"][c["stratum"]]
            groups[key]=(c["key"],{tag:rows[key] for tag,rows in group.items()})
    return dict(inspect(groups),inputs=pins,weights=weights)


if __name__=="__main__":
    root=Path(sys.argv[1])
    summary=collect(root,sys.argv[2:])
    frozen(root/(sys.argv[-1]+"-decision.json"),summary)
    print(summary)
    if summary["stop"]:
        sys.exit(3)
