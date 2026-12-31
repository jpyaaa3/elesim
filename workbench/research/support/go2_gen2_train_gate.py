"""Admission to one exploratory stage-two block, never an acceptance decision."""
import json
from pathlib import Path
import sys

from .go2_gen2_loaded_schedule import schedule,labels,task,allocation,ORDER
from ..analysis.go2_gen2_public_record import frozen,ROLES
from ..analysis.go2_gen2_screen import require,digest
from ..experiments.go2_robust_factor_design import COMMANDS

SEEDS=(226101,226102)


def validate(stage,transport,restart):
    require(stage["registration"]["overlap"]==0 and stage["registration"]["reserved"]==128,
            "unverified stage one")
    for split in "AB":
        for seed in SEEDS:
            data=stage["splits"][split][str(seed)]
            require(data["total"]==64 and data["passed"]>=62 and data["responded"]>0
                    and not data["off"]["lost"] and not data["base"]["lost"],"stage one incomplete")
    require(set(transport)=={"transfer20tip","transfer20hug"},"missing comparison")
    for name,report in transport.items():
        require(report["trial"]==name and report["public_only"] is True,"wrong transport run")
        seen=set()
        for group in report["records"].values():
            require(set(group)==ROLES and all(set(group[k])==set(group["base"]) for k in ROLES),
                    "missing role")
            for key in group["base"]:
                require(key not in seen,"duplicate transport")
                seen.add(key)
                for tag in ROLES:
                    x=group[tag][key]
                    require(x["execution"]=="finished" and x["transport"]["bounded"]
                            and x["reached"] and x["solver_free"] and x["independent"],
                            "transport measurement or protection failure")
                    if tag=="base" or tag.startswith(("off","dr")):
                        require(x["passed"],"transport regression needs review")
        expected={("tip-d2-"+k+"-385" if name=="transfer20tip" else "rail65-cylinder-"+k) for k in COMMANDS}
        require(seen==expected,"missing loaded directions")
    rows=restart["results"]
    require(set(rows)==set(COMMANDS) and all(x["passed"] and x["restarted_on_time"] for x in rows.values()),
            "inspect stand and restart before training")


def admission(root):
    files={"stage":root/"stage-one-paired-v2.json","restart":root/"jobs-full22/restart-v2.json"}
    files.update({n:root/("jobs-"+n)/"transport.json" for n in ("transfer20tip","transfer20hug")})
    data={k:json.loads(p.read_text()) for k,p in files.items()}
    validate(data["stage"], {k:data[k] for k in ("transfer20tip","transfer20hug")},data["restart"])
    frozen(root/"block34-admission.json",dict(training_only=True,promote=False,
           per_branch=sum(allocation(k)[1] for k in ORDER),inputs={k:digest(p) for k,p in files.items()}))


def prepare(root,key):
    for seed in SEEDS:
        parents,plans=schedule(root,key,seed)
        for tag in labels(seed):
            plan=plans[tag]
            path=root/task(key,tag)/"plans/d2.json"
            path.parent.mkdir(parents=True,exist_ok=True)
            frozen(path,plan)
            require(plan[0]["train_parent"]["sha256"]==digest(parents[tag]),"stale parent")
            print(tag,key,allocation(key),digest(path),flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    if sys.argv[2]=="admit":
        admission(root)
    else:
        prepare(root,sys.argv[2])
