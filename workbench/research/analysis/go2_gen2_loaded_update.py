"""Verify two equal-cost updates, then bind the next one to both actual outputs."""
import json
from pathlib import Path
import sys

from .go2_gen2_training_motion import audit as replay
from .go2_gen2_block import check_clocks
from .go2_gen2_public_record import frozen
from .go2_gen2_screen import require,verify,digest
from ..support.go2_gen2_loaded_schedule import task,schedule,panel,successor,labels,allocation
from ..support.go2_gen2_loaded_pair import paired_update


def audit(root,key,seed):
    count,budget=allocation(key)
    parents,plans=schedule(root,key,seed)
    tags=labels(seed)
    expected=paired_update(panel(root,key,seed),seed,parents[tags[1]] if key=="tip" else parents)
    require(expected==plans,"different load schedule")
    outputs={}
    measured=[]
    shared=None
    for tag in tags:
        name=task(key,tag)
        job=root/("jobs-"+name)
        plan=plans[tag]
        dest=successor(root,key,tag,plan,parents[tag])
        meta=verify(job/"optimized")
        fixed={k:v for k,v in meta["inputs"].items() if k not in ("cases","parent")}
        if shared is None:
            shared=fixed
        require(shared==fixed,"changed plant implementation")
        summary=replay(job/"optimized",root/name/"plans/d2.json")
        grad,=summary["gradient"]
        require(grad["sha256"]==digest(dest) and summary["replayed"]==count and
                grad["steps"]==budget and grad["effective"]>0,"missing motor effect")
        outputs[tag]=digest(dest)
        scores=json.loads((job/"training-motion.json").read_text())
        measured.append([scores[c["name"]] for c in plan[:count]])
    left,right=(plans[t][:count] for t in tags)
    for a,b,s,t in zip(left,right,*measured,strict=True):
        require(all(a.get(k)==b.get(k) for k in ("key","cmd","switch","robust","n","tail","train_budget")),
                "unpaired trajectory")
        check_clocks(a,b,s,t)
        if key in ("edge","retain"):
            continue
        if key=="switch":
            require(t["reached"] and t["arm_track"] and t["axis"]==b["gen2_probe"]["axis"],
                    "arm switch not delivered")
            continue
        require(t["transport"]["bounded"] and t["transport"]["plant_sha256"]==
                b["gen2_carry"]["expected"]["model_sha256"],"changed payload")
    out=dict(training_only=True,seed=seed,group=key,paired_ticks=budget,outputs=outputs,
             inputs={k:digest(p) for k,p in parents.items()})
    frozen(root/f"block34-{key}-{seed}-paired.json",out)
    return out


if __name__=="__main__":
    print(audit(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])))
