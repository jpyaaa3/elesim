"""Replay lateral placements from saved physics. Alternative lifts are proposals only."""
import json
from pathlib import Path
import sys
import numpy as np

from .go2_gen2_last_contact import sample
from .go2_gen2_public_record import frozen, ROLES
from .go2_gen2_screen import digest, require, STAND_FILE, STAND
from ..experiments.go2_compound_finish import LoadedFinish
from ..experiments.go2_gen2_loaded_side import LoadedSide,second
from ..experiments.go2_robust_load_order import select as load_select
from ..experiments.go2_robust_tripod_order import margins, select as tripod_select


def inspect(z,ref):
    case=json.loads(str(z["case"]))
    rows=z["rows"]
    n=case["n"]
    x,y,_=rows[n-1,56:59]
    if x!=0 or abs(y)<case["lateral_limit"]:
        return None
    require(case["path"]=="D2" and not case.get("lateral_support") and not case.get("gen2_landing")
            and not case.get("gen2_restart") and not str(z["fault"])
            and len(rows)==n+case["tail"]+1,"unsupported lateral case")
    finish=(LoadedSide if case.get("gen2_loaded_side") else LoadedFinish)(ref,z["stand"])
    tau=z["trace"][:,15:27]
    trace=z["terminal_trace"]
    phases=z["stages"]
    entry=int(z["entry"])
    require(np.array_equal(trace[:,0],np.arange(entry,len(rows)-1)),"missing position writes")
    choices=[]
    for tick in range(n+24,len(rows)-1):
        s=sample(rows[tick])
        goal=finish.command(s,tau[tick])
        if goal is None:
            require(tick<entry,"missing servo")
            continue
        require(tick>=entry and finish.phase==phases[tick] and not finish.fault,"wrong phase")
        np.testing.assert_allclose(goal,trace[tick-entry,27:],atol=1.e-9,rtol=0)
        if finish.hold:
            break
        if finish.leg is None or finish.step or len(finish.done)!=1:
            continue
        leg,first=finish.leg,finish.done[0]
        loads=s.loads[0]
        feet=s.feet[0]
        span=np.linalg.norm(finish.targets[:,:2]-feet[:,:2],axis=1)
        gaps=margins(feet,s.pos[0],s.world_velocity[0])
        height=float(s.pos[0,2]-np.median(feet[:,2]))
        choices.append(dict(proposed=int(second(first,leg,loads,span,gaps,s.rpy[0,0],s.omega[0,0])),tick=tick,first=first,leg=leg,load=int(load_select(
            first,leg,s.rpy[0,0],loads)),tripod=int(tripod_select(leg,[first],loads,gaps,height)),
            loads=loads.tolist(),span_mm=(1000*span).tolist(),roll=float(rows[tick,4]),
            margin_mm=(1000*gaps).tolist(),omega=float(s.omega[0,0])))
    require(finish.hold and len(choices)==1 and len(finish.done)==4,"missing placement")
    return dict(**choices[0],order=finish.done,release=n,peak=float(abs(rows[n:,4]).max()),
                hold=tick,peak_tick=n+int(abs(rows[n:,4]).argmax()))


def audit(root,trial):
    require(digest(STAND_FILE)==STAND,"changed Stand")
    with np.load(STAND_FILE) as z:
        ref=dict(z)
    folder=root/("jobs-"+trial)/"optimized/work/trials"
    files=json.loads((folder/"receipt.json").read_text())["files"]
    plan=root/trial/"plans/d2.json"
    cases=json.loads(plan.read_text())
    pin=digest(plan)
    require({c["name"]+".npz" for c in cases}==set(files) and len(cases)==len(files),"coverage")
    result={}
    for c in cases:
        tag=c["gen2_screen"]
        name=c["name"]
        require(name.startswith(tag+"-"),"wrong role")
        path=folder/"results"/(name+".npz")
        require(digest(path)==files[path.name],"changed trial")
        with np.load(path) as z:
            require(str(z["plan_hash"])==pin and json.loads(str(z["case"]))==dict(c,boot=True),
                    "wrong plan")
            info=inspect(z,ref)
            if info:
                result.setdefault(name[len(tag)+1:],{})[tag]=dict(info,sha256=files[path.name])
    require(all(set(roles)==ROLES for roles in result.values()),"unpaired scenes")
    return dict(trial=trial,plan=pin,scenes=result,shadow_only=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    for trial in sys.argv[2:]:
        d=audit(root,trial)
        frozen(root/(trial+"-lift.json"),d)
        print(trial,len(d["scenes"]),flush=True)
