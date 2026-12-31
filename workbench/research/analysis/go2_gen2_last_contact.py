"""Audit lateral D2 landing on recorded samples. No counterfactual dynamics."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from .go2_gen2_dynamics import STAND_FILE
from .go2_gen2_pair import STAND,digest,require,write_json
from .go2_compound_audit import measured_stop
from ..experiments.go2_compound_finish import LoadedFinish


def sample(r):
    angles=np.deg2rad(r[4:7])[None]
    return SimpleNamespace(pos=r[None,1:4].astype(np.float32),rot=Rotation.from_euler('xyz',angles).inv(),
        rpy=angles,loads=r[None,10:14].astype(np.float32),world_velocity=r[None,14:17].astype(np.float32),omega=r[None,17:20],
        q=r[None,20:32].astype(np.float32),dq=r[None,32:44].astype(np.float32),feet=r[44:56].reshape(1,4,3))


def inspect(z,ref):
    c=json.loads(str(z["case"]))
    r,w,ph,tau=z["rows"],z["write"],z["stages"],z["trace"][:,15:27]
    n=c["n"]
    x,y,yaw=r[n-1,56:59]
    require(x==0 and abs(y)>=c["lateral_limit"] and not c.get("lateral_support") and c["path"]=="D2"
            and not c.get("gen2_terminal") and len(r)==len(w)+1==n+221,"wrong branch")
    ready=measured_stop(r,ref)
    require(np.array_equal(ready,r[:,9]),"stand disagreement")
    finish=LoadedFinish(ref,z["stand"])
    base=z["robust_targets"][:,26:38] if "robust_targets" in z else w[:,7:]
    stand=z["stand"]
    floor={}
    history=[]
    maximum=0.
    for k in range(n+24,len(w)):
        s=sample(r[k])
        goal=finish.command(s,tau[k])
        if goal is None:
            require(w[k,1]==0,"missing position command")
            continue
        require(w[k,1]==1 and ph[k]==finish.phase and not finish.fault,"phase mismatch")
        error=float(abs(goal-base[k]).max())
        maximum=max(maximum,error)
        require(error<1.e-9,f"target mismatch {k} {error}")
        floor[k]=finish.floor_weight.copy()
        if not history or history[-1][1]!=finish.phase:
            history.append((k,finish.phase))
        if finish.hold:
            require(np.all(base[k:]==stand) and np.all(ph[k:-1]=="hold"),"changed hold")
            break
    require(finish.hold and len(finish.done)==4,"no hold")
    hold=history[-1][0]
    last=finish.done[-1]
    place=next(k for k,name in reversed(history) if name.startswith("place_"))
    air=np.flatnonzero(r[place:hold,10+last]<=5.)
    require(air.size>0,"no measured liftoff")
    touch=int(place+air[-1]+1)
    first=int(n+1+np.flatnonzero(ready[n+1:])[0])
    losses=np.flatnonzero(~ready[first:])
    loss=int(first+losses[0]) if losses.size else None
    settle=next((k for k,name in history if name=="settle"),hold)
    end=min(len(w),hold+16)
    gyro=np.linalg.norm(r[:,17:20],axis=1)
    peak=int(first+np.argmax(gyro[first:end])) if first<end else None
    timeline=[]
    for k in range(touch-1,end):
        timeline.append(dict(tick=k,phase=str(ph[k]),stand=bool(ready[k]),loads=r[k,10:14].tolist(),
                             omega=r[k,17:20].tolist(),angular=float(gyro[k]),
                             speed=float(np.linalg.norm(r[k,14:17])),floor_weight=float(floor[k][last]) if k in floor else None,
                             stand_offset=np.max(abs(base[k]-stand).reshape(4,3),axis=1).tolist(),
                             actor_peak=float(abs(w[k,7:]-base[k]).max())))
    return dict(name=c["name"],key=c["key"],release=n,final_request=[x,y,yaw],phase_edges=history,
                last_leg=("FL","FR","RL","RR")[last],touch=touch,settle=settle,first=first,hold=hold,
                loss=loss,peak=peak,peak_angular=float(gyro[peak]) if peak is not None else None,
                max_replay_error=maximum,timeline=timeline)


def audit(job):
    require(digest(STAND_FILE)==STAND,"changed stand")
    with np.load(STAND_FILE) as source:
        ref=dict(source)
    data=job/"optimized/work/trials"
    results={}
    for name,expected in json.loads((data/"receipt.json").read_text())["files"].items():
        if not name.endswith(".npz") or name.endswith(".credit.npz") or "-v" in name:
            continue
        p=data/"results"/name
        require(digest(p)==expected,"changed trial")
        with np.load(p) as z:
            c=json.loads(str(z["case"]))
            if c["key"]!="AQ" or not c.get("switch") or c.get("dynamic"):
                continue
            if z["rows"][c["n"]-1,57]!=.35:
                continue
            results[name]=inspect(z,ref)
    require(results,"no lateral data")
    write_json(job/"last-contact.json",results)
    print(job.name,len(results),sum(r["loss"] is not None for r in results.values()),
          max(r["max_replay_error"] for r in results.values()))


if __name__=="__main__":
    for job in map(Path,sys.argv[1:]):
        audit(job)
