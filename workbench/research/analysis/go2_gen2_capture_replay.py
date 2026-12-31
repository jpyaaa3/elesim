"""Replay decisions only up to the first changed lift. No counterfactual dynamics."""
from types import SimpleNamespace
import json
from pathlib import Path
import sys

import numpy as np
from .go2_gen2_capture_review import read
from .go2_gen2_screen import STAND_FILE, STAND, digest, require
from ..experiments.go2_repair_finish import RepairFinish


def decision(z,ref,*,front,retry):
    case=json.loads(str(z["case"]))
    require(case["key"] in ("WQ","WE") and case["path"]=="D2","forward brake only")
    policy=RepairFinish(ref,np.zeros(12),case["event_stop"])
    policy.swing_speed=case["turn_swing_speed"]
    policy.front_capture=front
    policy.retry_front=retry
    start=int(np.flatnonzero(z["write"][:,1])[0])
    for t in range(start,len(z["write"])):
        r=z["rows"][t]
        s=SimpleNamespace(pos=r[None,1:4],rpy=np.deg2rad(r[None,4:7]),loads=r[None,10:14],
                          world_velocity=r[None,14:17],omega=r[None,17:20],q=r[None,20:32],
                          dq=r[None,32:44],feet=r[44:56].reshape(1,4,3))
        if t==start:
            policy._begin(s,np.zeros(12))
        policy.age+=1
        policy._advance(s)
        original=str(z["stages"][t])
        if policy.phase!=original:
            margins=[policy._support(s,j) for j in range(4)]
            return dict(tick=t,original=original,proposal=policy.phase,
                        loads_N=s.loads[0].tolist(),support_mm=[1000*x if np.isfinite(x) else None for x in margins])
        if policy.phase=="settle":
            break
    return None


def review(root):
    require(digest(STAND_FILE)==STAND,"changed Stand")
    with np.load(STAND_FILE) as f:
        ref=dict(f)
    report={}
    for folder in sorted(root.glob("jobs-carry17*")):
        records=read(folder,folder.name)
        for path in sorted(folder.glob("optimized/work/trials/results/*-W*.npz")):
            with np.load(path) as z:
                name=path.stem
                key=json.loads(str(z["case"]))["key"]
                require(decision(z,ref,front=False,retry=False) is None,"baseline mismatch "+name)
                report[name]=dict(sha256=records[key]["metrics"]["sha256"],
                                  first=decision(z,ref,front=True,retry=False),
                                  retry=decision(z,ref,front=True,retry=True))
    return report


if __name__=="__main__":
    print(json.dumps(review(Path(sys.argv[1])),allow_nan=False,indent=2))
