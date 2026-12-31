"""Predict re-exit using the recorded past only. Do not infer efficacy from shadow alarms."""
from pathlib import Path
from hashlib import sha256
import json
import sys

import numpy as np
from .go2_gen2_pair import require,write_json,STAND
from .go2_gen2_dynamics import STAND_FILE
from .go2_compound_audit import measured_stop
from ..experiments import go2_gen2_rebound as model


def score(z,stand):
    c=json.loads(str(z["case"]))
    r,ph=z["rows"],z["stages"]
    n=c["n"]
    require(len(r)==n+221 and not str(z["fault"]),"short or failed trajectory")
    observer=model.Rebound()
    trigger=None
    for k in range(n,len(r)-1):
        result=observer.observe(ph[k],r[k,10:14],r[k,14:17],r[k,17:20])
        if result is not None:
            trigger=k
            break
    ready=measured_stop(r,stand)[n+1:]
    bad=np.flatnonzero(np.maximum.accumulate(ready)&~ready)
    loss=int(n+1+bad[0]) if bad.size else None
    early=loss is not None and trigger is not None and trigger<loss
    return dict(name=c["name"],loss=loss,trigger=trigger,kind=observer.kind,
                lead=None if not early else loss-trigger,
                verdict="early" if early else "miss" if loss is not None else
                        "false_alarm" if trigger is not None else "quiet")


def inspect(job):
    files=job/"optimized/work/trials"
    recorded=json.loads((files/"receipt.json").read_text())["files"]
    require(sha256(STAND_FILE.read_bytes()).hexdigest()==STAND,"changed stand")
    stand=dict(np.load(STAND_FILE))
    rows=[]
    for name,digest in recorded.items():
        if name.endswith(".credit.npz") or "-v" in name:
            continue
        p=files/"results"/name
        require(sha256(p.read_bytes()).hexdigest()==digest,"trial mismatch")
        with np.load(p) as z:
            rows.append(score(z,stand))
    counts={v:sum(r["verdict"]==v for r in rows) for v in ("early","miss","false_alarm","quiet")}
    return dict(source=sha256(Path(model.__file__).read_bytes()).hexdigest(),counts=counts,rows=rows)


if __name__=="__main__":
    for job in map(Path,sys.argv[1:]):
        result=inspect(job)
        print(job.name,result["counts"])
        write_json(job/"rebound.json",result)
