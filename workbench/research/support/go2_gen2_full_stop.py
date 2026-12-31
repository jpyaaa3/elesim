"""Open diagnostic for a full stop during a simultaneous rail and bending sweep."""
import json
from pathlib import Path
import sys
import numpy as np
from .go2_gen2_development import settings, HOME, diagnose, controller, velocity, certify_arm, COMMANDS
from ..experiments.go2_gen2_restart_clock import restart_clock
from ..experiments.go2_gen2_physics import trajectory


def samples():
    t=200
    k=np.arange(t+1,dtype=np.int64)
    f=k**3*(10*t*t-15*t*k+6*k*k)/t**5
    outward=np.array(HOME)+np.outer(f,[.055,0.,.11,0.])
    return np.concatenate([outward,outward[-2::-1]])


def plan():
    q=samples()
    speed,accel=settings()
    active=[0,2]
    rate=np.max(abs(np.diff(q,axis=0)),axis=0)*100
    peak=np.ptp(q,axis=0)*10/np.sqrt(3)/4.
    ratio=rate[active]/speed[active]
    if not (np.all((ratio>=.20)&(ratio<=.50)) and np.all(peak<=accel)):
        raise ValueError("unregistered arm rates")
    spec=diagnose(200,paths_in={"sweep":q})["paths"]["sweep"]
    spec.update(q=q.tolist(),half_ticks=200,axes=active,speed_fraction=ratio.tolist(),
                peak_accel=peak.tolist(),trace_substeps=False,pulse_tick=None,point=None,arm="sweep")
    cert=certify_arm()
    cases=[]
    for key in COMMANDS:
        c=controller(dict(name="full-"+key,key=key,n=760,tail=300,gen2_first=True,
                          gen2_terminal="angular135",gen2_restart="stand",dynamic=True,
                          gen2_dynamic_support="carriage",gen2_probe=spec,
                          domain="gen2-arm",arm_certificate=cert,
                          switch=[[300,[0.,0.,0.]],[520,velocity(key).tolist()]]),"D2")
        restart_clock(c)
        trajectory(c)
        cases.append(c)
    return cases


if __name__=="__main__":
    path=Path(sys.argv[1])
    data=json.dumps(plan(),sort_keys=True,allow_nan=False)
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("x") as f:
            f.write(data)
    if data!=path.read_text():
        raise ValueError("different full-stop geometry")
