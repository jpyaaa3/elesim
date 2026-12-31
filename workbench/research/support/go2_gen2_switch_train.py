"""Open stage-two sweeps with command changes near peak arm velocity."""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_development import COMMANDS, HOME, settings, certify_arm, controller, commands, diagnose, velocity
from ..experiments.go2_gen2_physics import trajectory


def design(seed,limits,accel):
    rng=np.random.default_rng(seed)
    for i,key in enumerate(COMMANDS):
        axis=i%4
        span=rng.uniform([.043,.51,.086,.086],[.062,.68,.143,.143])[axis]
        if axis==3 or (axis==1 and i>=4):
            span=-span
        low=max(np.sqrt((10/np.sqrt(3))*abs(span)/accel[axis]),1.875*abs(span)/(.50*limits[axis]))
        high=min(2.,1.875*abs(span)/(.20*limits[axis]))
        half=int(rng.integers(max(154,int(np.ceil(low*100))),int(np.floor(high*100))+1))
        t=np.arange(half+1)/half
        q=np.tile(HOME,(half+1,1))
        q[:,axis]+=span*t**3*(10+t*(-15+6*t))
        if axis==1:
            q[:,2]+=.120*t**3*(10+t*(-15+6*t))
        change=commands(key,("left","right")[(i//2+i//4)%2],half//2+int(rng.integers(-9,10)))
        if (i+i//4)%2:
            change["switch"].append([3*half//2+int(rng.integers(-9,10)),velocity(key).tolist()])
        yield key,axis,np.concatenate([q,q[-2::-1]]),change


def cases(seed):
    limits,accel=settings()
    cert=certify_arm()
    result=[]
    for key,axis,q,change in design(seed,limits,accel):
        half=len(q)//2
        info=diagnose(half,paths_in={key:q})["paths"][key]
        info.update(q=q.tolist(),axis=axis,half_ticks=half,speed_limit=limits[axis],
                    peak_accel=10/np.sqrt(3)*np.ptp(q[:,axis])/(half*.01)**2,
                    accel_limit=accel[axis],trace_substeps=False,pulse_tick=None,point=None,arm="axis")
        c=controller(dict(key=key,n=420,tail=300,name="open-switch-"+key,gen2_first=True,
                          dynamic=True,gen2_dynamic_support="carriage",gen2_terminal="angular135",
                          arm_diagnostics=True,gen2_probe=info,domain="gen2-arm",arm_certificate=cert,
                          **change),"D2")
        trajectory(c)
        active=np.flatnonzero(np.ptp(q,axis=0))
        rate=np.asarray(info["peak_abs_speed"])[active]/limits[active]
        if not (np.all((rate>=.20)&(rate<=.50)) and np.all(10/np.sqrt(3)*np.ptp(q,axis=0)/(half*.01)**2<=accel)):
            raise ValueError((key,rate))
        info["axes"]=active.tolist()
        result.append(c)
    return result


if __name__=="__main__":
    data=json.dumps(cases(3001),sort_keys=True,allow_nan=False)
    path=Path(sys.argv[1])
    with path.open("x") as f:
        f.write(data)
