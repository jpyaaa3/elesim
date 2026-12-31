"""Stage-two development screen. Two new exposures per direction, outside A/B."""
import json
from pathlib import Path
import sys
import numpy as np

from .go2_gen2_development import COMMANDS, HOME, diagnose, controller, velocity, settings, certify_arm, commands
from .go2_gen2_carry_plan import rail_panels, static_certificate, compose_urdf
from ..experiments.go2_gen2_carry import common_plant
from ..experiments.go2_gen2_restart_clock import restart_clock
from ..experiments.go2_gen2_physics import trajectory


def sweep(t,mm,roll,bend1,bend2):
    # Avoid platform-dependent vector powers when hashing exact trajectories.
    k=np.arange(t+1,dtype=np.int64)
    f=k**3*(10*t*t-15*t*k+6*k*k)/t**5
    delta=np.array([mm*.001,*np.deg2rad([roll,bend1/5,bend2/5])])
    q=np.asarray(HOME)+np.outer(f,delta)
    return np.concatenate((q,q[-2::-1]))


def envelope(q,speed,accel):
    half=len(q)//2
    span=np.ptp(q,axis=0)
    active=np.flatnonzero(span)
    peak=span*10/np.sqrt(3)/(half*.01)**2
    ratio=(np.max(abs(np.diff(q,axis=0)),axis=0)*100/speed)[active]
    limits=np.array([.065,*np.deg2rad([45.,12.,12.])])
    if not (len(active) in (1,2) and np.array_equal(q,q[::-1]) and np.array_equal(q[0],HOME)
            and np.all(span<=limits+1e-12) and (0 not in active or span[0]>=.015-1e-12)
            and np.all((ratio>=.20)&(ratio<=.50)) and np.all(peak<=accel)):
        raise ValueError(("stage-two arm bounds",span,ratio,peak))
    return dict(half_ticks=half,axes=active.tolist(),speed_fraction=ratio.tolist(),
                peak_accel=peak.tolist(),speed_limits=speed.tolist(),accel_limits=accel.tolist())


def arm_cases():
    poses=[(276,65,0,60,0),(210,0,45,40,0),(280,0,0,59,-60),(265,63,0,0,-57),
           (206,0,-44,39,0),(268,0,0,58,-55),(225,61,0,48,0),(233,62,0,0,-50)]
    limits=settings()
    cert=certify_arm()
    for i,(key,spec) in enumerate(zip(COMMANDS,poses,strict=True)):
        q=sweep(*spec)
        opts=envelope(q,*limits)
        t=opts["half_ticks"]
        info=diagnose(t,paths_in={key:q})["paths"][key]
        info.update(opts,q=q.tolist(),trace_substeps=False,pulse_tick=None,point=None,arm="sweep")
        # Only consecutive target samples are requested. Direct end-point
        # admission is recorded separately and not substituted for this path.
        if i in (1,5):
            stop=t+70
            change=dict(gen2_restart="stand",switch=[[stop,[0.,0.,0.]],[stop+220,velocity(key).tolist()]])
            n=stop+220+254
        else:
            change=commands(key,"left" if i%2 else "right",t//2)
            if i in (2,7):
                change["switch"].append([3*t//2,velocity(key).tolist()])
            n=2*t+83+i
        c=controller(dict(key=key,name="check-arm-"+key,n=n,tail=300,stratum="arm_switch",gen2_first=True,
                          gen2_terminal="angular135",dynamic=True,arm_diagnostics=True,
                          gen2_dynamic_support="carriage",gen2_probe=info,
                          domain="gen2-arm",arm_certificate=cert,**change),"D2")
        if "gen2_restart" in c:
            restart_clock(c)
        trajectory(c)
        yield c


def loads():
    fixed=[]
    moving=[]
    for i,key in enumerate(COMMANDS):
        n=486+2*i
        if i%2==0:
            path,cert=static_certificate(ticks=180+n+300+1)
            raw,expected=compose_urdf("G",.19)
            plant=dict(static_pose=path[0].tolist(),certificate=cert,expected=expected,robot_xml=raw.decode())
            fixed.append(controller(dict(key=key,name="check-static-"+key,n=n,tail=300,stratum="load",
                       gen2_first=True,gen2_terminal="angular135",gen2_ideal=True,arm_diagnostics=True,
                       gen2_walk_support="gravity",gen2_carry=plant),"D2"))
        else:
            span,half=((64,207),(59,201),(52,192),(47,183))[i//2]
            c=dict(rail_panels(span,half,cylinder_kg=.45,release=n))["cylinder"][i]
            moving.append(dict(c,name="check-rail-"+key,stratum="load_arm"))
    common_plant(fixed)
    common_plant(moving)
    return fixed,moving


if __name__=="__main__":
    root=Path(sys.argv[1])
    for name,cases in (("arm",list(arm_cases())),("tip",None),("hug",None)):
        if name=="tip":
            cases,rail=loads()
        elif name=="hug":
            cases=rail
        text=json.dumps(cases,sort_keys=True,allow_nan=False)
        p=root/(name+".json")
        if not p.exists():
            with p.open("x") as f:
                f.write(text)
        if p.read_text()!=text:
            raise ValueError("screen registration changed")
        print(name,len(cases),flush=True)
