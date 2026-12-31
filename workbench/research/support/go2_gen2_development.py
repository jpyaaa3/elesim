"""Reserve independent stage-one inputs before any candidate is evaluated."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_first import COMMANDS, HOME, controller, velocity, diagnose, certify_arm

SEEDS = {"A": 2700011, "B": 2700012}
KINDS = ("turn_on", "turn_off", "left", "right")


def commands(key, kind, at):
    v = velocity(key).tolist()
    straight = [*v[:2], 0.]
    if kind == "turn_on":
        return dict(cmd=straight, switch=[[at, v]])
    if kind == "turn_off":
        return dict(switch=[[at, straight]])
    if kind not in ("left","right"):
        raise ValueError(kind)
    compass = "WASD"
    other = compass[(compass.index(key[0]) + (1 if kind=="left" else -1)) % 4]
    return dict(switch=[[at, velocity(other + key[1]).tolist()]])


def design(seed, limits, accel):
    rng = np.random.default_rng(seed)
    for key in COMMANDS:
        for i in range(4):
            # Bends are per node. The acceleration cap excludes short rolls at
            # the 20% speed floor. Keep all draws within both extrema.
            span = rng.uniform([.016,.251,.025,.025],[.035,.261,.090,.090])[i]
            if i==3 or (i==1 and rng.integers(2)):
                span = -span
            n = int(rng.integers(430,501))
            minimum = max(np.sqrt((10/np.sqrt(3))*abs(span)/accel[i]),1.875*abs(span)/(.35*limits[i]))
            maximum = min((n-1)/200,1.875*abs(span)/(.20*limits[i]))
            ticks = int(rng.integers(int(np.ceil(minimum*100)),int(np.floor(maximum*100))+1))
            u = np.arange(ticks+1)/ticks
            q = np.tile(HOME,(ticks+1,1))
            q[:,i] += span*u**3*(10+u*(-15+6*u))
            yield key, n, i, np.concatenate((q,q[-2::-1]))
        for kind in KINDS:
            yield key,int(rng.integers(430,501)),kind,commands(key,kind,int(rng.integers(160,261)))


def identity(key, n, kind, data):
    # All other plant, load, terrain, start and release conditions are
    # constant within this panel. Fold reflections and ignore nominal seeds.
    v = velocity(key).tolist()
    if isinstance(kind,int):
        changes = [(0,v)]
        q = data
    else:
        changes = [(0,data.get("cmd",v)), *data["switch"]]
        q = np.array([HOME])
    def encode(sign):
        arm = q*[1,sign,1,1]
        arm[arm==0] = 0.
        sequence = [(t,[x,y*sign or 0.,w*sign or 0.]) for t,(x,y,w) in changes]
        return json.dumps([n,sequence,sha256(arm.astype("<f8").tobytes()).hexdigest()])
    return sha256(min(encode(1),encode(-1)).encode()).hexdigest()


def settings():
    from elesim_sim.config.loader import load_app_config
    from elesim_sim.robot.arm.rates import command_rates
    from elesim_pilot.robot.arm.predicted_manual import ServoProfile
    cfg = load_app_config(Path("payload/config/sim/config.yaml"),mode="remote")
    p = ServoProfile(cfg.mapping_config)
    return np.minimum(command_rates(cfg.sim_param,cfg.mapping_config),p.speed),p.accel


def build(out):
    limits,accel = settings()
    cert = certify_arm()
    seen = set()
    panels = {}
    for split,seed in SEEDS.items():
        cases = []
        for key,n,kind,data in design(seed,limits,accel):
            stamp = identity(key,n,kind,data)
            if stamp in seen:
                raise ValueError("reused scene")
            seen.add(stamp)
            c = dict(key=key,name=f"{split}-{key}-{kind}",n=n,tail=220,gen2_first=True,
                     arm_diagnostics=True,split=split,scene=stamp)
            if isinstance(kind,int):
                ticks = len(data)//2
                info = diagnose(ticks,paths_in={key:data})["paths"][key]
                if not (info["sim_samples"]["accepted"] and info["legacy_segment"]["accepted"]
                        and info["pilot_tickwise"]["accepted"] and min(info["body_floor_min_mm"])>20):
                    raise ValueError((split,key,kind,info))
                info.update(q=data.tolist(),half_ticks=ticks,axis=kind,speed_limit=limits[kind],
                            peak_accel=10/np.sqrt(3)*np.ptp(data[:,kind])/(ticks*.01)**2,
                            accel_limit=accel[kind],trace_substeps=False,pulse_tick=None,point=None,arm="axis")
                c.update(stratum="axis",domain="gen2-arm",dynamic=True,arm_certificate=cert,gen2_probe=info)
            else:
                c.update(stratum="switch",gen2_ideal=True,**data)
            cases.append(controller(c,"D2"))
        panels[split]=cases
    out.mkdir(parents=True,exist_ok=False)
    for split,cases in panels.items():
        target=out/(split+".json")
        target.write_text(json.dumps(cases,allow_nan=False,sort_keys=True))
        print(split,len(cases),sha256(target.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    build(Path(sys.argv[1]))
