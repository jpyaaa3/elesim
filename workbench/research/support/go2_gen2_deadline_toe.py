"""Public causal test of a short loaded forefoot at brake onset."""
from pathlib import Path

import numpy as np


MODES = ("shorttoe", "diagonal")


class ToeRamp:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("unknown toe ramp")
        self.mode = mode
        self.rows = []
        self.active = False

    def apply(self, k, age, last, cmd, s, nominal):
        if age == 0:
            self.active = False
            self.ceiling = 1.
            self.offset = 0
            self.leg = 0
        if age < 0 or age >= 24 or np.any(cmd) or last[0] <= 0 or last[1] or not last[2]:
            return nominal
        yaw = s.rpy[0, 2]
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        speed = s.world_velocity[0, :2] @ axis
        reach = (s.feet[0, :2, :2] - s.pos[0, :2]) @ axis
        loads = np.maximum(0., s.loads[0])
        if age == 0:
            self.leg = int(np.argmin(reach))
            support = loads[[1-self.leg, 2+self.leg]]
            # A full fore-swing takes ~100 ms. The longer foot must cover
            # the projected advance while the short one leaves the floor.
            self.active = bool(speed >= .5 and reach.min() < .1934-.10*speed
                               and reach.max() > .1934 and loads[self.leg] > 5.
                               and min(support) > 5. and sum(support) >= .40*sum(loads))
        if self.active and self.mode == "diagonal" and age <= 6:
            support = loads[[1-self.leg,2+self.leg]]
            if min(support) > 5. and loads[self.leg] > 5. and self.offset == age-1:
                self.offset = age
        out = nominal.copy()
        if self.active:
            x = max(0., (age-self.offset)/(24-self.offset))
            curve = (1.-x*x)**(4.5*(24-self.offset)/24.)
            self.ceiling = min(self.ceiling, max(curve, nominal[0]/last[0]))
            out[0] = self.ceiling*last[0]
        self.rows.append(np.r_[k,age,self.active,self.leg,self.offset,speed,reach,loads,last[0],nominal,out])
        return out


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_speed as speed
    mode, donors = config
    if mode not in MODES:
        raise ValueError("unknown study")
    files = speed.overlay(expected, entries, ("front", donors))
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    text = files[key].decode()
    for anchor, new in (
        ("    roll_log=[]", f"""    roll_log=[]
    from go2_gen2_deadline_toe import ToeRamp
    toe_ramp = ToeRamp({mode!r})"""),
        ("            if restart_mode:\n                dispatch.append", """            if release is not None and entry is None:
                actual = toe_ramp.apply(k,age,last,u,sensed,actual)
            if restart_mode:
                dispatch.append"""),
        ('    evidence["guard_vx"] =', '''    evidence["toe_ramp"] = np.asarray(toe_ramp.rows).reshape(-1,19)
    evidence["guard_vx"] ='''),
    ):
        if text.count(anchor) != 1:
            raise ValueError("changed command path")
        text = text.replace(anchor,new)
    compile(text,key,"exec")
    files[key]=text.encode()
    return files


def score(case,z,config,stand):
    from . import go2_gen2_deadline_speed as speed
    rows=z["toe_ramp"]
    if (rows.ndim != 2 or rows.shape[1] != 19 or not np.isfinite(rows).all()
            or np.any((rows[:,1]<0)|(rows[:,1]>=24))
            or np.any((rows[:,4]<0)|(rows[:,4]>6))
            or not np.array_equal(rows[:,14:16],rows[:,17:19])
            or np.any(rows[:,16] > rows[:,12]+1e-8) or np.any(rows[:,16] < -1e-8)
            or not np.allclose(z["gen2_dispatch"][rows[:,0].astype(int),3:],rows[:,16:],rtol=0.,atol=1e-7)):
        raise ValueError("invalid toe trace")
    return speed.score(case,z,("front",config[1]),stand)


def worker_sources(template,pins,rows,config):
    from . import go2_gen2_deadline_training_protected as reg
    return overlay(reg._frozen_sources(template,pins),rows,config)
