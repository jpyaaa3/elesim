"""Public forward-turn probe. Change only forefoot swing targets before braking."""
from pathlib import Path

import numpy as np


class FrontStep:
    def __init__(self):
        self.low = np.zeros(2, dtype=int)
        self.last = np.zeros((4,3))
        self.trace = []
        self.bias = None

    def step(self, k, sample, u, q):
        from elesim_sim.robot.go2.home_gait.equations import leg_angles
        from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets
        if self.bias is None:
            if k != 0:
                raise ValueError("missing standing observation")
            if __package__:
                from .go2_gen2_deadline_balance_point import estimate
            else:
                from go2_gen2_deadline_balance_point import estimate
            self.bias = estimate(sample)
        # Never initiate on a loaded toe. A few updates of bounded slew
        # release the displacement after contact or a command change.
        loads = sample.loads[0,:2]
        if self.trace and k != self.trace[-1][0]+2:
            self.low.fill(0)
            self.last.fill(0.)
        self.low = np.where(loads <= 5., self.low + 1, 0)
        enabled = u[0] > 0. and u[1] == 0. and u[2] != 0.
        distance = np.clip(self.bias-.032, 0., .012) if enabled else 0.
        reach = np.where(self.low >= 2, distance, 0.)
        desired = np.zeros_like(self.last)
        if reach.any():
            angles = np.asarray(q, dtype=float).reshape(3,4).T
            local = foot_offsets(angles)
            moved = local.copy()
            moved[:2,0] += reach
            # Subtract the same inverse kinematics at zero displacement.
            desired = leg_angles(moved) - leg_angles(local)
            desired *= .04/np.maximum(.04, abs(desired).max(axis=1, keepdims=True))
        change = desired - self.last
        self.last += change * (.01/np.maximum(.01, abs(change).max(axis=1, keepdims=True)))
        out = self.last.T.flatten()
        self.trace.append(np.r_[k,self.bias,loads,reach,out])
        return out


def overlay(expected, entries, donors):
    from . import go2_gen2_deadline_balance_point as bp
    if len(donors) != 16 or len(entries) != 32 or {e["scene"] for e in entries} != donors:
        raise ValueError("unmatched restart inputs")
    files = expected.copy()
    for path in (Path(__file__), Path(bp.__file__)):
        files[path.name] = path.read_bytes()
    key = "go2_compound_trial.py"
    text = files[key].decode()
    for old,new in (
        ("    roll_log=[]", """    roll_log=[]
    from go2_gen2_deadline_front_step import FrontStep
    front_step = FrontStep()"""),
        ("                gait.cts[0]+=adjust", """                gait.cts[0]+=adjust
                front_delta = front_step.step(k,sensed,u,gait.cts[0])
                if front_delta.any():
                    gait.cts[0]+=front_delta"""),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["front_step"] = np.asarray(front_step.trace).reshape(-1,18)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if text.count(old) != 1:
            raise ValueError("unexpected CTS path")
        text = text.replace(old,new)
    compile(text,key,"exec")
    files[key] = text.encode()
    return files


def worker_sources(template,pins,rows,donors):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template,pins),rows,donors)


def check_trace(trace):
    if (trace.ndim != 2 or trace.shape[1]!=18 or not len(trace) or not np.isfinite(trace).all()
            or trace[0,0]!=0 or np.any(np.diff(trace[:,0])<2) or np.any(trace[:,0]%2)
            or np.any(trace[:,1]!=trace[0,1]) or np.any(trace[:,4:6]<0)
            or np.any(trace[:,4:6]>.012) or np.any((trace[:,2:4]>5.) & (trace[:,4:6]>0.))
            or np.any(abs(trace[:,6:])>.0400001) or np.any(trace[:,6:].reshape(-1,3,4)[:,:,2:])
            or np.any(abs(np.diff(trace[:,6:],axis=0,prepend=np.zeros((1,12))))>.0100001)):
        raise ValueError("invalid front swing trace")


def score(case,z,donors,stand):
    from ..analysis import go2_gen2_deadline_map as motion
    if case["scene"] not in donors:
        raise ValueError("unknown restart")
    check_trace(z["front_step"])
    return motion.score(case,z,stand)
