"""Public-only brake test. Dissipate lift along each supporting contact ray."""
from pathlib import Path
import numpy as np


def forces(s):
    # World-frame force applied by the foot. An upward increment removes
    # support. The ray crosses the base origin, so it adds no pitch moment
    # there. The loaded system's actual COM can differ from this origin.
    loads = np.maximum(s.loads[0], 0.)
    roll, pitch = s.rpy[0, :2]
    rate = np.cos(roll)*s.omega[0, 1] - np.sin(roll)*s.omega[0, 2]
    vz = s.world_velocity[0, 2]
    rising = vz + .1934*np.cos(pitch)*rate
    rear = loads[2:].sum()/max(1., loads.sum())
    arm = s.feet[0] - s.pos[0]
    contact = (arm[:,2] < -.15) & (loads > 5.)
    spare = np.where(contact, loads-5., 0.)
    # Unwind only upward translation, on roughly half a braking horizon.
    # Do not retract when the trunk is sinking but the hips rotate upward.
    strength = np.clip((.30-rear)/.20, 0., 1.) * np.clip(rising/.10, 0., 1.)
    relief = strength*min(.10*spare.sum(), 20.*max(0.,vz)/.12)
    vertical = relief*spare/max(1.,spare.sum())
    force = np.zeros((4,3))
    force[contact] = arm[contact]*(vertical[contact]/arm[contact,2])[:, None]
    return force, np.array([vz, rising, rear, relief])


class Heave:
    def __init__(self):
        self.rows = []
        self.scale = 0.

    def target(self, k, age, last, u, s, base):
        if age <= 0:
            self.scale = 0.
        if not 0 <= age < 24 or last[0] <= 0 or last[1] or not last[2] or np.any(u):
            return base
        from go2_repair_finish import LEG_ORDER, _reaction_torque
        force, state = forces(s)
        body = s.rot[0].apply(force)
        q = s.q[0,LEG_ORDER].reshape(4,3)
        torque = _reaction_torque(q,body).ravel()
        # Use one scalar for all joints to preserve the contact rays. Never
        # carry an old thrust across liftoff. Taper to zero before handover.
        self.scale = min(self.scale+.125, 1., (23-age)/8., .8/max(.8,abs(torque).max()))
        delta = np.zeros(12)
        delta[LEG_ORDER] = torque*self.scale/20.
        self.rows.append(np.r_[k,age,state,self.scale,delta])
        return base + delta


def overlay(expected, entries, donors):
    if not donors or any(r["scene"] not in donors for r in entries):
        raise ValueError("unexpected public input")
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    text = expected[key].decode()
    for old,new in (
        ("    roll_log=[]", """    roll_log=[]
    from go2_gen2_deadline_heave import Heave
    heave = Heave()"""),
        ("            demand = 20*(gait.cts[0]-s.q[0])-.5*dq", """            brake_base = gait.cts[0]
            if event_stop and entry is None:
                brake_base = heave.target(k,age,last,u,sensed,brake_base)
            demand = 20*(brake_base-s.q[0])-.5*dq"""),
        ("goal=robust.target(k,sensed,u,gait.cts[0],False,", "goal=robust.target(k,sensed,u,brake_base,False,"),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["heave"] = np.asarray(heave.rows).reshape(-1,19)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if text.count(old) != 1:
            raise ValueError("unknown brake path")
        text = text.replace(old,new)
    compile(text,key,"exec")
    files[key] = text.encode()
    return files


def worker_sources(template,pins,rows,donors):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template,pins),rows,donors)


def score(case,z,donors,stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    a = z["heave"]
    if (case["scene"] not in donors or a.ndim!=2 or a.shape[1]!=19 or not np.isfinite(a).all()
            or np.any(np.diff(a[:,0])<=0) or np.any((a[:,1]<0)|(a[:,1]>=24))
            or np.any(abs(a[:,7:])>.0400001) or np.any(a[a[:,1]==23,7:]!=0)
            or np.any(a[(a[:,2]<=0)|(a[:,3]<=0),7:]!=0)):
        raise ValueError("unverified heave intervention")
    return bare.score(case,z,stand)
