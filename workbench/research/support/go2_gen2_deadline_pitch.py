"""Public restart study. Bound longitudinal deceleration during front tipping."""
from pathlib import Path

import numpy as np


MODES = ("rate", "reach", "brace")


class PitchBrake:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("unknown brake")
        self.mode = mode
        self.trace = []
        self.limit = 1.

    def request(self, age, last, sample, nominal):
        if age <= 0:
            self.limit = 1.
        if self.mode != "brace" or not 0 <= age < 24 or last[0] <= 0 or last[1] or not last[2]:
            return nominal
        # Keep the pre-existing launch until unload. Slow the drop in forward
        # speed at high pitch, leaving yaw and the 240 ms stop time intact.
        pitch = sample.rpy[0, 1]
        blend = np.clip((pitch-np.deg2rad(4.))/np.deg2rad(4.), 0., 1.)
        factor = nominal[0]/last[0]
        self.limit = min(self.limit, factor + blend*max(0., 1.-age/24.-factor))
        target = nominal.copy()
        target[0] = last[0]*self.limit
        return target

    def target(self, k, age, last, command, sample, base):
        if not 0 <= age < 24 or np.any(command) or last[0] <= 0 or last[1] or not last[2]:
            return base
        from go2_repair_finish import LEG_ORDER, _reaction_torque
        loads = np.maximum(sample.loads[0], 0.)
        pitch = sample.rpy[0, 1]
        # HomeGait.sample already reports body rates. For XYZ Euler angles
        # the pitch derivative is independent of the current heading.
        roll = sample.rpy[0, 0]
        rate = np.cos(roll)*sample.omega[0, 1] - np.sin(roll)*sample.omega[0, 2]
        share = loads[2:].sum()/max(1., loads.sum())
        torque = np.zeros(12)
        # Tangential reaction below the trunk opposes nose-down angular
        # velocity. Cap at 6% of measured vertical load, then taper to zero.
        risk = np.clip((pitch+.10*rate-np.deg2rad(7.))/np.deg2rad(4.), 0., 1.)
        risk *= np.clip((.24-share)/.18, 0., 1.)
        if risk > 0. and min(loads[:2]) > 5.:
            force = np.zeros((4, 3))
            force[:2, 0] = -risk*min(6., .06*min(loads[:2]))
            if self.mode in ("reach", "brace") and age >= 12:
                # Only descend free hind toes toward the observed support plane.
                height = sample.feet[0, :, 2]
                gap = np.clip((height[2:]-max(height[:2])-.003)/.025, 0., 1.)
                force[2:, 2] = -5.*gap*risk*np.clip(1.-loads[2:]/5., 0., 1.)
            q = sample.q[0, LEG_ORDER].reshape(4, 3)
            effort = _reaction_torque(q, force).ravel()
            torque[LEG_ORDER] = effort*min(1., (23-age)/4.)*.8/max(.8, abs(effort).max())
        row = np.r_[k, age, pitch, rate, share, self.limit, torque]
        if not np.isfinite(row).all():
            raise ValueError("invalid pitch feedback")
        self.trace.append(row)
        return base + torque/20.


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_contact_probe as probe
    mode, donors = config
    if mode not in MODES:
        raise ValueError("unregistered study")
    probe.overlay(expected, entries, donors)  # same v10, off, and scene allowlist
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    text = files[key].decode()
    for anchor, new in (
        ("    roll_log=[]", f"""    roll_log=[]
    from go2_gen2_deadline_pitch import PitchBrake
    pitch_brake = PitchBrake({mode!r})"""),
        ("            if restart_mode:\n                dispatch.append", """            if release is not None and entry is None:
                actual = pitch_brake.request(age,last,sensed,actual)
            if restart_mode:
                dispatch.append"""),
        ("            demand = 20*(gait.cts[0]-s.q[0])-.5*dq", """            brake_base = gait.cts[0]
            if event_stop and entry is None:
                brake_base = pitch_brake.target(k,age,last,u,sensed,brake_base)
            demand = 20*(brake_base-s.q[0])-.5*dq"""),
        ("goal=robust.target(k,sensed,u,gait.cts[0],False,", "goal=robust.target(k,sensed,u,brake_base,False,"),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["pitch_brake"] = np.asarray(pitch_brake.trace).reshape(-1,18)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if text.count(anchor) != 1:
            raise ValueError("changed command path "+anchor)
        text = text.replace(anchor, new)
    compile(text, key, "exec")
    files[key] = text.encode()
    return files


def score(case, z, config, stand):
    from . import go2_gen2_deadline_contact_probe as probe
    rows = z["pitch_brake"]
    if (rows.ndim != 2 or rows.shape[1] != 18 or not np.isfinite(rows).all()
            or np.any(np.abs(rows[:, 6:]) > .8000001)
            or np.any((rows[:, 1] < 0) | (rows[:, 1] >= 24))):
        raise ValueError("invalid pitch brake trace")
    return probe.score(case, z, config[1], stand)


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)
