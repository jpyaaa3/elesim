"""Signed early forefoot reach in the first public deceleration window."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import go2_gen2_deadline_swing_pulse as pulse
else:
    import go2_gen2_deadline_swing_pulse as pulse


SIGNS = {"lead-plus": 1, "lead-minus": -1}


def reach_step(base, extra, rpy, leg):
    from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets
    original = foot_offsets(base.reshape(3, 4).T)[leg]
    shifted = foot_offsets((base+extra).reshape(3, 4).T)[leg]
    return Rotation.from_euler("xyz", (*rpy[:2], 0.)).apply(shifted-original)[0]


def advance(previous, desired, learned, prior_total):
    """Move the whole leg together and share the slew budget with the actor."""
    diff = desired - previous
    change = np.abs(diff).max()
    if not change:
        return previous
    # The actor may acquire load on this tick. Only spend the remaining
    # directional margin and allow the intervention to decay after contact.
    origin = learned + previous
    lower = np.maximum(-.04, prior_total-.01)
    upper = np.minimum(.04, prior_total+.01)
    moving = diff != 0
    room = np.where(diff > 0, upper-origin, lower-origin)
    fraction = min(1., .008/change, np.min(room[moving]/diff[moving]))
    if fraction >= 1.-1.e-12:
        return desired
    return previous + max(0., fraction)*diff


class Lead:
    def __init__(self, study):
        self.sign = SIGNS[study]
        self.last = np.zeros(3)
        self.previous = np.zeros(12)
        self.extra = np.zeros(12)
        self.step = np.zeros(2)
        self.start = self.leg = self.loads = None
        self.closed = self.releasing = False
        self.log, self.bases, self.steps = [], [], []

    def apply(self, k, phase, position, obs, base, learned):
        if k != len(self.log):
            raise ValueError("lost leading swing tick")
        if phase == "walk" and obs[:3].any():
            self.last = obs[:3].copy()
        if self.start is None and phase == "decel":
            self.start = k
        if self.start is not None and (phase != "decel" or position or obs[:3].any()):
            self.closed = True
        age = k-self.start if self.start is not None else -1
        loads = obs[12:14]
        if self.leg is not None and (loads[self.leg] > 5. or loads[1-self.leg] <= 7.):
            self.releasing = True
        if k % 2 == 0 and not self.closed and 0 <= age < 24:
            if (self.leg is None and age <= 8 and self.loads is not None
                    and self.last[0] > 0. and self.last[1] == 0. and self.last[2] != 0.):
                for i in (0, 1):
                    if (max(self.loads[i], loads[i]) <= 5.
                            and min(self.loads[1-i], loads[1-i]) > 7.
                            and not learned[i::4].any()):
                        self.leg = i
                        break
            if self.leg is not None:
                self.releasing |= age >= 14
                goal = np.zeros(12)
                if not self.releasing:
                    goal, _ = pulse.toe_goal(base, obs[3:6], self.leg, self.sign, .032)
                self.extra = advance(self.extra, goal, learned, self.previous)
                self.step[self.leg] = reach_step(base, self.extra, obs[3:6], self.leg)
        total = learned + self.extra
        if (np.max(abs(total)) > .040000000001 or np.max(abs(total-self.previous)) > .010000000001
                or (k % 2 and not np.array_equal(total, self.previous))
                or (self.extra.any() and (self.closed or not 0 <= age < 24))):
            raise ValueError("unbounded early reach or late release")
        self.loads = loads.copy()
        self.previous = total
        self.log.append(self.extra.copy())
        self.bases.append(base.copy())
        self.steps.append(self.step.copy())
        return self.extra


def overlay(expected, entries, config):
    study, scenes = config
    if study not in SIGNS:
        raise ValueError("unknown leading swing direction")
    # Retain the exact signed 1206 motor hook and diagnostics. Only replace
    # the class instantiated at trial initialization, before any integration.
    sign = "swing-plus" if SIGNS[study] > 0 else "swing-minus"
    files = pulse.overlay(expected, entries, (sign, scenes))
    trial, own = "go2_compound_trial.py", Path(__file__)
    before = f"from go2_gen2_deadline_swing_pulse import SwingPulse\n    robust.cts_swing = SwingPulse({sign!r})"
    after = f"from go2_gen2_deadline_lead import Lead\n    robust.cts_swing = Lead({study!r})"
    if own.name in files or files[trial].count(before.encode()) != 1:
        raise ValueError("unexpected signed swing worker")
    files[trial] = files[trial].replace(before.encode(), after.encode())
    compile(files[trial], trial, "exec")
    files[own.name] = own.read_bytes()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def verify(case, z, config):
    study, scenes = config
    if (study not in SIGNS or len(scenes) != 16 or case["scene"] not in scenes
            or case["split"] != "screen" or "ablate" in case or "gen2_terrain" in case
            or "physical" in case or case.get("gain", 1.) != 1.):
        raise ValueError("unregistered early swing")
    extra, base, step = (z["cts_swing_"+key] for key in ("extra","base","step"))
    y, phases, obs = z["robust_targets"], z["robust_phase"], z["robust_feedback"]
    n = len(phases)
    if (not n or y.shape != (n,50) or obs.shape != (n,52) or extra.shape != (n,12)
            or base.shape != extra.shape or step.shape != (n,2) or phases.shape != (n,)
            or not all(np.isfinite(v).all() for v in (y, obs, base, extra, step))
            or not np.array_equal(y[:,0], np.arange(n)) or not np.isin(y[:,1], [0.,1.]).all()):
        raise ValueError("invalid early swing records")
    replay = Lead(study)
    for k, row in enumerate(y):
        replay.apply(k, phases[k], bool(row[1]), obs[k], base[k], row[14:26])
    if (not np.allclose(replay.log, extra, atol=1.e-12, rtol=0.)
            or not np.allclose(replay.steps, step, atol=1.e-12, rtol=0.)
            or not np.array_equal(base+extra, y[:,26:38])):
        raise ValueError("unverified early swing")


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case, z, config)
    return bare.score(case, z, stand)
