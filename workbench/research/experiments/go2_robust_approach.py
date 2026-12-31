"""One position residual on an already airborne final toe. Research only.

The destination, trajectory clock and completed contacts belong to the
existing brake. No extra transfer, anchor change or authority over support.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_context import ContextPolicy, PLACEMENTS
    from .go2_robust_control import SLEW
else:
    from go2_robust_context import ContextPolicy, PLACEMENTS
    from go2_robust_control import SLEW


@dataclass(frozen=True)
class Swing:
    leg: int
    step: int
    duration: int
    target: np.ndarray

    @classmethod
    def last(cls, brake):
        i = brake.leg
        if i is None or len(brake.done) != 3 or brake.fault:
            return None
        if set(brake.done) != set(range(4))-{i} or brake.phase != PLACEMENTS[i]:
            raise ValueError("Inconsistent final swing")
        return cls(i, brake.step, brake.swing_ticks, brake.targets[i, :2].copy())


def jacobian(q, i):
    """Toe centre in body axes. Include the -2 mm local x contact offset."""
    h, t, c = q
    u = t+c
    lower = .213*np.cos(u)-.002*np.sin(u)
    depth = .213*np.cos(t)+lower
    x2 = -.213*np.sin(u)-.002*np.cos(u)
    x = -.213*np.sin(t)+x2
    side = .0955 if i % 2 == 0 else -.0955
    a, b = np.sin(h), np.cos(h)
    return np.array([[0., -depth, -lower],
                     [depth*b-side*a, x*a, x2*a],
                     [side*b+depth*a, -x*b, -x2*b]])


def horizontal(j, miss):
    """Maximize closing speed in the one-update box with zero vertical step.

    At a vertex of the box cut by a plane at least two joints are at their
    bounds. Keep an exact collinear solution for directions near the axes.
    """
    norm = np.linalg.norm(miss)
    if norm < 1.e-8 or np.linalg.cond(j) > 20.:
        return np.zeros(3)
    direct = np.linalg.solve(j, np.r_[miss, 0.])
    best = direct * min(1., SLEW/abs(direct).max())
    score = miss @ (j[:2] @ best)
    for free in range(3):
        if abs(j[2, free]) < 1.e-8:
            continue
        for pair in product((-SLEW, SLEW), repeat=2):
            raw = np.insert(pair, free, 0.)
            raw[free] = -(j[2] @ raw)/j[2, free]
            if abs(raw[free]) > SLEW:
                continue
            xy = j[:2] @ raw
            value = miss @ xy
            if value > score and value >= .9*norm*np.linalg.norm(xy):
                best, score = raw, value
    # Cap the step at half the estimated shortfall even for a free joint.
    return best * min(1., .5*norm/np.linalg.norm(j[:2] @ best))


class Approach:
    """Inspect every delivered sample, emit at most one two-tick pulse."""

    columns = ("tick", "stamp", "leg", "step", "duration", "gap_m", "load_N",
               "previous_N", "target_x", "target_y", "miss_x", "miss_y",
               "step_x", "step_y", "step_z", "hip", "thigh", "calf")

    def __init__(self):
        self.previous = None
        self.sent = False
        self.tick = -1
        self.records = []

    def step(self, k, s, u, phase, clocks, swing):
        stamp = int(clocks[1])
        if k != self.tick+1 or not max(0, k-2) <= stamp <= k:
            raise ValueError("Out of sequence landing observation")
        self.tick = k
        action = np.zeros(12)
        if swing is None or np.any(u):
            self.previous = None
            if np.any(u):
                self.sent = False
            return action
        i, t, duration = swing.leg, swing.step, swing.duration
        if phase != PLACEMENTS[i] or duration < 1 or t < 0:
            raise ValueError("Invalid approach clock")
        if clocks[0] != stamp or clocks[3] != stamp:
            self.previous = None
            return action
        feet, loads = s.feet[0], s.loads[0]
        gap = feet[i, 2]-np.median(np.delete(feet[:, 2], i))
        force = float(loads[i])
        old = self.previous
        self.previous = (stamp, i, force, feet[i, :2].copy(), gap)
        # Only the last full 50 Hz update with one tick of touchdown margin.
        # No pulse on the nominal terminal tick even with a two-tick delay.
        if k % 2 or self.sent or not 3 <= duration-t <= 4 or t*2 <= duration:
            return action
        if (old is None or old[:2] != (stamp-1, i) or max(old[2], force) > 5.
                or gap <= .005 or gap <= old[4] or np.count_nonzero(loads > 5.) < 2):
            return action
        remaining = swing.target-feet[i, :2]
        velocity = feet[i, :2]-old[3]
        horizon = k-stamp+duration-t-1
        miss = remaining-velocity*horizon
        # Reject overshoot, progress away from the target and a sideways
        # prediction. The moving foot must still need to close the gap.
        if (velocity @ remaining <= 0. or
                miss @ remaining <= .8*np.linalg.norm(remaining)*np.linalg.norm(miss)):
            return action
        # Linearize at the middle of this update, never at future telemetry.
        dt = .01*(k-stamp+1)
        q = s.q[0, i::4].astype(float)+np.clip(dt*s.dq[0, i::4], -.15, .15)
        world = s.rot[0].inv()*Rotation.from_rotvec(dt*s.omega[0])
        j = world.as_matrix() @ jacobian(q, i)
        delta = horizontal(j, miss)
        if not delta.any() or remaining @ (j[:2] @ delta) <= 0.:
            return action
        self.sent = True
        action[i::4] = delta
        self.records.append(np.r_[k, stamp, i, t, duration, gap, force, old[2],
                                  swing.target, miss, j @ delta, delta])
        return action


class ApproachProbe(ContextPolicy):
    """Expose the same frozen actor with and without the flight correction."""

    def __init__(self, case):
        spec = case["robust"]
        if (case.get("split") != "development" or not case.get("boot")
                or not case.get("guarded_landing") or not case.get("command_history")
                or "ablate" in case or "train_block" in case or "evidence" in case
                or spec.get("mode") != "context" or set(spec) != {"mode", "path", "sha256"}
                or type(case["approach_probe"]) is not bool):
            raise ValueError("Expected an open deterministic development probe")
        super().__init__(spec)
        self.approach = Approach()
        self.active = case["approach_probe"]
        self.swing = None
        self.original = []

    def landing(self, brake):
        self.swing = Swing.last(brake)

    def step(self, k, s, u, phase, reference):
        base = super().step(k, s, u, phase, reference)
        delta = self.approach.step(k, s, u, phase, self.clocks[-1], self.swing)
        self.swing = None
        if base is None:
            return None
        self.original.append(base.copy())
        return base+delta if self.active and delta.any() else base

    def export(self):
        log = np.asarray(self.approach.records).reshape(-1, len(Approach.columns))
        return dict(**super().export(), approach_log=log,
                    approach_base=np.asarray(self.original).reshape(-1, 12))
