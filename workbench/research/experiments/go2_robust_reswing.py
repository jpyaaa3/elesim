"""A mirrored, horizontal correction to a rear foot already in flight.

Offline research only. Every gate uses delivered samples. A delayed contact
estimate cannot guarantee the foot will stay clear during the servo hold.
"""
from math import acos, atan2, cos, hypot, sin, sqrt

import numpy as np


def _horizontal(q, roll, side, speed, previous):
    """Solve the bent-knee branch in left-leg coordinates, preserving height.

    A displacement along the yaw frame's y axis is (0, cos(r), -sin(r))
    in body axes. Shorten the translation before IK to respect the servo
    limits without independently clipping joints and adding a lift.
    """
    hip, thigh, calf = q
    hip *= side
    roll *= side
    depth = .213 * (cos(thigh) + cos(thigh + calf))
    if depth <= 0 or not -np.pi < calf < 0:
        return np.zeros(3)
    x = -.213 * (sin(thigh) + sin(thigh + calf))
    y = .0955 * cos(hip) + depth * sin(hip)
    z = .0955 * sin(hip) - depth * cos(hip)
    step = .01 * min(.35, speed)
    for _ in range(5):
        y1, z1 = y + step * cos(roll), z - step * sin(roll)
        d2 = y1*y1 + z1*z1 - .0955**2
        if d2 > 0 and x*x + d2 < .426**2:
            d = sqrt(d2)
            flex = acos(min(1., hypot(x, d) / .426))
            delta = np.array([
                side * (atan2(y1, -z1) - atan2(.0955, d) - hip),
                atan2(-x, d) + flex - thigh,
                -2 * flex - calf,
            ])
            if max(abs(delta).max(), abs(delta - previous).max()) <= .01:
                return delta
        step *= .8
    return np.zeros(3)


class Reswing:
    """Call once per 100 Hz tick. Outputs are held on odd ticks, joint-major."""

    columns = ("tick", "load_stamp", "side", "leg", "synchronized", "unloaded",
               "diagonal", "gap_m", "moving_out", "eligible", "updates",
               "max_rad", "loaded_on_hold")

    def __init__(self):
        self.log = []
        self.delta = np.zeros(12)
        self.last_clock = None
        self.last_load = None
        self.side = self.speed = 0
        self.release = self.previous = None
        self.updates = 0
        self.finished = False

    def step(self, k, sample, command, phase, stamp):
        """Stamp is (joint, load, arm, IMU), or one common capture tick."""
        clock = np.asarray(stamp)
        if clock.ndim == 0:
            clock = np.repeat(clock, 4)
        if (k != len(self.log) or clock.shape != (4,) or clock.dtype.kind not in "iu"
                or np.any(clock < max(0, k - 2)) or np.any(clock > k)
                or (self.last_clock is not None and np.any(clock < self.last_clock))):
            raise ValueError("Invalid reswing clock")
        cmd = np.asarray(command, dtype=float)
        loads, feet, q, rpy = (np.asarray(f[0], dtype=float)
                               for f in (sample.loads, sample.feet, sample.q, sample.rpy))
        if (cmd.shape != (3,) or loads.shape != (4,) or feet.shape != (4, 3)
                or q.shape != (12,) or rpy.shape != (3,) or (loads < 0).any()
                or not all(np.isfinite(f).all() for f in (cmd, loads, feet, q, rpy))):
            raise ValueError("Invalid reswing input")
        t = int(clock[1])
        fresh = self.last_clock is None or t != self.last_clock[1]
        if not fresh and not np.array_equal(loads, self.last_load):
            raise ValueError("Different loads at one capture time")
        self.last_clock, self.last_load = clock.copy(), loads.copy()
        sync = clock[0] == t == clock[3]
        if phase != "decel" or cmd.any():
            lateral = phase == "walk" and cmd[0] == 0 and cmd[1]*cmd[2] > 0
            self.side = int(np.sign(cmd[1])) if lateral else 0
            self.speed = abs(cmd[1])
            self.release = self.previous = None
            self.updates = 0
            self.finished = False
        elif self.side and self.release is None:
            self.release = k

        # A loaded foot is never designated for liftoff. Require consecutive
        # captures after the stop request and evidence of existing swing.
        leg, gap = -1, 0.
        empty = supported = moving = ready = False
        if self.release is not None and k - self.release < 12:
            a, b, leg = (0, 3, 2) if self.side > 0 else (1, 2, 3)
            empty = loads[leg] <= 1.e-6
            supported = min(loads[a], loads[b]) > 5 and loads[a]+loads[b] >= .65*loads.sum()
            gap = feet[leg, 2] - max(feet[a, 2], feet[b, 2])
            if sync and fresh and t >= self.release and empty and supported:
                if self.previous is not None:
                    old, old_gap, xy = self.previous
                    dx, dy = feet[leg, :2] - xy
                    moving = self.side * (cos(rpy[2])*dy - sin(rpy[2])*dx) > 0
                    ready = t == old + 1 and moving and gap > max(.002, old_gap)
                self.previous = t, gap, feet[leg, :2].copy()
            elif fresh or not sync:
                self.previous = None
        if self.updates and (not empty or not supported or not sync):
            self.finished = True
        if k % 2 == 0:
            delta = np.zeros(12)
            if ready and not self.finished and self.updates < 2:
                sl = slice(leg, None, 4)
                delta[sl] = _horizontal(q[sl], rpy[0], self.side, self.speed, self.delta[sl])
            if delta.any():
                self.updates += 1
            elif self.updates:
                self.finished = True
            self.delta = delta
        loaded_hold = k % 2 and any(loads[i] > 1.e-6 and self.delta[i::4].any()
                                    for i in (2, 3))
        self.log.append((k, t, self.side, leg, sync, empty, supported, gap, moving,
                         ready, self.updates, abs(self.delta).max(), loaded_hold))
        return self.delta.copy()

    def export(self):
        return dict(reswing_columns=np.asarray(self.columns),
                    reswing_log=np.asarray(self.log, dtype=float).reshape(-1, len(self.columns)))
