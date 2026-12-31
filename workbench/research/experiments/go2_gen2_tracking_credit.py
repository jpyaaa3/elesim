"""Attribute each completed speed window to the motor step that closed it.

The schedule is for reward computation after acquisition. No future command,
window boundary or friction value is passed to the motor policy.
"""
from dataclasses import dataclass

import numpy as np

if __package__:
    from .go2_compound_matrix import velocity
    from .go2_robust_reward import tracking_terms
else:
    from go2_compound_matrix import velocity
    from go2_robust_reward import tracking_terms


@dataclass(frozen=True)
class Measurement:
    tick: int | None
    reward: float
    passed: bool
    active_cost: float


@dataclass(frozen=True)
class Tracking:
    release: int
    commands: tuple
    peak: bool

    @classmethod
    def for_case(cls, case, *, peak=True):
        end = case["n"]
        first = case.get("cmd", velocity(case["key"]))
        events = [(0, first), *case.get("switch", ())]
        if (type(end) is not int or type(peak) is not bool or len(events) > 2
                or "windows" in case or (len(events) == 1 and end < 350)):
            raise ValueError("unsupported tracking schedule")
        previous, last = -50, None
        commands = []
        for start, value in events:
            u = np.asarray(value, dtype=float)
            if (type(start) is not int or start-previous < 50 or end-start < 50
                    or u.shape != (3,) or not np.isfinite(u).all() or not u.any()
                    or np.array_equal(u, last)):
                raise ValueError("invalid motion interval")
            commands.append((start, tuple(u.tolist())))
            previous, last = start, u
        return cls(end, tuple(commands), peak)

    def verify(self, rows):
        expected = np.zeros((len(rows), 3))
        for start, command in self.commands:
            expected[start:self.release] = command
        if not np.array_equal(rows[:, 56:59], expected):
            raise ValueError("changed physical command schedule")

    def payments(self, a, b, speeds, rules):
        return (self.observe(a, b, speeds, rules),)

    def tilt_ok(self, rows, rules):
        return abs(rows[1:, 4:6]).max() <= rules.tilt

    @property
    def boundaries(self):
        """First decisions that can no longer affect each finished interval."""
        first = 350 if len(self.commands) == 1 else self.commands[1][0]
        return (first, self.release)

    def observe(self, a, b, speeds, rules):
        commands = dict(self.commands)
        end = next((k for k in commands if k > a), self.release)
        if a not in commands or not a < b <= min(len(speeds), end):
            raise ValueError("unexpected tracking interval")
        left, right = (150, self.boundaries[0]) if len(commands) == 1 else (end-50, end)
        if b < right:
            # A fall or a time limit cannot move a measurement window.
            return Measurement(None, 0., False, 0.)
        active, leak, passed = tracking_terms(np.asarray(commands[a]), speeds[left:right],
                                              rules, peak=self.peak)
        value = 2. - (active + leak) + (1.5 if passed else -1.5)
        return Measurement(right-1, float(value), bool(passed), float(active))
