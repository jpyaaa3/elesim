"""Offline motion credit for a verified stage-four impulse. No actor inputs."""
from dataclasses import dataclass

import numpy as np

if __package__:
    from .go2_gen2_impact import parse_plan
    from .go2_gen2_tracking_credit import Measurement, Tracking
    from .go2_robust_reward import tracking_terms
else:
    from go2_gen2_impact import parse_plan
    from go2_gen2_tracking_credit import Measurement, Tracking
    from go2_robust_reward import tracking_terms


GROUPS = ("isolated", "transfer", "brake", "arm", "retain", "edge")
FIRST_PARENT = 15


def verify_arm_window(case, clock):
    """Reject idle or clipped stage-four training sweeps before simulation."""
    if __package__:
        from .go2_gen2_grip_sweep import SPEED, ACCEL, HOME
        from .go2_gen2_physics import trajectory
    else:
        from go2_gen2_grip_sweep import SPEED, ACCEL, HOME
        from go2_gen2_physics import trajectory
    probe = case["gen2_probe"]
    q = trajectory(case)
    a, b = clock.onset, clock.deadline-50
    active = np.ptp(q, axis=0) > 0
    velocities = np.diff(np.vstack([q[0], q, q[-1]]), axis=0)*100.
    rates = (abs(velocities)/SPEED)[:, active]
    gaps = np.asarray(probe["body_floor_min_mm"])
    if (not active.any() or not np.array_equal(q[0], HOME) or not np.array_equal(q, q[::-1])
            or not 1 <= a < b <= clock.release < len(q)-1 < clock.release+200
            or not np.all((q[:, 0] >= -.13) & (q[:, 0] <= 0))
            or np.any(abs(q[:, 1:]) > np.deg2rad([90., 36., 36.]))
            or np.any(rates > .8) or np.any(abs(np.diff(velocities, axis=0))*100. > ACCEL)
            or np.any(rates[a:b] == 0) or rates[a:b].min(axis=1).mean() < .20
            or np.any(rates[clock.release:clock.release+2] == 0)
            or gaps.shape != (2,) or not np.isfinite(gaps).all() or gaps.min() <= 20.
            or not all(probe[k]["accepted"] is True for k in ("legacy_segment","sim_samples","pilot_tickwise"))
            or probe["pulse_tick"] is not None or probe["trace_substeps"] is not False):
        raise ValueError("invalid moving impact window")


@dataclass(frozen=True)
class ImpactCredit:
    motion: Tracking
    onset: int
    deadline: int
    windows: tuple

    @classmethod
    def from_readback(cls, case, observed):
        """Require timing from force verification, never use measured tilt to move a window."""
        clock = cls.planned(case)
        if observed != (clock.onset, clock.deadline):
            raise ValueError("mismatched stage-four force readback")
        return clock

    @classmethod
    def planned(cls, case):
        """Precommit timing even for a trajectory ending before its first force."""
        motion = Tracking.for_case(case)
        profile = case["gen2_impacts"]
        events, scheduled = parse_plan(profile, motion.release + case["tail"])
        start, end = events[0].start, scheduled[0][1]
        if (profile["stage"] != 4 or case["tail"] != 300
                or not profile["trace_substeps"]):
            raise ValueError("missing or mismatched stage-four force readback")
        windows = set()
        # Independently intersect each required speed window with the unmasked ticks.
        for (a, _), b in zip(motion.commands, motion.boundaries):
            left = 150 if len(motion.commands) == 1 else b-50
            parts = [(left, min(start, b)), (max(end, left), b)]
            valid = [(lo, hi) for lo, hi in parts if hi-lo >= 50]
            if not valid:
                raise ValueError("impact masks a required tracking window")
            windows.update(valid)
        for (a, _), b in zip(motion.commands, [t for t, _ in motion.commands[1:]] + [motion.release]):
            if a <= end and end+50 <= b:
                windows.add((end, end+50))
        return cls(motion, start, end, tuple(sorted(windows, key=lambda w: (w[1], w[0]))))

    @property
    def release(self):
        return self.motion.release

    @property
    def boundaries(self):
        return tuple(sorted({right for _, right in self.windows} | {self.release}))

    def verify(self, rows):
        self.motion.verify(rows)

    def tilt_ok(self, rows, rules):
        if rules.name != "random":
            raise ValueError("impact requires random criteria")
        limits = np.full(len(rows), rules.tilt)
        limits[self.onset+1:self.deadline] = 20
        return bool((abs(rows[:, 4:6]).max(1) <= limits).all())

    def payments(self, a, b, speeds, rules):
        commands = dict(self.motion.commands)
        end = next((k for k in commands if k > a), self.release)
        if a not in commands or not a < b <= min(len(speeds), end) or rules.name != "random":
            raise ValueError("invalid impact tracking interval")
        windows = [(lo, hi) for lo, hi in self.windows if a <= lo < hi <= end]
        if not windows:
            raise ValueError("missing tracking window")
        # Total possible credit is unchanged even when recovery splits a window.
        payments = []
        for lo, hi in windows:
            if hi > b:
                payments.append(Measurement(None, 0., False, 0.))
                continue
            cost, leak, passed = tracking_terms(np.asarray(commands[a]), speeds[lo:hi], rules, peak=True)
            value = (2. - cost - leak + (1.5 if passed else -1.5)) / len(windows)
            payments.append(Measurement(hi-1, float(value), bool(passed), float(cost)))
        return tuple(payments)
