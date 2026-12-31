"""Measured four-axis exposure for the stage-three gripper training branch.

Use the expanded training row with the bound actor and budget for this trial.
Report motion on the available physical prefix even when the robot stopped or
the training budget ran out. Walking and policy credit are separate checks.
"""
import numpy as np

from .go2_gen2_arm_coverage import AXES, LIMITS, _total
from .go2_gen2_grip_sweep import _observe
from .go2_robust_acceptance_registry import require
from ..experiments.go2_gen2_carry import commanded_path
from ..experiments.go2_gen2_grip_sweep import envelope


def _window(demand, following, start, end):
    active = demand[start:end]
    seen = following[start:end]
    return dict(command_ticks=active.sum(axis=0).tolist(),
                following_ticks=seen.sum(axis=0).tolist(),
                all_commanded=int(active.all(axis=1).sum()),
                all_following=int(seen.all(axis=1).sum()))


def _crossing(active, release):
    # Index k is the change between post-step encoders k-1 and k. The first
    # step with a zero drive request is k == release, including that change.
    together = active.all(axis=1)
    before = 0
    if len(together) >= release:
        before = int(np.logical_and.accumulate(together[:release][::-1]).sum())
    after = int(np.logical_and.accumulate(together[release:]).sum())
    return dict(before_ticks=before, after_ticks=after, continuous=bool(before and after))


def _exposure(z, ticks, release, start, half):
    if ticks:
        target = _total(np.repeat(z["arm_target"], [1, 1, 5, 5], axis=1))
        positions = z["arm_measured"]
        measured = _total(positions)
        lo, hi = np.asarray(LIMITS).T
        outside = (measured < lo) | (measured > hi)
        # A bend total can mask one hinge crossing its own travel limit.
        outside[:, 2:] |= (abs(positions[:, 2:]).reshape(ticks, 2, 5) > np.deg2rad(36.)).any(axis=2)
        # Use post-step positions before the next prescribed pose reset.
        # Their differences express signed travel, not instantaneous velocity.
        delta = np.diff(target, axis=0, prepend=target[:1])
        demand = delta != 0.
        following = delta * np.diff(measured, axis=0, prepend=measured[:1]) > 0.
    else:
        outside = demand = following = np.zeros((0, 4), dtype=bool)
    turn = start + half
    return dict(axis_order=list(AXES), release=release, release_observed=ticks > release,
                outside_limits_ticks=outside.sum(axis=0).tolist(),
                outward=_window(demand, following, start+1, turn+1),
                returning=_window(demand, following, turn+1, turn+half+1),
                drive=_window(demand, following, 0, release),
                braking_tail=_window(demand, following, release, ticks),
                commanded_crossing=_crossing(demand, release),
                measured_crossing=_crossing(following, release))


def analyze(case, z):
    """Verify a registered G trajectory and distinguish exposure from completion."""
    require(case.get("split") == "train" and case.get("credit_version") == 3
            and case.get("gen2_stage_three") is True and case.get("gen2_grip_sweep") is True
            and "train_block" in case and "training_limit" in case
            and case.get("dynamic") is True and case.get("gen2_dynamic_support") == "carriage",
            "expected a stage-three gripper training row")
    return _record(case, z, commanded_path(case))


def _record(case, z, path):
    """Measure a checked command path. A planned overlap alone gives no credit."""
    release = case["n"]
    half = case["gen2_probe"]["half_ticks"]
    start = case.get("gen2_brake_sweep", {}).get("start", 0)
    first = case.get("settle", 180) + 1 + start
    limits = envelope(path[first:first+2*half+1])
    expected = start + 2*half >= release
    require(expected == ("gen2_brake_sweep" in case)
            and (not expected or start+half < release < start+2*half),
            "different gripper return timing")

    # Reuse the mass, collision, effort, clock and encoder comparisons on
    # complete and interrupted runs. The caller still checks training receipts.
    observation, ground = _observe(case, z, path)
    ticks = ground["ticks"]
    motion = _exposure(z, ticks, release, start, half)
    crossed = motion["measured_crossing"]["continuous"]
    seen = bool(motion["outward"]["all_following"] and motion["returning"]["all_following"])
    delivered = (observation["bounded"] and seen and (not expected or crossed)
                 and not any(motion["outside_limits_ticks"]))
    return dict(observation, ground=ground, exposure=motion, overlap_planned=expected,
                speed_fraction=limits["speed_fraction"], peak_accel=limits["peak_accel"],
                delivered=bool(delivered), budget_cut=not ground["fault"] and not ground["complete"])
