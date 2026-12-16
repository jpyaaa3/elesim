"""The wrap-grasp button's summary line.

Drawing needs an imgui context, so what is checked is the part an operator
actually reads: whether one attempt succeeded, got as far as requesting a lift,
or never did -- and that a failed attempt reads as a failure rather than a
crash.
"""

from __future__ import annotations

from elesim_pilot.pick.wrap import WrapGraspOutcome, wrap_summary


def test_a_completed_lift_never_claims_the_object_is_held():
    """Nothing off the robot can check retention, so nothing may imply it."""
    got = wrap_summary(WrapGraspOutcome(steps=9, reason="lift", lift_requested=True,
                           lift_completed=True, lift_roll_rad=1.5708))
    assert "success" not in got.lower()
    assert "retention unverified" in got
    assert "90°" in got                      # the roll it actually unwound


def test_a_lift_that_unwound_nothing_says_so_in_the_angle():
    got = wrap_summary(WrapGraspOutcome(steps=2, reason="lift", lift_requested=True,
                           lift_completed=True, lift_roll_rad=0.0))
    assert "roll 0°" in got


def test_a_requested_lift_that_did_not_hold_says_so():
    got = wrap_summary(WrapGraspOutcome(steps=12, reason="lift aborted", lift_requested=True))
    assert "Lift aborted" in got and "12" in got and "lift aborted" in got


def test_never_reaching_a_lift_is_reported_with_the_reason():
    got = wrap_summary(WrapGraspOutcome(steps=28, reason="step budget exhausted"))
    assert "Incomplete" in got and "step budget exhausted" in got


def test_a_waypoint_the_arm_could_not_reach_shows_its_reason():
    got = wrap_summary(WrapGraspOutcome(steps=3, reason="waypoint was not reached"))
    assert "waypoint was not reached" in got


def test_no_outcome_is_not_an_exception():
    assert wrap_summary(None) == "No result"
