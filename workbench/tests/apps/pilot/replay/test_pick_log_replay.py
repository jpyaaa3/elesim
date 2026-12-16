from __future__ import annotations

from pathlib import Path

from .pick_replay import analyze_pick_log


FIXTURES = Path(__file__).with_name("fixtures")


def test_problematic_recording_reproduces_the_observed_failure_chain() -> None:
    report = analyze_pick_log((FIXTURES / "problematic_grasp.txt").read_text(encoding="utf-8"))

    assert report.perception_samples == 2
    assert report.control_samples == 3
    assert report.max_world_jump_m > 0.08
    assert report.measured_motion_stalls >= 1
    assert report.blind_handoff_remain_m == 0.098
    assert report.max_blind_look_error_deg == 19.8
    assert report.outcome == "aborted"
    assert [(issue.code, issue.line_number) for issue in report.issues] == [
        ("world_pose_jump", 2),
        ("measured_motion_stall", 3),
        ("blind_handoff_long", 7),
        ("blind_direction_error", 7),
        ("grasp_aborted", 9),
    ]


def test_healthy_recording_has_no_diagnostics() -> None:
    report = analyze_pick_log((FIXTURES / "healthy_grasp.txt").read_text(encoding="utf-8"))

    assert report.perception_samples == report.control_samples == 2
    assert report.blind_handoff_remain_m == 0.005
    assert report.max_blind_look_error_deg == 3.0
    assert report.outcome == "completed"
    assert report.issue_codes == frozenset()
    assert report.max_world_jump_m < 0.002
    assert report.measured_motion_stalls == 0


def test_guided_waypoint_direction_error_is_not_a_blind_approach_error() -> None:
    report = analyze_pick_log("[Grasp] grasp waypoint 1 | travel=10.0mm look_err=20.0deg (tol 12.0deg)")
    assert report.max_blind_look_error_deg is None
    assert "blind_direction_error" not in report.issue_codes
