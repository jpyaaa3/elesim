"""An exploratory braking marker must never rewrite the acceptance score."""
import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_brake as b


def _restart():
    c = dict(key="SE", cmd=[.8, 0., -.8], gen2_restart="stand", n=500, tail=300,
             switch=[[150, [0., 0., 0.]], [370, [-.8, 0., -.8]]])
    r = np.zeros((801, 59))
    r[:, 56:59] = b.m.commanded(c, 800)
    r[:, 10:14] = 40.
    return c, r


def test_stop_uses_previous_actual_command_not_scene_label():
    case, r = _restart()
    r[174:195, 12:14] = 5.
    r[175, 4] = -16.
    phases = np.full(800, "decel")
    pause, = b.releases(case, r[:230], phases[:229], "body_envelope")
    assert pause["prior"] == "WE" and pause["kind"] == "pause"
    assert pause["first_low_rear"] == 24 and pause["first_tilt_over_15"] == 25
    assert pause["low_rear_24"] is True and pause["longest_low_rear_ticks"] == 21
    assert pause["stopped_by_guard"]
    p, stop = b.releases(case, r[:522], phases[:521], "body_envelope")
    assert not p["stopped_by_guard"] and stop["stopped_by_guard"]
    assert stop["prior"] == "SE" and stop["low_rear_24"] is None
    counts = b._counts({"case": {"stops": [p, stop]}})
    assert counts["S"]["fault"]["unobserved_24"] == 1
    assert counts["W"]["no_fault"]["low_rear_24"] == 1


def test_only_even_choices_inside_burst_count():
    idx = np.full((50, 7), -1, dtype=int)
    idx[5:11, 2] = 0
    opts = np.array([[10., 2., .4]])
    motor = dict(active=np.ones(100, dtype=bool), clipped=np.zeros(100, dtype=bool),
                 peak_nm=np.full(100, .11))
    sample = b._burst(idx, opts, motor, 11, 21)
    assert sample["channels"]["translate"]["decisions"] == 5
    assert sample["channels"]["translate"]["first"] == 12
    assert sample["torque_changed_ticks"] == 10
    idx[6, 2] = 1
    with pytest.raises(ValueError, match="actor event"):
        b._burst(idx, opts, motor, 11, 21)


def test_saturated_proposal_is_not_effective_torque():
    r, w, t = np.zeros((3, 59)), np.zeros((2, 19)), np.zeros((2, 50))
    t[0, 26:38] = 1.5
    t[:, 38:] = t[:, 26:38]+.005
    w[0, 7:] = 23.5
    w[1, 7:] = .1
    motor = b._motor({}, r, w, t)
    assert motor["active"].tolist() == [False, True]
    assert motor["clipped"].tolist() == [True, False]
    assert motor["peak_nm"].tolist() == pytest.approx([0., .1])


def test_public_only_before_access(tmp_path):
    with pytest.raises(ValueError, match="distinct public cohorts"):
        b.report(tmp_path, ["closed"])
