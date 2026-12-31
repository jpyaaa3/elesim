"""Diagnostic attribution must neither move a gate nor relabel an early stop."""
import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_public_failures as d


def test_ideal_constant_twist_includes_stopped_yaw():
    c = dict(key="WQ", n=302, switch=[[100, [0., 0., 0.]], [202, [.8, 0., .8]]])
    initial = np.zeros(59)
    initial[44] = .25
    xy, feet = d._projection(c, initial)
    assert len(xy) == 200
    assert xy[100] == pytest.approx([np.sin(.8), 1.-np.cos(.8)])
    assert feet[100, 0]-xy[100] == pytest.approx(.25*np.array([np.cos(.8), np.sin(.8)]))


def test_crossing_by_unloaded_swing_is_not_exposure():
    c = dict(key="W", n=4, gen2_surface=dict(normal=[1., 0.], offset_m=.2, before=.65, after=.9))
    r = np.zeros((6, 59))
    r[:4, 56] = .8
    r[1:, 10:14] = 50.
    r[2, 44] = .25
    r[3, 10] = 0.
    material = np.full((5, 4), .65)
    material[2, 0] = .9
    info = d.floor(c, dict(rows=r, gen2_material=material))
    assert info["all_active_peak_mm"] == pytest.approx(50.)
    assert info["loaded_peak_mm"] == pytest.approx(-200.)
    assert info["after_steps"] == 0
    material[2, 0] = .65
    with pytest.raises(ValueError, match="foot material"):
        d.floor(c, dict(rows=r, gen2_material=material))


def test_positive_final_velocity_can_still_mean_negative_distance():
    r = np.zeros((89, 59))
    r[:20, 56] = .8
    r[20:, 56] = -.8
    r[1:, 1] = np.cumsum(np.r_[np.full(40, .008), np.full(48, -.008)])
    edge = dict(start=20, end=48, responses={"vx": dict(response_ms=140, sign5_start_ms=200)},
                recovered=True)
    p = d.pulse(r, edge)
    assert p["signed_mm"] == pytest.approx(-96.)
    assert p["opposite_mm"] == pytest.approx(160.)
    assert p["aligned_mm"] == pytest.approx(64.)
    assert p["nonpositive_intervals_relative_to_following_switch"] == [-10, -9]


def test_encoder_and_contact_follow_motor_write():
    z = dict(arm_target=np.zeros((8, 4)), arm_measured=np.zeros((8, 12)),
             links=np.array(["base", "node1"]), domain_contacts=np.array([[3, 1, 2]]))
    z["arm_measured"][5, 0] = .002
    case = dict(gen2_probe=dict(q=[[0.]*4]*8))
    report = d.arm(case, z, dict(ticks=8, stop=dict(first_excess_tick=3)))
    assert report["prior_tilt"] and report["contact"] == 4 and report["tracking_violation"] == 6
    assert report["contact_pairs"] == [["base", "node1"]]


def test_scene_indices_include_floor_before_robot():
    names = ["base"] + [f"link{i}" for i in range(1, 31)]
    names[3], names[29] = "FL_hip", "plate"
    z = dict(arm_target=np.zeros((2, 4)), arm_measured=np.zeros((2, 12)),
             links=np.array(names), domain_contacts=np.array([[0, 4, 30], [1, 0, 30]]))
    case = dict(gen2_probe=dict(q=[[0.]*4]*2))
    score = dict(ticks=2, stop=dict(first_excess_tick=None))
    assert d.arm(case, z, score)["contact_pairs"] == [["floor", "plate"], ["FL_hip", "plate"]]
    z["domain_contacts"][0, 1] = -1
    with pytest.raises(ValueError, match="invalid scene contact index"):
        d.arm(case, z, score)


def test_diagnostic_grouping_preserves_overlapping_failures():
    row = dict(fault="body_envelope", stand=False, observed=False, command=False, balance=False)
    original = row.copy()
    assert d._group(row) == "guard" and row == original
    assert d._group(dict(row, fault="", balance=True)) == "stand"
    assert d._group(dict(row, fault="", balance=True, stand=True)) == "observed"
