from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import slam_vent_clearance as vent


DATA = Path(__file__).resolve().parents[4] / "payload/data"


def test_enclosure_requires_containment_and_all_other_boxes_are_solid():
    room = [[-2, -2, -2], [2, 2, 2]]
    solid = [[0, 0, 0], [1, 1, 1]]
    parts = np.array([[[-.5, -.5, 0], [-.4, -.3, .3]],
                      [[.1, .1, .1], [.2, .2, .2]],
                      [[1.9, 0, 0], [2.1, .5, .5]]])
    gaps = vent._external(parts, np.array([room, solid]))
    np.testing.assert_allclose(gaps[:, 0], [1.5, 1.8, -.1])
    np.testing.assert_allclose(gaps[:, 1], [.5, 0., .9])


def test_sampled_clearance_is_insufficient_if_inter_sample_travel_is_larger():
    result = vent._minimum(np.array([[[.01]], [[.01]]]), np.array([0., .2]),
                           ["camera"], ["floor"], np.array([.15]))
    assert result["sampled_min_m"] == .01
    assert result["lower_bound_m"] == pytest.approx(-.005)
    assert not result["separated"]


@pytest.mark.parametrize("straight", [False, True])
def test_shipped_vent_path_envelopes_both_claws_and_camera(straight):
    result = vent.check(DATA, hz=48, straight=straight)
    assert result["samples"] == 241 and result["separated"]
    assert result["profile"] == ("straight" if straight else "survey")
    assert result["max_lens_fk_error_m"] < 3e-6
    assert len(result["links"]) == 17
    for link in ("gripper_claw_left", "gripper_claw_right", "camera"):
        row = result["links"][link]
        assert row["initial_front_past_mouth_m"] < 0 < row["max_front_past_mouth_m"]
        assert row["lower_bound_m"] > 0
    assert result["claw_travel_m"] == .02
    assert result["camera_to_arm"]["link"] == "gripper_base"
    if straight:
        assert result["links"]["camera"]["max_front_past_mouth_m"] == pytest.approx(.071271)
        assert result["links"]["gripper_claw_left"]["initial_front_past_mouth_m"] == pytest.approx(-.005)
        assert result["joint_speed_upper_m_rad_s"][1:] == [0., 0., 0.]
