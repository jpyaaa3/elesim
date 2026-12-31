"""Validate camera-free recording inputs and synthetic vent camera conventions."""
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation
from workbench.research.experiments.slam.vent_ablation import without_wrist
from workbench.tests.system import render_slam_story as story


def test_ablation_preserves_original_scan_and_removes_the_camera():
    points = np.array([[.3, -.2, .1]])
    original = Observation(1, 10., np.zeros(4), np.ones((2, 2, 3)), np.eye(3),
                           np.ones((2, 2)), lidar=points, image_seq=1, image_stamp=10.)
    blind = without_wrist(original)
    assert blind.lidar is points
    assert original.image_seq == 1 and original.bgr is not None
    for key in ("q", "K", "bgr", "image_seq", "image_stamp", "depth_m", "joint_samples"):
        assert getattr(blind, key) is None
    with pytest.raises(ValueError):
        without_wrist(SimpleNamespace(lidar=None))


def test_same_camera_tracks_for_blind_and_inspection_passes():
    track = np.linspace(0., 5., 21), np.linspace(0., .13, 21), np.array([.76127, -.04332, .46794])
    def eye(scene):
        return [r for r in story._shots(scene, track, False) if r[0] != "wide"]

    left, right = eye("laser"), eye("fusion")
    assert len(left) == 8*story.FPS
    assert left[0][2] is None
    assert left[-1][2] == .13
    assert left[-1][3][0] == pytest.approx(.89127)
    for a, b in zip(left, right, strict=True):
        assert a[:3] == b[:3]
        np.testing.assert_array_equal(a[3], b[3])


def test_project_only_observed_points_on_visible_map_surface():
    z = np.ones((120, 160))
    mask = z.astype(bool)
    points = np.array([[0., 0., -1.], [0., 0., 1.], [0., 0., -2.], [2., 0., -1.]])
    np.testing.assert_array_equal(story._visible_points(np.eye(4), z, points, mask), [[80, 60]])
    mask[60, 80] = False
    assert not len(story._visible_points(np.eye(4), z, points, mask))
