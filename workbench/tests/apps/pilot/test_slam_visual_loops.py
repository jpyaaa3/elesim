"""Both directions contribute to visual revisits, without relaxing any veto."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.geometry import inverse
from elesim_pilot.slam.graph import Edge, optimize_poses_with_loops
from elesim_pilot.slam.tracker import Tracker


def _motion(x, yaw=0.):
    pose = np.eye(4)
    pose[0, 3] = x
    pose[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    return pose


def _match(mode, forward, second, prior=None):
    tracker = Tracker(SimpleNamespace(digest="v"), dict(calibration="v", T_BL=np.eye(4),
                                                        baseline_m=.063), mode)
    tracker._align = lambda a, b, guess: forward if a == "first" else inverse(second)
    return tracker._match_revisit("second", 15, [(0, "first", np.eye(4) if prior is None else prior)])


@pytest.mark.parametrize("mode", ("rgbd", "stereo"))
def test_visual_loop_transforms_reverse_fit_into_first_frame_before_averaging(mode):
    first, second = _motion(.12, 179.6), _motion(.112, -179.6)
    observation = _match(mode, first, second, first)
    np.testing.assert_allclose(observation.delta, _motion(.116, 180.), atol=1e-12)
    assert 0. < observation.residual_weight < 1.
    assert observation.loop
    assert _match(mode, first, first, first).residual_weight == 1.


def test_reverse_veto_and_prior_veto_precede_fusion():
    assert _match("rgbd", _motion(.01), _motion(.046)) is None
    assert _match("rgbd", _motion(.25), _motion(.22)) is None
    assert _match("rgbd", _motion(.23), _motion(.259)) is None
    assert _match("rgbd", _motion(.01), _motion(.01, 1.5)) is None


def test_lidar_revisit_still_uses_forward_icp():
    edge = _match("lidar", _motion(.02), _motion(.04))
    np.testing.assert_array_equal(edge.delta, _motion(.02))
    assert edge.residual_weight == 1.


def test_disagreement_cannot_loosen_graph_admission_or_increase_influence():
    poses = np.stack([np.eye(4)]*3)
    odometry = [Edge(i, i+1, np.eye(4)) for i in range(2)]
    loop = Edge(0, 2, _motion(.015), loop=True)
    strong, _ = optimize_poses_with_loops(poses, [*odometry, loop])
    weak, accepted = optimize_poses_with_loops(poses, [*odometry, replace(loop, residual_weight=.2)])
    assert accepted == [(0, 2)]
    assert 0. < weak[-1, 0, 3] < strong[-1, 0, 3]
    bad = replace(loop, delta=_motion(.32), residual_weight=.2)
    result, accepted = optimize_poses_with_loops(poses, [*odometry, bad])
    assert accepted == []
    np.testing.assert_array_equal(result, poses)


@pytest.mark.parametrize("weight", [0., -1., 2., True, np.nan, np.inf, "1"])
def test_invalid_visual_weights_are_rejected(weight):
    with pytest.raises(ValueError, match="residual weight"):
        Edge(0, 2, np.eye(4), loop=True, residual_weight=weight)
    with pytest.raises(ValueError, match="residual weight"):
        Edge(0, 1, np.eye(4), residual_weight=.6)
