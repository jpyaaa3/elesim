"""Physics target and visual replica share authored world poses."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from elesim_sim.simulation.arm_projection import ArmProjection
from elesim_sim.vision.sim_camera.async_worker import (
    CameraStateSnapshot, _apply_snapshot, _CameraSnapshotCache,
)
from elesim_sim.vision.sim_camera.pose_dispatch import MeasuredFrame
from elesim_sim.vision.sim_camera.scene_snapshot import SceneCameraSnapshots


def _scene(*, fixed=False):
    scene = SceneCameraSnapshots()
    scene._camera_pose_reader = scene.mover = None
    scene._render_mock_snapshot = {}
    scene._camera_visual_state = Mock(return_value=(None,) * 6)
    scene._camera_metadata = lambda mock, arm_q, sim_time, wall, **geometry: CameraStateSnapshot(
        1, 4, sim_time, arm_q=arm_q, capture_time_s=wall, **geometry, target_position=(1., 2., .5))
    scene.sim_target_entity = SimpleNamespace(
        base_link=SimpleNamespace(is_fixed=fixed),
        get_pos=Mock(return_value=np.array([.75, .05, .14])),
        get_quat=Mock(return_value=np.array([.5, .5, -.5, .5])),
    )
    return scene


def test_moving_target_follows_physics_on_camera_only_and_shared_deadlines():
    scene = _scene()
    target = scene.sim_target_entity
    first = scene._capture_lidar_pose(.04, moving_target=True)
    target.get_pos.return_value[2] = .12
    target.get_quat.return_value[:] = [.5, -.5, .5, .5]
    next_frame = scene._capture_camera_pose(arm_q=None, sim_time_s=.05, mock_snapshot={})
    assert first.target_position == (.75, .05, .14)
    assert first.target_quat_wxyz == (.5, .5, -.5, .5)
    assert next_frame.target_position == (.75, .05, .12)
    assert next_frame.target_quat_wxyz == (.5, -.5, .5, .5)
    assert target.get_pos.call_count == target.get_quat.call_count == 2


def test_deferred_robot_readback_keeps_target_from_same_physics_tick():
    scene = _scene()
    read = Mock(return_value=(np.zeros(3), np.array([1., 0., 0., 0.]), np.array([.1])))
    names = ("slide",)
    metadata = CameraStateSnapshot(1, 4, .04, capture_time_s=10.)
    ticket = MeasuredFrame(metadata, read, (0,), names, names, names, names,
                           ArmProjection(0, None, (), 0), None, None)
    scene._camera_pose_ticket = Mock(return_value=ticket)
    captured = scene._capture_lidar_pose(.04, moving_target=True)
    read.assert_not_called()
    scene.sim_target_entity.get_pos.return_value[:] = 0.
    scene.sim_target_entity.get_quat.return_value[:] = [1., 0., 0., 0.]
    assert captured.resolved.target_position == (.75, .05, .14)
    assert captured.resolved.target_quat_wxyz == (.5, .5, -.5, .5)
    assert captured.resolved.capture_time_s == 10.
    read.assert_called_once()


def test_visual_target_receives_absolute_world_quaternion_once_per_change():
    source = _scene()._capture_lidar_pose(.04, moving_target=True)
    entity, target, cache = Mock(), Mock(), _CameraSnapshotCache()

    def apply(snapshot):
        # Hand-eye applies the arm mounting rotation to the robot root only.
        mounted = replace(snapshot, root_quat_wxyz=(0., 1., 0., 0.))
        _apply_snapshot(entity, (), {}, target, None, mounted, cache=cache)

    apply(source)
    apply(source)
    target.set_pos.assert_called_once()
    target.set_quat.assert_called_once()
    np.testing.assert_array_equal(target.set_quat.call_args.args[0], source.target_quat_wxyz)
    target.zero_all_dofs_velocity.assert_called_once()
    rotated = replace(source, sim_step=5, target_quat_wxyz=(.5, -.5, .5, .5))
    target.set_quat.side_effect = RuntimeError("failed update")
    with pytest.raises(RuntimeError, match="failed update"):
        apply(rotated)
    target.set_quat.side_effect = None
    apply(rotated)
    assert target.set_quat.call_count == 3
    np.testing.assert_array_equal(target.set_quat.call_args.args[0], rotated.target_quat_wxyz)
    target.set_pos.assert_called_once()
    assert target.zero_all_dofs_velocity.call_count == 2
    apply(replace(rotated, epoch=2))
    assert target.set_pos.call_count == 2 and target.set_quat.call_count == 4


def test_fixed_target_retains_authored_orientation_without_extra_readback():
    scene = _scene(fixed=True)
    pose = scene._capture_camera_pose(arm_q=None, sim_time_s=.04, mock_snapshot={})
    scene.sim_target_entity.get_pos.assert_not_called()
    scene.sim_target_entity.get_quat.assert_not_called()
    target = Mock()
    _apply_snapshot(None, (), {}, target, None, pose)
    np.testing.assert_array_equal(target.set_pos.call_args.args[0], [1., 2., .5])
    target.set_quat.assert_not_called()
