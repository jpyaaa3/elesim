"""A sparser fixed scan keeps 360 degree coverage and the original timestamp."""
from dataclasses import replace
import hashlib

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.simulation.lidar_geometry import LidarGeometry
from workbench.tests.apps.sim.test_lidar_geometry import _pose, _spec, _wall
from workbench.tests.apps.sim.test_lidar_worker import _config, rig
from elesim_sim.config.yaml_schema import ConfigValidationError


def _phase(points, count):
    # Recover the original beam ID from returned local XYZ, independently of
    # how many earlier rays were occluded or outside range.
    x, y, z = points.T
    column = np.rint(np.arctan2(y, x)*90/np.pi).astype(int) + 90
    pitch = np.arctan2(z, np.hypot(x, y))
    row = np.rint((pitch+.62)*31/1.42).astype(int)
    return (column-row) % count


@pytest.mark.parametrize("invalid", [None, False, True, 0, -1, 5, 2., "3"])
def test_stride_are_explicit_small_integers(invalid):
    with pytest.raises(ValueError, match="stride"):
        LidarGeometry(_spec(floor=False), stride=invalid)
    with pytest.raises(ConfigValidationError, match="lidar_stride"):
        _config(lidar_stride=invalid)


def test_process_and_stride_are_opt_in():
    assert _config().lidar_process is False and _config().lidar_stride == 1
    enabled = _config(use_go2=True, lidar_process=True, lidar_hz=20, lidar_stride=3)
    assert enabled.lidar_process is True and enabled.lidar_stride == 3
    for invalid in (0, 1, "false", None):
        with pytest.raises(ConfigValidationError, match="lidar_process"):
            _config(lidar_process=invalid)


def test_default_rays_calibration_and_scan_match_the_original_profile():
    spec = _spec(floor=True)
    default = LidarGeometry(spec)
    explicit = LidarGeometry(spec, stride=1)
    yaw, pitch = np.meshgrid(np.linspace(-np.pi, np.pi, 180, endpoint=False),
                             np.linspace(-.62, .80, 32))
    rays = np.stack((np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw),
                     np.sin(pitch)), axis=-1).reshape(-1, 3)
    fingerprint = hashlib.sha256(b"elesim-sim-lidar-v1")
    for data in (default.body_from_lidar, rays, [.10, 12.]):
        fingerprint.update(np.asarray(data, dtype="<f8").tobytes())
    assert default.calibration_id == explicit.calibration_id == fingerprint.hexdigest()
    pose = _pose(spec)
    reference = default.scan(pose).tobytes()
    assert reference and reference == explicit.scan(pose).tobytes() == explicit.scan(pose).tobytes()
    ids = {default.calibration_id}
    for count in (2, 3, 4):
        geometry = LidarGeometry(spec, stride=count)
        assert geometry.calibration_id not in ids
        ids.add(geometry.calibration_id)
        empty = LidarGeometry(replace(spec, floor=False), stride=count)
        assert empty.calibration_id == geometry.calibration_id
        y, x = np.indices((32, 180))
        expected = rays[((x-y) % count == 0).ravel()]
        assert geometry._local.shape == geometry._body_rays.shape == (32 * (180 // count), 3)
        np.testing.assert_array_equal(geometry._local, expected)


@pytest.mark.parametrize("count", [2, 3, 4])
def test_staggered_scan_matches_held_scene_without_alternating_phases(tmp_path, count):
    spec = _wall(tmp_path)
    pose = _pose(spec, bend=.07)
    reference = LidarGeometry(spec).scan(pose)
    profile = LidarGeometry(spec, stride=count)
    selected = reference[_phase(reference, count) == 0].tobytes()
    assert selected and _config(lidar_stride=count).lidar_stride == count
    for sample in (pose, pose, replace(pose, epoch=pose.epoch+1)):
        assert profile.scan(sample).tobytes() == selected


def test_worker_preserves_stamp_and_current_measured_pose_across_motion_and_reset(rig):
    start, clock, publisher = rig
    spec = _spec(floor=True)
    full = LidarGeometry(spec)
    worker = start(stride=3)
    worker.configure(spec, 2, timeout_s=5.)
    ids = set()
    for tick in range(6):
        if tick == 4:
            worker.reset(3)
        clock.now = 100. + .25*tick
        quat = Rotation.from_euler("xyz", [.03*tick, -.02*tick, .04*tick]).as_quat()
        state = replace(_pose(spec, bend=.015*tick), epoch=2 if tick < 4 else 3,
                        sim_step=25*tick, sim_time_s=.25*tick, capture_time_s=clock.now,
                        root_quat_wxyz=tuple(np.roll(quat, 1)), root_pos=(.1*tick, 0., .32+.015*tick))
        assert worker.capture(state.sim_time_s, lambda: state) is state
        message = publisher.output.get(timeout=3.)
        reference = full.scan(state)
        assert message.xyz_m.tobytes() == reference[_phase(reference, 3) == 0].tobytes()
        assert message.ts == message.raw_time_s == clock.now
        assert message.seq == tick and message.deskewed and message.point_time_s is None
        ids.add(message.calibration_id)
    assert len(ids) == 1 and full.calibration_id not in ids
