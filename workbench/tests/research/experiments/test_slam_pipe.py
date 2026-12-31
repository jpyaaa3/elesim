"""Independent visibility and kinematic checks for the analytical vent."""
import json
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.geometry import Wrist, transform
from elesim_pilot.slam.recording import read_recording
from workbench.research.experiments.slam.pipe import _duct, arm_q_at, generate, trajectory
from workbench.research.experiments.slam.room import pose


DATA = Path(__file__).resolve().parents[4] / "payload/data"


def test_straight_extension_control_keeps_neutral_angles_and_matching_duration():
    straight = np.stack(list(trajectory(straight=True)))
    assert straight.shape == (21, 4)
    np.testing.assert_array_equal(straight[:, 1:], 0.)
    np.testing.assert_allclose(straight[[0, 10, -1], 0], [-.13, -.065, 0.])
    assert np.all(np.diff(straight[:, 0]) > 0.)
    assert np.max(np.diff(straight[:, 0])) * 4 <= .13*1.875/5
    np.testing.assert_allclose(straight[[0, -1]], np.stack(list(trajectory()))[[0, -1]],
                               atol=1e-12)


def test_quintic_insertion_and_survey_are_smooth_and_inside_joint_limits():
    # Bound the continuous path much more densely than the 4 Hz exposures.
    t = np.linspace(0., 5., 5001)
    q = np.stack([arm_q_at(s) for s in t])
    velocity = np.gradient(q, .001, axis=0)
    acceleration = np.gradient(velocity, .001, axis=0)
    assert q[:, 0].min() >= -.13 and q[:, 0].max() <= 0.
    assert np.all(np.abs(q[:, 1:]) < [1.57, .628, .628])
    assert np.all(np.abs(velocity) < [.2, 3.5, 1.046, 1.046])
    np.testing.assert_allclose(velocity[[0, 2000, 5000]], 0., atol=1e-5)
    np.testing.assert_allclose(acceleration[[0, 2000, 5000]], 0., atol=.01)
    np.testing.assert_allclose(q[::250], list(trajectory()), atol=1e-12)
    with pytest.raises(ValueError):
        arm_q_at(5.1)


def test_lidar_shadow_on_floor_and_back_is_geometric():
    from workbench.research.experiments.slam.pipe import _reference

    scene = _duct(17)
    mount = pose((.28945, 0., -.046825), (0., 2.8782, 0.))
    camera = pose((.86, 0., .15), (0., np.pi/2, 0.))
    ref = _reference(mount, [camera])
    # Re-trace the centre of every surface patch against the actual wall,
    # support and all five plates. A distance of one reaches that patch.
    origin = mount[:3, 3]
    _, distances, _ = scene.rays(pose(origin), ref["points"] - origin)
    np.testing.assert_array_equal(np.abs(distances-1.) < 1e-8, ref["lidar_visible"])
    assert not ref["lidar_visible"][np.isin(ref["face"], [0, 4])].any()
    assert ref["lidar_visible"][ref["face"] == 1].any()
    assert ref["wrist_only"][ref["face"] == 4].all()
    assert ref["area_m2"].sum() == pytest.approx(2*1.3*(.34+.24) + .34*.24)
    # A ray aimed past the rim hits the wall, not the back of the room.
    hits, _, _ = scene.rays(pose(origin), np.array([[1., .6, .25]]))
    assert hits[0, 0] == pytest.approx(.82)


def test_independent_streams_match_fk_without_truth_pose_metadata(tmp_path):
    root = tmp_path/"vent"
    params = generate(root, DATA)
    meta, iterator = read_recording(root/"sensors")
    assert meta["sha256"] == params["sensors"]
    assert set(meta["channels"]) == {"bgr", "depth_m", "right_bgr", "lidar"}
    with np.load(root/"evaluation/truth.npz", allow_pickle=False) as truth:
        cameras = truth["cameras"]
        np.testing.assert_allclose(truth["bodies"], np.repeat(np.eye(4)[None], 21, axis=0))
    with np.load(root/"evaluation/inspection.npz", allow_pickle=False) as ref:
        assert ref["wrist_by_frame"].shape == (21, 15896)
        assert ref["area_m2"][ref["wrist_only"]].sum() == pytest.approx(
            params["area_m2"]["wrist_only"])
    model = Wrist(DATA/"models/arm/default.json", DATA/"calibration/cameras/zed_mini.hand_eye.json",
                  pose((.315, 0., .087)))
    assert meta["calibration"] == model.digest
    assert cameras[0, 0, 3] < .82 < cameras[8, 0, 3]
    assert cameras[4, 2, 3] > cameras[0, 2, 3] + .01
    first, *rest = iterator
    assert len(rest) == 20
    for i, frame in enumerate([first, *rest]):
        np.testing.assert_allclose(model(frame.q), cameras[i], atol=1e-9)
        assert frame.stamp == frame.lidar_stamp == 1 + i/4
        np.testing.assert_array_equal(frame.lidar, first.lidar)
        assert not np.array_equal(frame.bgr, frame.right_bgr)
    assert not np.array_equal(first.depth_m, rest[7].depth_m)
    assert first.depth_m[120, 160] == pytest.approx(2.12 - cameras[0, 0, 3])
    assert transform(np.asarray(meta["T_BL"]), first.lidar)[:, 0].max() < 2.12
    assert json.loads((root/"evaluation/parameters.json").read_text())["sample_hz"] == 4
    with pytest.raises(FileExistsError):
        generate(root, DATA)
