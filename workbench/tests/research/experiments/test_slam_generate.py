"""Analytical body tilt and noisy specific-force channel isolation."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.recording import read_recording
from workbench.research.experiments.slam.generate import generate, trajectory


def test_s05_turns_tilted_body_about_world_vertical():
    expected = Rotation.from_euler("xy", [7., -4.], degrees=True).as_matrix()
    series = list(trajectory("S05", 5, initial_tilt_deg=[7., -4.]))
    for (body, q), angle in zip(series, np.linspace(0, .53, 5)):
        yaw = Rotation.from_rotvec([0., 0., angle]).as_matrix()
        np.testing.assert_allclose(body[:3, :3], yaw @ expected, atol=1e-12)
        np.testing.assert_array_equal(body[:3, 3], 0.)
        np.testing.assert_array_equal(q, series[0][1])
    with pytest.raises(ValueError):
        list(trajectory("S04", 5, initial_tilt_deg=[1., 0.]))


def test_specific_force_is_noisy_unit_length_and_preserves_other_sensor_noise(tmp_path):
    data = Path(__file__).resolve().parents[4] / "payload/data"
    records = []
    for imu in (False, True):
        root = tmp_path / str(imu)
        params = generate(root, data, "S05", 3, 7, True, initial_tilt_deg=[5., -3.], imu=imu)
        session, frames = read_recording(root / "sensors")
        assert session["schema_version"] == (2 if imu else 1)
        assert ("up_body" in session["channels"]) == imu
        records.append(list(frames))
    assert params["imu_noise_sigma_g"] == .003 and not params["dynamic_acceleration"]
    with np.load(tmp_path / "True/evaluation/truth.npz") as truth:
        expected = truth["bodies"][:, 2, :3]
    up = np.stack([f.up_body for f in records[1]])
    np.testing.assert_allclose(np.linalg.norm(up, axis=1), 1., atol=1e-12)
    assert 0. < np.linalg.norm(up - expected, axis=1).max() < .02
    for a, b in zip(*records):
        assert a.up_body is None
        for name in ("q", "bgr", "depth_m", "right_bgr", "lidar"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
