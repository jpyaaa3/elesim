"""Reproducibility and sensor-only fault injection for the duct comparison."""
import json

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from workbench.research.experiments.slam.degrade import PROFILES, generate


@pytest.fixture
def source(tmp_path):
    root = tmp_path/"clean"
    rng = np.random.default_rng(35)
    bgr = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    right = np.roll(bgr, -15, axis=1)
    K = np.array([[260., 0., 79.5], [0., 260., 59.5], [0., 0., 1.]])
    z = np.full(bgr.shape[:2], .50, np.float32)
    z[:20] = .18
    z[60:] = 1.3
    a = np.linspace(-np.pi, np.pi, 3500, endpoint=False)
    points = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1).astype(np.float32)
    times = 1e-6*np.arange(len(a))
    frames = [Observation(i, i+1., np.array([-.13 + .01*i, 0., 0., 0.]), bgr, K, z,
                          right, points, point_time_s=times, lidar_stamp=i+1., right_K=K)
              for i in range(3)]
    meta = write_recording(root/"sensors", frames, source="synthetic-duct", boot="straight",
                           baseline_m=.063, T_BL=np.eye(4), calibration="wrist")
    reference = root/"evaluation"
    reference.mkdir()
    (reference/"parameters.json").write_text(json.dumps(dict(
        case="pipe", sensors=meta["sha256"], trajectory="straight")))
    for name in ("inspection.npz", "truth.npz"):
        np.savez(reference/name, evaluator_only=np.eye(4))
    return root


@pytest.mark.parametrize("profile", list(PROFILES))
def test_each_profile_preserves_timing_calibration_rays_and_ground_truth(tmp_path, source, profile):
    out = tmp_path/profile
    config = generate(source, out, profile=profile)
    assert "hypothetical" in config["profile"]
    assert config["trajectory"] == "straight"
    for name in ("inspection.npz", "truth.npz"):
        assert (source/"evaluation"/name).read_bytes() == (out/"evaluation"/name).read_bytes()
    clean, before = read_recording(source/"sensors")
    meta, after = read_recording(out/"sensors")
    assert clean["sha256"] == config["degradation"]["original_sensors"]
    assert meta["sha256"] == config["sensors"] != clean["sha256"]
    for key in ("source", "T_BL", "baseline_m", "channels", "calibration", "count"):
        assert clean[key] == meta[key]
    for old, new in zip(before, after, strict=True):
        assert old.stamp == new.stamp and old.lidar_stamp == new.lidar_stamp
        assert old.seq == new.seq
        for key in ("q", "K", "right_K"):
            np.testing.assert_array_equal(getattr(old, key), getattr(new, key))
        assert not np.array_equal(old.bgr, new.bgr)
        assert not np.array_equal(old.right_bgr, new.right_bgr)
        indices = np.searchsorted(old.point_time_s, new.point_time_s)
        assert 0 < len(indices) < len(old.lidar)
        np.testing.assert_array_equal(new.point_time_s, old.point_time_s[indices])
        norms = np.linalg.norm(new.lidar, axis=1)
        np.testing.assert_allclose(new.lidar/norms[:, None], old.lidar[indices], atol=2e-7)
        assert np.max(np.abs(norms-1.)) > .1
        # Missing samples are persistent up close and locally correlated at range.
        assert not np.any(new.depth_m[:20])
        holes = new.depth_m[20:] == 0.
        assert np.mean(holes[:, :-1] & holes[:, 1:]) > np.mean(holes)**2 + .03
        error = np.abs(old.depth_m - new.depth_m)
        near = error[20:60][new.depth_m[20:60] > 0.]
        far = error[60:][new.depth_m[60:] > 0.]
        assert np.median(far) > 3*np.median(near) > 0.
        assert np.max(near) > .08


def test_seeded_pair_is_repeatable_and_independent_of_evaluator(tmp_path, source):
    first = generate(source, tmp_path/"one", profile="mild")
    np.savez(source/"evaluation/truth.npz", different=np.zeros(3))
    same = generate(source, tmp_path/"two", profile="mild")
    harsh = generate(source, tmp_path/"other", profile="harsh")
    assert first == same and same["sensors"] != harsh["sensors"]
    a, b = (data["degradation"]["counts"] for data in (first, harsh))
    assert a["valid_depth"] > b["valid_depth"] and a["returns"] > b["returns"]
    assert a["depth_outliers"] < b["depth_outliers"]
    assert a["range_outliers"] < b["range_outliers"]
    with pytest.raises(ValueError, match="outside"):
        generate(source, source/"sensors", profile="mild")
    with pytest.raises(ValueError, match="outside"):
        generate(source, tmp_path/"two", profile="mild")
    with pytest.raises(ValueError, match="undegraded"):
        generate(tmp_path/"two", tmp_path/"repeated", profile="harsh")
    assert not (tmp_path/"repeated").exists()


def test_sparse_only_drops_a_subset_of_harsh_lidar(tmp_path, source):
    for profile in ("harsh", "sparse"):
        generate(source, tmp_path/profile, profile=profile)
    _, harsh = read_recording(tmp_path/"harsh/sensors")
    _, sparse = read_recording(tmp_path/"sparse/sensors")
    for a, b in zip(harsh, sparse, strict=True):
        for key in ("q", "depth_m", "bgr", "right_bgr"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        assert .25 < len(b.lidar)/3500 < .35
        keep = np.searchsorted(a.point_time_s, b.point_time_s)
        np.testing.assert_array_equal(a.point_time_s[keep], b.point_time_s)
        np.testing.assert_array_equal(a.lidar[keep], b.lidar)
