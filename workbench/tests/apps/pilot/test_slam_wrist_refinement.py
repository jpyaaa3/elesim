"""Sensor-only wrist refinement preserves optical observations and body motion."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.slam import tracker as tracking
from elesim_pilot.slam.geometry import Wrist, body_motion, inverse
from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from elesim_pilot.slam.replay import save_result
from elesim_pilot.slam.wrist_refinement import _RSS_LIMIT, _fit_joints, _noise, refine_wrist


def test_chi_square_quantiles_and_active_noise_reduction():
    # Inverting for degrees of freedom instead of the variate silently disables
    # every fit if a NaN is allowed into the comparison.
    np.testing.assert_allclose(_RSS_LIMIT, [20.09023503, 18.47530691, 16.81189383], atol=1e-7)
    rng = np.random.default_rng(65)
    stamps = 1.7e9 + np.arange(101) / 15.
    measured = rng.normal(size=(101, 4)) * [.0002, .0005, .0003, .0003]
    smooth = _fit_joints(np.arange(len(stamps)), stamps, measured)
    assert np.all(np.std(smooth, axis=0) < .65 * np.std(measured, axis=0))
    assert not np.shares_memory(measured, smooth)


def test_uneven_clocks_quadratic_motion_and_sharp_reversal():
    rng = np.random.default_rng(81)
    stamps = np.cumsum(rng.uniform(.05, .09, 39))
    q = np.column_stack([-.1 + .02*stamps, .05*stamps**2, -.02*stamps, .03*stamps])
    np.testing.assert_allclose(_noise(stamps, q), 0., atol=1e-12)
    np.testing.assert_array_equal(_fit_joints(range(len(q)), stamps, q), q)
    q += rng.normal(0., .00025, q.shape)
    q[16:21, 2] += .08
    fitted = _fit_joints(range(len(q)), stamps, q)
    np.testing.assert_array_equal(fitted[16:21, 2], q[16:21, 2])
    assert np.any(fitted[:, 1] != q[:, 1])


@pytest.mark.parametrize("gap", ["clock", "seq"])
def test_short_segments_never_borrow_across_missing_observations(gap):
    seq = np.arange(16)
    stamps = 1 + seq / 15.
    if gap == "clock":
        stamps[8:] += .5
    else:
        seq[8:] += 1
    q = np.random.default_rng(19).normal(0., .0002, (len(seq), 4))
    np.testing.assert_array_equal(_fit_joints(seq, stamps, q), q)


def _trial(tmp_path, monkeypatch, mode="rgbd", moving=False):
    data = Path(__file__).resolve().parents[4] / "payload/data"
    plate = np.eye(4)
    plate[:3, 3] = [.315, .01, .087]
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json", plate)
    rng = np.random.default_rng(172)
    intrinsics = np.array([[32., 0., 15.5], [0., 32., 11.5], [0., 0., 1.]])
    frames, eyes, bodies = [], [], []
    for i in range(25):
        body = np.eye(4)
        if moving:
            body[:3, :3] = Rotation.from_euler("xyz", [.03*np.sin(i/3), 0., .011*i]).as_matrix()
            body[:3, 3] = [.008*i, .01*np.sin(i/3), .004*np.cos(i/3) - .004]
        joints = np.array([-.12 + .0007*i, .004*i, -.03 + .0004*i, .02])
        bodies.append(body)
        eyes.append(body @ wrist(joints))
        q = joints + rng.normal(size=4) * [.0002, .0005, .0003, .0003]
        bgr = np.full((24, 32, 3), i, np.uint8)
        channels = (dict(right_bgr=bgr.copy(), right_K=intrinsics) if mode == "stereo" else
                    dict(depth_m=np.full(bgr.shape[:2], 1. + .06*i, np.float32)))
        frames.append(Observation(i, 1.+i/15, q, bgr, intrinsics, **channels))
    sensors = tmp_path / "sensors"
    meta = write_recording(sensors, frames, source="fixture", boot="boot", calibration=wrist.digest,
                           baseline_m=.063 if mode == "stereo" else None, T_BL=None)
    if mode == "stereo":
        def depth(left, *args, **kwargs):
            return np.full(left.shape[:2], 1. + .06*left[0, 0, 0], np.float32)
        monkeypatch.setattr(tracking, "stereo_depth", depth)
        monkeypatch.setattr(tracking, "refine_map_depth", lambda left, right, z, *args, **kwargs: z)

    # Isolate encoder error from any image matcher. The refiner receives only
    # the resulting graph and a recording with measured joint positions.
    def register(a, b, prior):
        delta = inverse(eyes[a.frame.seq]) @ eyes[b.frame.seq]
        return body_motion(delta, a.mount, b.mount)

    tracker = tracking.Tracker(wrist, meta, mode, loop_gap=10)
    tracker._align = register
    for frame in frames:
        assert tracker.push(frame) is not None
    return sensors, meta, tracker, np.stack(bodies)


@pytest.mark.parametrize("mode", ["rgbd", "stereo"])
@pytest.mark.parametrize("moving", [False, True])
def test_graph_uses_fitted_joints_but_raw_poses_and_measured_ray_origins_are_preserved(tmp_path, monkeypatch, mode, moving):
    sensors, meta, source, bodies = _trial(tmp_path, monkeypatch, mode, moving)
    poses, mounts, edges = np.stack(source.poses), np.stack(source.mounts), source.edges.copy()
    candidate = refine_wrist(source, sensors, meta["sha256"])
    assert candidate.wrist_refinement["adjusted"] > 0
    np.testing.assert_array_equal(candidate.poses[0], poses[0])
    assert candidate.loops == source.loops and candidate.loops
    for old, updated in zip(edges, candidate.edges, strict=True):
        assert (old.i, old.j, old.loop, old.residual_weight) == (
            updated.i, updated.j, updated.loop, updated.residual_weight)
        measured = inverse(mounts[old.i]) @ old.delta @ mounts[old.j]
        fitted = inverse(candidate.graph_mounts[old.i]) @ updated.delta @ candidate.graph_mounts[old.j]
        np.testing.assert_allclose(fitted, measured, atol=1e-10)

    output = tmp_path/"refined"
    report = save_result(candidate, sensors, output, meta, voxel=.001)
    assert report["wrist_refinement"] == candidate.wrist_refinement
    assert report["accepted_loops"] == source.loops
    with np.load(output/"estimate.npz") as estimate, np.load(output/"rays.npz") as rays:
        actual = estimate["bodies"]
        camera = estimate["cameras"]
        np.testing.assert_array_equal(estimate["uncorrected_bodies"], poses)
        np.testing.assert_array_equal(candidate.mounts, mounts)
        np.testing.assert_allclose(camera, actual @ mounts, atol=1e-10, rtol=0.)
        # Every fused point and origin must be explained by the very same
        # exported camera. Each synthetic image has a different axial depth.
        xyz = estimate["points"]
        origin = rays["origins"]
        distances = np.linalg.norm(origin[:, None] - camera[None, :, :3, 3], axis=2)
        node = distances.argmin(axis=1)
        assert len(np.unique(node)) == len(camera)
        np.testing.assert_allclose(distances.min(axis=1), 0., atol=1e-10)
        z = np.sum((xyz-origin) * camera[node, :3, 2], axis=1)
        np.testing.assert_allclose(z, 1. + .06*node, atol=1e-6)
        reference = bodies[:, :3, :3].transpose(0, 2, 1)
        before = Rotation.from_matrix(reference @ poses[:, :3, :3]).magnitude()
        after = Rotation.from_matrix(reference @ actual[:, :3, :3]).magnitude()
        assert np.linalg.norm(after) < np.linalg.norm(before)
        if moving:
            np.testing.assert_allclose(actual[:, :3, 3], bodies[:, :3, 3], atol=.005)

    assert not source.accepted_loops and source.edges == edges
    np.testing.assert_array_equal(source.poses, poses)
    np.testing.assert_array_equal(source.mounts, mounts)
    assert read_recording(sensors)[0] == meta
    assert "wrist_refinement" not in save_result(source, sensors, tmp_path/"original", meta)
    with pytest.raises(RuntimeError, match="export only"):
        candidate.push(source.last.frame)
    with pytest.raises(ValueError, match="original"):
        refine_wrist(candidate, sensors, meta["sha256"])


def test_opt_in_refuses_unrelated_graphs_and_changed_recordings(tmp_path, monkeypatch):
    sensors, meta, source, _ = _trial(tmp_path, monkeypatch)
    for mode in ("fixed", "lidar"):
        with pytest.raises(ValueError, match="RGB-D or stereo"):
            refine_wrist(tracking.Tracker(source.wrist, meta, mode), sensors, meta["sha256"])
    with source.live_tracking(), pytest.raises(ValueError, match="finish live"):
        refine_wrist(source, sensors, meta["sha256"])
    with pytest.raises(ValueError, match="changed before"):
        refine_wrist(source, sensors, "changed")
    candidate = refine_wrist(source, sensors, meta["sha256"])
    with pytest.raises(ValueError, match="changed after"):
        save_result(candidate, sensors, tmp_path/"output", dict(meta, sha256="changed"))
    source.stamps[1] += .001
    with pytest.raises(ValueError, match="does not match"):
        refine_wrist(source, sensors, meta["sha256"])
