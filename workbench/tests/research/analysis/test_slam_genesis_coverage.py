"""First-hit checks with a tiny room and a wrist turning toward a side wall."""
import json

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation, write_recording
from workbench.research.analysis.slam_genesis_coverage import _camera_hits, score
from workbench.research.analysis.slam_scan_score import _Surfaces


_RIGHT = np.array([[0., 0., 1., 0.], [0., 1., 0., 0.],
                   [-1., 0., 0., 0.], [0., 0., 0., 1.]])


def _trial(root, *, mode="lidar", tracked=(0, 2), dt=.25, offset=0., empty=False):
    labels, replay = root / "evaluation", root / "replay"
    labels.mkdir()
    replay.mkdir()
    boxes = np.array([[[-.1]*3, [.1]*3]])
    bodies = np.repeat(np.eye(4)[None], 3, axis=0)
    cameras = bodies.copy()
    cameras[1] = _RIGHT
    K = np.array([[2., 0., 1.5], [0., 2., 1.5], [0., 0., 1.]])
    np.savez(labels / "truth.npz", bodies=bodies, cameras=cameras,
             boxes=boxes, K=K, image_shape=(4, 4))
    frames = []
    for i in range(3):
        image = np.full((4, 4, 3), i, np.uint8)
        depth = np.full((4, 4), .1, np.float32)
        if i != 1:
            depth[0, :3] = [0., .04, .12]  # Missing, blocked by the arm, beyond the room.
        if empty:
            depth.fill(0.)
        scan = np.repeat([[.075 if i == 1 else .025, .025, .1 + offset]], 4, axis=0)
        q = np.array([0., .02 if i == 1 else 0., 0., 0.])
        frames.append(Observation(i, 1. + i*dt, q, image, K, depth,
                                  right_bgr=image if mode == "stereo" else None, lidar=scan))
    meta = write_recording(root / "sensors", frames, source="genesis-test", boot="run",
                           calibration="rig", baseline_m=.063 if mode == "stereo" else None,
                           T_BL=_RIGHT)
    params = dict(case="S02", count=3, sample_hz=4, sensors=meta["sha256"])
    (labels / "parameters.json").write_text(json.dumps(params))
    seq = np.array(tracked, dtype=np.uint64)
    points = np.empty((0, 3)) if not tracked else np.array([[.1, .025, -.025]])
    np.savez(replay / "estimate.npz", seq=seq, cameras=cameras[seq], bodies=bodies[seq],
             uncorrected_bodies=bodies[seq], points=points, timings_s=np.full(len(seq), .01))
    np.savez(replay / "rays.npz", origins=np.zeros_like(points), timestamps=1. + seq*dt)
    report = dict(mode=mode, sensor_digest=meta["sha256"], frames=3, tracked=len(seq),
                  failed=[[i, "loss"] for i in range(3) if i not in tracked])
    (replay / "report.json").write_text(json.dumps(report))
    return root, replay


@pytest.mark.parametrize("mode", ["lidar", "rgbd", "stereo"])
def test_only_measured_room_cells_count_and_tracking_loss_keeps_full_duration(tmp_path, mode):
    row = score(*_trial(tmp_path, mode=mode))
    assert row["mode"] == mode and row["duration_s"] == .5
    assert row["arm_travel_m_rad"] == [0., .04, 0., 0.]
    assert row["tracking"]["lost_frames"] == 1 and "surface" not in row["tracking"]
    assert [r["tracked"] for r in row["timeline"]] == [True, False, True]
    assert row["depth"]["pixels"] == 48 and row["depth"]["matched"] == 42
    for name in ("missing", "nearer", "farther"):
        assert row["depth"][name] == 2
    # 13 distinct camera cells in each end view, 16 more in the lost view.
    all_views, tracked = row["raw"], row["tracked_opportunity"]
    assert all_views["camera"]["union_m2"] == pytest.approx(29 * .05**2)
    assert all_views["camera"]["gain_m2_per_s"] == pytest.approx(.08)
    assert all_views["camera"]["redundancy"] == pytest.approx(1 - 29/42)
    assert tracked["camera"]["union_m2"] == pytest.approx(13 * .05**2)
    assert tracked["camera"]["gain_m2"] == 0
    assert tracked["camera"]["redundancy"] == pytest.approx(.5)
    # Four repeated returns within a scan witness a cell only once.
    assert all_views["lidar"]["union_m2"] == pytest.approx(.005)
    assert all_views["lidar"]["gain_m2_per_s"] == pytest.approx(.005)
    assert all_views["lidar"]["redundancy"] == pytest.approx(1/3)
    assert tracked["lidar"]["gain_m2"] == 0
    assert all_views["texture_on_lidar"]["fraction_of_lidar"] == 1.
    assert tracked["texture_on_lidar"]["union_m2"] == 0.
    json.dumps(row, allow_nan=False)


def test_missing_depth_and_no_tracking_never_create_observed_room_area(tmp_path):
    row = score(*_trial(tmp_path, empty=True, tracked=()))
    assert row["depth"]["missing"] == 48 and row["raw"]["camera"]["union_m2"] == 0
    assert row["raw"]["camera"]["redundancy"] is None
    assert row["raw"]["lidar"]["union_m2"] > 0
    assert row["tracked_opportunity"]["lidar"]["union_m2"] == 0
    assert row["tracked_opportunity"]["texture_on_lidar"]["fraction_of_lidar"] is None
    json.dumps(row, allow_nan=False)


def test_depth_gate_uses_optical_z_and_distance_dependent_tolerance():
    grid = _Surfaces([[[-3., -3., -1.], [3., 3., 2.]]])
    K = np.array([[2., 0., 1.5], [0., 2., 0.], [0., 0., 1.]])
    # Wall is at Z=2 m even for the oblique rays. Tolerance is 10 mm.
    depth = np.array([[2.009, 2.011, 1.989, 1.991]], dtype=np.float32)
    view, counts = _camera_hits(grid, np.eye(4), K, depth)
    assert view.sum() == 2
    assert counts == dict(pixels=4, matched=2, missing=0, nearer=1, farther=1)


@pytest.mark.parametrize("options,reason", [
    (dict(offset=-.01), "first-return"),
    (dict(dt=.2), "clock"),
])
def test_invalid_room_scan_or_wrong_sampling_period_is_rejected(tmp_path, options, reason):
    with pytest.raises(ValueError, match=reason):
        score(*_trial(tmp_path, **options))


@pytest.mark.parametrize("path,key", [
    ("evaluation/parameters.json", "sensors"), ("replay/report.json", "sensor_digest"),
])
def test_unrelated_recordings_cannot_be_scored(tmp_path, path, key):
    inputs = _trial(tmp_path)
    file = tmp_path / path
    raw = json.loads(file.read_text())
    raw[key] = "other"
    file.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        score(*inputs)


def test_replay_timestamps_must_match_the_accepted_frame_indices(tmp_path):
    root, result = _trial(tmp_path)
    np.savez(result / "rays.npz", origins=np.zeros((1, 3)), timestamps=[1., 1.25])
    with pytest.raises(ValueError, match="timestamps"):
        score(root, result)
