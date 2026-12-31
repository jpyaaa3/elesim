"""Synthetic scan coverage uses observed rays, with no device depth or policy feedback."""
import json

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation, write_recording
from workbench.research.analysis.slam_scan_score import _Surfaces, main, score


_BOXES = np.array([[[-.1, -.1, -.1], [.1, .1, .1]]])
_RIGHT = np.array([[0., 0., 1., 0.], [0., 1., 0., 0.],
                   [-1., 0., 0., 0.], [0., 0., 0., 1.]])


def _fixture(root, *, turn=True, delayed=False, replay=False):
    # The four by four image samples the sixteen cell centers on a 20 cm
    # wall. The LiDAR points right regardless of where the camera looks.
    evaluation = root / "evaluation"
    evaluation.mkdir(parents=True)
    bodies = np.repeat(np.eye(4)[None], 3, axis=0)
    cameras = bodies.copy()
    joints = np.zeros((3, 4))
    if turn:
        cameras[1] = _RIGHT
        joints[1, 1] = np.pi / 2
    K = np.array([[2., 0., 1.5], [0., 2., 1.5], [0., 0., 1.]])
    laser = np.repeat([[.025, .025, .1]], 10, axis=0)
    frames = [Observation(i, 1. + i * .25, q, np.full((4, 4, 3), 100 if q[1] else 1, np.uint8),
                          K, lidar=laser if i == 0 or not delayed else laser[:0])
              for i, q in enumerate(joints)]
    meta = write_recording(root / "sensors", frames, source="synthetic-room", boot="session",
                           calibration="test", baseline_m=None, T_BL=_RIGHT)
    np.savez(evaluation / "truth.npz", bodies=bodies, cameras=cameras, boxes=_BOXES,
             K=K, image_shape=(4, 4))
    params = dict(count=3, seed=5, sensors=meta["sha256"], noise=False)
    (evaluation / "parameters.json").write_text(json.dumps(params))
    policy = dict(policy="sweep" if turn else "fixed", mode="lidar", seed=5, count=3,
                  planning_s=.01, duration_s=.5, hz=4., sensor_digest=meta["sha256"],
                  rates_m_rad_s=[1., 7., 1., 1.], home_m_rad=joints[0].tolist(),
                  settle_ticks=1, manual_status="scripted_proxy_only",
                  arm_travel_m_rad=[0., np.pi if turn else 0., 0., 0.])
    (root / "policy.json").write_text(json.dumps(policy))
    if replay:
        result = root / "result"
        result.mkdir()
        # Drop the only frame that sees the right wall.
        np.savez(result / "estimate.npz", seq=[0, 2], cameras=cameras[::2], bodies=bodies[::2],
                 uncorrected_bodies=bodies[::2], points=[(.1, .025, -.025)], timings_s=[.1, .2])
        (result / "report.json").write_text(json.dumps(dict(
            mode="lidar", sensor_digest=meta["sha256"], tracked=2, frames=3)))


def test_same_body_lidar_distinct_wrist_opportunity_and_repeated_hits(tmp_path):
    fixed, sweep = tmp_path / "fixed", tmp_path / "sweep"
    _fixture(fixed, turn=False)
    _fixture(sweep)
    a, b = score(fixed), score(sweep)
    for key in ("paired_sha256", "lidar_sha256"):
        assert a[key] == b[key]
    assert a["unique_left_images"] == 1 and b["unique_left_images"] == 2
    assert a["images_sha256"] != b["images_sha256"]
    assert a["raw"]["lidar"] == b["raw"]["lidar"]
    assert a["raw"]["lidar"]["union_m2"] == pytest.approx(.0025)
    assert b["raw"]["lidar"]["redundancy"] == pytest.approx(2 / 3)
    assert a["raw"]["texture_on_lidar"]["union_m2"] == 0.
    assert b["raw"]["texture_on_lidar"]["fraction_of_lidar"] == 1.
    assert b["raw"]["camera"]["union_m2"] == pytest.approx(.08)
    assert b["raw"]["camera"]["gain_m2_per_s"] == pytest.approx(.08)
    assert b["raw"]["camera"]["redundancy"] == pytest.approx(1 / 3)
    assert [x["new_camera_m2"] for x in b["timeline"]] == pytest.approx([.04, .04, 0.])
    assert b["arm_travel_m_rad"] == [0., np.pi, 0., 0.]
    assert b["tracking"] is None and b["tracked_opportunity"] is None


def test_different_capture_times_can_supply_color_but_lost_views_are_separate(tmp_path):
    _fixture(tmp_path, delayed=True, replay=True)
    report = score(tmp_path, replay=tmp_path / "result")
    assert report["raw"]["texture_on_lidar"]["gain_m2"] == pytest.approx(.0025)
    assert report["tracked_opportunity"]["texture_on_lidar"]["gain_m2"] == 0.
    assert [x["tracked"] for x in report["timeline"]] == [True, False, True]
    assert report["tracking"]["lost_frames"] == 1
    assert report["tracking"]["tracking_s"] == pytest.approx(.3)
    assert report["tracking"]["body"]["ate_rmse_m"] == 0.
    json.dumps(report, allow_nan=False)


def test_thin_obstacle_occludes_far_wall_and_distinguishes_opposite_sides():
    grid = _Surfaces(np.concatenate((_BOXES, [[[-.04, -.04, .04], [.04, .04, .06]]])))
    xy = (np.indices((8, 8)).reshape(2, -1).T - 3.5) / 4
    directions = np.column_stack((xy, np.ones(len(xy))))
    near = grid.hits(np.eye(4), directions)
    assert grid.area[near].sum() == pytest.approx(.08 ** 2)
    reverse = np.diag([-1., 1., -1., 1.])
    reverse[2, 3] = .08
    opposite = grid.hits(reverse, directions)
    assert not np.any(near & opposite)
    with pytest.raises(ValueError, match="first-return"):
        grid.hits(np.eye(4), np.array([[0., 0., .1]]), lidar=True)


@pytest.mark.parametrize("file,field,bad", [
    ("policy.json", "duration_s", .75), ("policy.json", "sensor_digest", "unrelated"),
    ("policy.json", "arm_travel_m_rad", [0.] * 4),
    ("evaluation/parameters.json", "noise", True),
    ("result/report.json", "sensor_digest", "unrelated"),
])
def test_mismatched_policy_inputs_or_unrelated_replay_rejected(tmp_path, file, field, bad):
    _fixture(tmp_path, replay=True)
    path = tmp_path / file
    data = json.loads(path.read_text())
    data[field] = bad
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        score(tmp_path, replay=tmp_path / "result")


def test_cli_writes_once_and_protects_inputs(tmp_path):
    _fixture(tmp_path)
    output = tmp_path / "metrics" / "score.json"
    main([str(tmp_path), str(output)])
    assert json.loads(output.read_text()) == score(tmp_path)
    with pytest.raises(FileExistsError):
        main([str(tmp_path), str(output)])
    with pytest.raises(ValueError, match="overlaps"):
        main([str(tmp_path), str(tmp_path / "sensors" / "output.json")])
