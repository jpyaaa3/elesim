"""Independent analytical checks on gauge, drift, dropped frames and occlusion."""
import json
import sys

import numpy as np
import pytest

from workbench.research.analysis.slam_score import main, pose_metrics, score


def poses(n):
    return np.repeat(np.eye(4)[None], n, axis=0)


def yaw(degrees):
    a = np.radians(degrees)
    return [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]


def pitch(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def fixture(n):
    truth = dict(bodies=poses(n), cameras=poses(n),
                 boxes=np.array([[[-1., -1., -1.], [1., 1., 1.]]]))
    estimate = dict(seq=np.arange(n), bodies=poses(n), cameras=poses(n),
                    uncorrected_bodies=poses(n), points=np.empty((0, 3)),
                    timings_s=np.arange(1, n+1)*.01)
    return truth, estimate


def evaluate(tmp_path, truth, estimate):
    reference = tmp_path / "truth.npz"
    prediction = tmp_path / "estimate.npz"
    np.savez(reference, **truth)
    np.savez_compressed(prediction, **estimate)
    return score(reference, prediction)


def test_one_gauge_does_not_fit_away_scale_mount_or_endpoint_error(tmp_path):
    truth, est = fixture(3)
    truth["bodies"][:, 0, 3] = [0, .1, .2]
    est["bodies"][:, 0, 3] = [0, .2, .4]
    est["uncorrected_bodies"][:, 0, 3] = [0, .3, .6]
    est["cameras"][:, 0, 3] = .01
    est["cameras"][:, :3, :3] = yaw(20)
    gauge = np.eye(4)
    gauge[:3, 3] = [5, 7, 2]
    gauge[:3, :3] = yaw(90)
    for name in ("bodies", "uncorrected_bodies", "cameras"):
        est[name] = gauge @ est[name]
    est["points"] = np.array([[5, 8, 2], [5, 7, 2], [3, 9, 2]])
    metrics = evaluate(tmp_path, truth, est)
    assert metrics["body"]["ate_rmse_m"] == pytest.approx(np.sqrt(.05/3))
    assert metrics["body"]["rpe_rmse_m"] == pytest.approx(.1)
    assert metrics["body"]["endpoint_m"] == pytest.approx(.2)
    assert metrics["uncorrected_body"]["endpoint_m"] == pytest.approx(.4)
    assert metrics["camera"]["ate_rmse_m"] == pytest.approx(.01)
    assert metrics["camera"]["ate_rmse_deg"] == pytest.approx(20)
    assert metrics["stationary"] is None
    assert metrics["surface"]["rmse_m"] == pytest.approx(1.)
    assert metrics["latency_p95_s"] == pytest.approx(.029)


def test_dropped_frames_do_not_shorten_errors_or_invent_endpoint(tmp_path):
    truth, _ = fixture(9)
    _, est = fixture(3)
    est["seq"] = np.array([1, 2, 6])
    est["bodies"][:, 0, 3] = [2, 2.01, 2.2]
    est["bodies"][1, :3, :3] = yaw(3)
    est["bodies"][2, :3, :3] = yaw(15)
    metrics = evaluate(tmp_path, truth, est)
    assert metrics["tracked"] == 3 and metrics["frames"] == 9
    assert metrics["coverage"] == pytest.approx(1/3)
    assert metrics["max_gap_frames"] == 3
    assert metrics["body"]["rpe_pairs"] == 1
    assert metrics["body"]["rpe_rmse_deg"] == pytest.approx(3)
    assert metrics["body"]["rpe_rmse_m"] == pytest.approx(.01)
    assert metrics["body"]["endpoint_m"] is None
    assert metrics["stationary"]["max_deg"] == pytest.approx(15)
    assert metrics["stationary"]["max_m"] == pytest.approx(.2)


def test_stationary_raw_drift_uses_initial_pose_and_true_endpoints():
    truth = poses(6)
    truth[:, :3, :3] = yaw(-45)
    truth[:, :3, 3] = [10., -5., .5]
    estimated = poses(6)
    estimated[:, :3, 3] = [-2., 1., .3]
    estimated[:, 1, 3] += [0., .003, .006, .009, .012, .002]
    for pose, angle in zip(estimated, [0, 3, 6, 9, 12, 2]):
        pose[:3, :3] = yaw(178 + angle)
    result = pose_metrics(np.arange(6), truth, estimated, fps=2.)
    drift = result["stationary"]
    assert drift["samples"] == 6 and drift["first_seq"] == 0
    assert drift["max_m"] == pytest.approx(.012)
    assert drift["p95_m"] == pytest.approx(.01125)
    assert drift["residual_m"] == pytest.approx(.002)
    assert drift["max_deg"] == pytest.approx(12.)
    assert drift["p95_deg"] == pytest.approx(11.25)
    assert drift["residual_deg"] == pytest.approx(2.)
    assert result["rpe_20cm"]["possible"] == 0
    for seq in (np.arange(1, 6), np.arange(5)):
        partial = pose_metrics(seq, truth, estimated[seq], fps=2)["stationary"]
        assert partial["first_seq"] == int(seq[0])
        assert partial["residual_m"] is None and partial["residual_deg"] is None


def test_interval_rpe_uses_truth_path_length_around_a_turn_and_first_crossing():
    truth = poses(5)
    # Travel 10 cm out and back. Euclidean endpoint separation is zero.
    truth[:, 0, 3] = [0., .1, 0., -.15, -.25]
    estimated = truth.copy()
    estimated[:, 1, 3] = np.arange(5) * .01
    anchor = np.eye(4)
    anchor[:3, :3] = yaw(90)
    anchor[:3, 3] = [7., 4., -3.]
    row = pose_metrics(np.arange(5), truth, anchor @ estimated, fps=3)
    assert row["stationary"] is None
    timed, spaced = row["rpe_1s"], row["rpe_20cm"]
    assert timed["possible"] == timed["valid"] == 2
    assert timed["rmse_m"] == pytest.approx(.03)
    assert spaced["possible"] == spaced["valid"] == 3
    assert spaced["rmse_m"] == pytest.approx(.02)
    assert spaced["min_path_m"] == pytest.approx(.20)
    assert spaced["max_path_m"] == pytest.approx(.25)


def test_interval_rpe_skips_internal_holes_and_preserves_full_denominators():
    truth = poses(7)
    truth[:, 0, 3] = np.arange(7) * .1
    seq = np.array([0, 1, 2, 4, 5, 6], dtype=np.uint64)
    estimated = truth[seq].copy()
    # A large discontinuity across the missing tick must not enter either RPE.
    estimated[3:, 1, 3] += 8.
    estimated[2, :3, :3] = yaw(3)
    estimated[-1, :3, :3] = yaw(-4)
    row = pose_metrics(seq, truth, estimated, fps=2)
    for key in ("rpe_1s", "rpe_20cm"):
        assert row[key]["possible"] == 5
        assert row[key]["valid"] == 2
        assert row[key]["rmse_m"] == pytest.approx(0.)
        assert row[key]["rmse_deg"] == pytest.approx(np.sqrt(12.5))


@pytest.mark.parametrize("seq", [[], [0], [0, 3]])
def test_interval_rpe_no_valid_pairs_have_no_numeric_error(seq):
    truth = poses(4)
    truth[:, 0, 3] = np.arange(4) * .1
    seq = np.array(seq, dtype=int)
    row = pose_metrics(seq, truth, truth[seq], fps=2)
    for key in ("rpe_1s", "rpe_20cm"):
        assert row[key]["possible"] == 2 and row[key]["valid"] == 0
        assert row[key]["rmse_deg"] is None and row[key]["rmse_m"] is None
        assert row[key]["min_path_m"] is None and row[key]["max_path_m"] is None
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("fps", [0, -5, True, 29.97, np.nan, np.inf, "15"])
def test_interval_rpe_requires_a_representable_second(fps):
    with pytest.raises(ValueError, match="sample rate"):
        pose_metrics(np.arange(3), poses(3), poses(3), fps=fps)


@pytest.mark.parametrize("seq", [[0, 1, 1], [0, 2, 1], [-1, 1, 2], [0, 1, 3],
                                 [0., 1., 2.], [[0, 1, 2]], [0, 1]])
def test_interval_rpe_requires_matching_truth_indices_and_poses(seq):
    with pytest.raises(ValueError):
        pose_metrics(seq, poses(3), poses(3), fps=1)


def test_interval_rpe_rejects_nonfinite_translation_and_nonrigid_rotation():
    invalid = poses(2)
    invalid[1, 0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        pose_metrics([0, 1], poses(2), invalid, fps=1)
    invalid = poses(2)
    invalid[1, 0, 0] = -1
    with pytest.raises(ValueError, match="rigid"):
        pose_metrics([0, 1], invalid, poses(2), fps=1)


def test_sparse_cameras_use_body_gauge_and_only_adjacent_image_pairs(tmp_path):
    truth, est = fixture(7)
    truth["cameras"][:, 0, 3] = np.arange(7)
    est["bodies"][:, 0, 3] = 10
    est["camera_seq"] = np.array([1, 2, 5], dtype=np.uint64)
    est["cameras"] = truth["cameras"][est["camera_seq"]].copy()
    est["cameras"][:, 0, 3] += [10.1, 10.3, 10.2]
    metrics = evaluate(tmp_path, truth, est)
    camera = metrics["camera"]
    assert metrics["tracked"] == 7 and metrics["body"]["rpe_pairs"] == 6
    assert camera["tracked"] == 3 and camera["first_seq"] == 1
    assert camera["max_gap_frames"] == 2 and camera["coverage"] == 3/7
    assert camera["rpe_pairs"] == 1 and camera["rpe_rmse_m"] == pytest.approx(.2)
    assert camera["ate_rmse_m"] == pytest.approx(np.sqrt(.14/3))
    assert camera["endpoint_m"] is None


def test_lidar_without_cameras_preserves_full_truth_surface_denominator(tmp_path):
    truth, est = fixture(4)
    truth.update(K=np.array([[50., 0., 49.5], [0., 50., 49.5], [0., 0., 1.]]),
                 image_shape=(100, 100))
    full = evaluate(tmp_path, truth, est)
    assert "tracked" not in full["camera"]
    est.update(camera_seq=np.array([], dtype=np.uint64), cameras=poses(0))
    metrics = evaluate(tmp_path, truth, est)
    assert metrics["surface"] == full["surface"]
    assert metrics["body"] == full["body"]
    assert metrics["camera"]["max_gap_frames"] == 4
    assert metrics["camera"]["tracked"] == 0
    assert metrics["camera"]["ate_rmse_m"] is None
    assert metrics["camera"]["tilt_rmse_deg"] is None
    assert metrics["camera"]["relative_yaw_samples"] == 0
    assert metrics["camera"]["endpoint_m"] is None
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize("camera_seq", [[1, 2], [0, 0], np.array([3, 1], dtype=np.uint64),
                                         [-1, 1], [1, 5],
                                         [0., 1.], [[0, 1]], [1], []])
def test_sparse_camera_indices_require_strict_subset_and_matching_poses(tmp_path, camera_seq):
    truth, _ = fixture(5)
    _, est = fixture(3)
    est.update(seq=np.array([0, 1, 3]), camera_seq=camera_seq, cameras=poses(2))
    with pytest.raises(ValueError):
        evaluate(tmp_path, truth, est)


def test_tilt_is_visible_before_se3_alignment_and_ignores_global_yaw(tmp_path):
    truth, est = fixture(3)
    for field in ("bodies", "cameras"):
        truth[field][:, :3, :3] = pitch(12)
        est[field][:, :3, :3] = yaw(89) @ pitch(16)
    est["uncorrected_bodies"][:, :3, :3] = yaw(-122) @ pitch(12)
    metrics = evaluate(tmp_path, truth, est)
    for field in ("body", "camera"):
        assert metrics[field]["ate_rmse_deg"] == pytest.approx(0, abs=2e-6)
        for metric in ("tilt_rmse_deg", "tilt_p95_deg", "tilt_endpoint_deg"):
            assert metrics[field][metric] == pytest.approx(4.)
    assert metrics["uncorrected_body"]["tilt_rmse_deg"] == pytest.approx(0, abs=1e-10)


def test_relative_heading_wraps_and_uses_the_optical_forward_axis(tmp_path):
    truth, est = fixture(3)
    for frame, (actual, predicted) in enumerate([(165, -30), (175, -18), (-172, -10)]):
        truth["bodies"][frame, :3, :3] = yaw(actual)
        est["bodies"][frame, :3, :3] = yaw(predicted)
        # This camera looks horizontally with its +X pointing straight down.
        truth["cameras"][frame, :3, :3] = yaw(actual) @ pitch(90)
        est["cameras"][frame, :3, :3] = yaw(predicted) @ pitch(90)
    metrics = evaluate(tmp_path, truth, est)
    for field in ("body", "camera"):
        assert metrics[field]["relative_yaw_samples"] == 3
        assert metrics[field]["relative_yaw_rmse_deg"] == pytest.approx(np.sqrt(13/3))
        assert metrics[field]["relative_yaw_endpoint_deg"] == pytest.approx(3.)


def test_near_vertical_heading_is_not_scored_or_silently_reanchored(tmp_path):
    truth, est = fixture(3)
    truth["bodies"][-1, :3, :3] = pitch(89.999999)
    # The first optical axis is vertical even though later cameras turn away.
    truth["cameras"][1:, :3, :3] = pitch(45)
    est["cameras"][1:, :3, :3] = pitch(45)
    metrics = evaluate(tmp_path, truth, est)
    assert metrics["body"]["relative_yaw_samples"] == 2
    assert metrics["body"]["relative_yaw_endpoint_deg"] is None
    assert metrics["camera"]["relative_yaw_samples"] == 0
    assert metrics["camera"]["relative_yaw_rmse_deg"] is None


def test_visible_area_excludes_hidden_wall_and_furniture_back(tmp_path):
    truth, est = fixture(2)
    # A square, 90-degree camera sees only the front of this box.
    truth["boxes"] = np.array([[[-1, -1, -1], [1, 1, 1]], [[-.5, -.5, .5], [.5, .5, .6]]])
    truth.update(K=np.array([[50., 0., 49.5], [0., 50., 49.5], [0., 0., 1.]]),
                 image_shape=(100, 100))
    xy = (np.indices((20, 20)).reshape(2, -1).T+.5)/20-.5
    est["points"] = np.column_stack((xy, np.full(400, .5)))
    visible = evaluate(tmp_path, truth, est)["surface"]
    assert visible["camera_visible_m2"] == pytest.approx(1.)
    assert visible["camera_coverage_2cm"] == 1
    est["points"][:, 2] = 1
    hidden = evaluate(tmp_path, truth, est)["surface"]
    assert hidden["p95_m"] == 0
    assert hidden["camera_coverage_10cm"] == 0


def test_no_tracking_is_reported_with_null_errors_and_zero_coverage(tmp_path):
    truth, _ = fixture(3)
    _, est = fixture(0)
    metrics = evaluate(tmp_path, truth, est)
    assert metrics["coverage"] == 0
    assert metrics["max_gap_frames"] == 3
    assert metrics["body"]["ate_rmse_m"] is None
    assert metrics["body"]["tilt_rmse_deg"] is None
    assert metrics["body"]["relative_yaw_rmse_deg"] is None
    assert metrics["camera"]["rpe_rmse_m"] is None
    assert metrics["surface"]["p95_m"] is None
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize("field,bad", [
    ("seq", [0, 2, 1]), ("seq", [0, 0, 1]), ("seq", [-1, 0, 1]), ("seq", [0, 1, 3]),
    ("timings_s", [0, -1, .2]), ("timings_s", [0, .1, np.nan]),
    ("points", np.zeros((4, 2))), ("bodies", np.zeros((3, 4, 4))),
    ("cameras", poses(1)), ("points", np.array([{"pickle": 1}], dtype=object)),
    ("truth", [1]),
])
def test_invalid_scores_are_rejected(tmp_path, field, bad):
    truth, est = fixture(3)
    est[field] = bad
    with pytest.raises(ValueError):
        evaluate(tmp_path, truth, est)


def test_cli_writes_json_without_overwriting_evidence(tmp_path, monkeypatch):
    truth, est = fixture(3)
    result = evaluate(tmp_path, truth, est)
    output = tmp_path / "metrics" / "result.json"
    monkeypatch.setattr(sys, "argv", ["slam_score", str(tmp_path / "truth.npz"),
                                     str(tmp_path / "estimate.npz"), str(output)])
    main()
    assert json.loads(output.read_text()) == result
    with pytest.raises(FileExistsError):
        main()
