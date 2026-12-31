"""Capture-time matches, a single shared frame, drift and missing wrist poses."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.slam.timing import CaptureClock
from workbench.research.analysis import slam_step_poses as score


DATA = Path(__file__).resolve().parents[4]/"payload/data"


def _pose(x, y, z, yaw):
    T = np.eye(4)
    T[:3, 3] = x, y, z
    T[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    return T


def _write(path, value):
    path.write_text(json.dumps(value))


def _fixture(tmp, *, skew=False, drift=False, all_cameras=False, no_cameras=False, tail_loss=False):
    session = tmp/"slam-xyz"
    mount = np.eye(4)
    mount[:3, 3] = .315, 0., .087
    wrist = Wrist(DATA/"models/arm/default.json", DATA/"calibration/cameras/zed_mini.hand_eye.json", mount)
    laser = np.eye(4)
    laser[:3, 3] = .28945, 0., -.046825
    laser[:3, :3] = Rotation.from_euler("y", 2.8782).as_matrix()
    names = ["j_plate_housing", "j_housing_wedge", "j_wedge_node0", *[f"j_node{i}_node{i+1}" for i in range(9)]]
    identity = dict(source="sim", boot="boot", lidar_calibration="laser", T_BL=laser.tolist())
    truth = dict(**identity, robot_joint_names=names[::-1], samples=[])
    records, bodies, cameras, nodes, photo_nodes = [], [], [], [], []
    for seq in range(9, 17):
        i = seq-9
        T = _pose(2.+.01*i**2, -3., .32, 173+2*i)
        q = np.array([-.10+.005*i, .03*i, -.007*i, .002*i])
        stamp = 1_800_000_000. + .04*i
        truth["samples"].append(dict(seq=seq, epoch=4, sim_step=i*4, sim_time_s=.04*i, capture_time_s=stamp,
                                     root_pos=T[:3, 3].tolist(), arm_q=q.tolist(),
                                     root_quat_wxyz=np.roll(Rotation.from_matrix(T[:3, :3]).as_quat(), 1).tolist(),
                                     robot_joint_positions=np.repeat(q, (1, 1, 5, 5))[::-1].tolist()))
        if seq in (9, 13, 16):
            continue
        camera = not no_cameras and (seq != 12 or all_cameras)
        image = {}
        if camera:
            image = dict(image_seq=seq+200, image_stamp=stamp+(.004 if skew and seq == 14 else 0.),
                         bgr=np.zeros((3, 4, 3), np.uint8), q=q, K=np.diag([12., 12., 1.]))
        records.append(Observation(seq, stamp, lidar=np.ones((4, 3), np.float32), lidar_stamp=stamp,
                                   capture_clock=CaptureClock(stamp, 3.+i*.04, "sim_wall", 0.),
                                   deskewed=True, **image))
        if seq == 10 or (seq == 15 and tail_loss):
            continue
        nodes.append(seq)
        body = np.linalg.inv(_pose(4., 2., .6, -40.)) @ T
        if drift and seq >= 14:
            body = body @ _pose(.04, 0., 0., 3.)
        bodies.append(body)
        if camera:
            photo_nodes.append(seq)
            cameras.append(body @ wrist(q))
    meta = write_recording(session/"sensors", records, calibration=wrist.digest, baseline_m=None, **identity)
    (session/"map").mkdir()
    optional = {} if all_cameras else dict(camera_seq=np.asarray(photo_nodes, np.uint64))
    np.savez(session/"map/estimate.npz", seq=np.array(nodes, np.uint64), bodies=bodies, uncorrected_bodies=bodies,
             cameras=np.asarray(cameras).reshape(-1, 4, 4), points=np.zeros((1, 3)), timings_s=np.zeros(len(nodes)),
             **optional)
    _write(session/"map/report.json", dict(mode="lidar", sensor_digest=meta["sha256"],
                                          frames=len(records), tracked=len(nodes)))
    filename = tmp/"truth.json"
    _write(filename, truth)
    return session, filename


def test_actual_motion_and_missing_frames_use_the_published_window(tmp_path):
    report, rows, inputs = score.evaluate(*_fixture(tmp_path), DATA)
    assert report["anchor_seq"] == 11
    np.testing.assert_allclose(report["world_from_map"], _pose(4., 2., .6, -40.), atol=1e-10)
    assert [r["seq"] for r in rows] == [11, 12, 14, 15]
    assert [r["seq"] for r in inputs if r["recorded"]] == [10, 11, 12, 14, 15]
    cov = report["coverage"]
    assert (cov["published"], cov["in_window"], cov["seq_span"]) == (8, 6, 6)
    assert cov["body"] == dict(count=4, fraction=4/6, max_missing=1)
    assert cov["exact_camera"]["max_missing"] == 2
    assert report["body"]["rpe_pairs"] == 2 and report["wrist"]["rpe_pairs"] == 1
    assert report["body"]["ate_rmse_m"] < 1e-10
    assert report["wrist"]["max_m"] < 1e-10 and report["wrist"]["max_deg"] < 1e-5
    assert report["motion"]["horizontal_path_m"] == pytest.approx(.35)
    assert report["motion"]["yaw_change_deg"] == pytest.approx(10.)
    assert report["motion"]["mapped_truth"]["displacement_m"] == pytest.approx(.32)
    assert "rpe_m" not in rows[2]  # No fabricated single-step error across lost scan 13.
    assert report["motion_effects"]["linear_m_s"]["above"]["pairs"] == 1


def test_drift_cannot_be_fitted_away_and_no_last_observation_substitution(tmp_path):
    report, rows, _ = score.evaluate(*_fixture(tmp_path, drift=True, tail_loss=True), DATA)
    assert report["body"]["endpoint_m"] is None
    assert report["body"]["last_m"] == pytest.approx(.04)
    assert report["body"]["last_deg"] == pytest.approx(3.)
    assert report["body"]["ate_rmse_m"] == pytest.approx(.04/np.sqrt(3))
    assert rows[-1]["wrist_error_deg"] == pytest.approx(3.)
    assert report["wrist"]["endpoint_m"] is None


def test_camera_requires_own_timestamp_and_individual_bend_joints(tmp_path):
    session, path = _fixture(tmp_path, skew=True)
    report, rows, _ = score.evaluate(session, path, DATA)
    assert report["wrist"]["samples"] == 2
    assert report["wrist_at_scan_with_measured_q"]["samples"] == 3
    assert "wrist_error_m" not in rows[2] and rows[2]["image_skew_ms"] == pytest.approx(4., abs=.001)
    truth = json.loads(path.read_text())
    exposure = dict(truth["samples"][5], capture_time_s=rows[2]["image_stamp"])
    # Equal mean for one segment, different individual joint positions.
    exposure["robot_joint_positions"] = list(exposure["robot_joint_positions"])
    exposure["robot_joint_positions"][0] += .08
    exposure["robot_joint_positions"][4] -= .08
    truth["camera_samples"] = [exposure]
    _write(path, truth)
    report, rows, _ = score.evaluate(session, path, DATA)
    assert report["wrist"]["samples"] == 3
    assert rows[2]["wrist_error_m"] > .01 and rows[2]["nominal_error_m"] < 1e-10


@pytest.mark.parametrize("case", ("clock", "seq", "boot", "mount", "epoch", "bad_q", "wrong_names"))
def test_never_substitute_unmatched_truth(tmp_path, case):
    session, path = _fixture(tmp_path)
    truth = json.loads(path.read_text())
    sample = truth["samples"][2]
    if case == "clock":
        sample["capture_time_s"] += .0001
    elif case == "seq":
        sample["seq"] += 1
    elif case == "boot":
        truth["boot"] = "stale"
    elif case == "mount":
        truth["T_BL"][1][3] += .002
    elif case == "epoch":
        sample["epoch"] += 1
    elif case == "bad_q":
        sample["arm_q"][0] += .02
    else:
        truth["robot_joint_names"][-1] = "unknown"
    _write(path, truth)
    with pytest.raises(ValueError):
        score.evaluate(session, path, DATA)


def test_empty_camera_stream_is_explicit(tmp_path):
    report, rows, _ = score.evaluate(*_fixture(tmp_path, no_cameras=True), DATA)
    assert report["wrist"] == {"samples": 0}
    assert report["coverage"]["exact_camera"]["max_missing"] == 6
    assert all("wrist_error_m" not in row for row in rows)
    for interval in report["interval_rpe"]["wrist"].values():
        assert interval["possible"] == interval["valid"] == 0
        assert interval["rmse_m"] is interval["rmse_deg"] is None


@pytest.mark.parametrize("seconds,metres,pairs", [
    (.19, .045, 1), (.21, .055, 1), (.189999, .044999, 0), (.210001, .055001, 0),
])
def test_fixed_interval_bounds_are_inclusive(seconds, metres, pairs):
    truth = np.stack([np.eye(4), _pose(0., 0., metres, 45.)])
    estimate = _pose(1., 3., 0., -34.) @ truth
    estimate[1] = estimate[1] @ _pose(.01, 0., 0., -2.)
    intervals = score._intervals(truth, [10., 10.+seconds], [3, 4], estimate, [3, 4])
    for interval in intervals.values():
        assert interval["possible"] == interval["valid"] == pairs
        if pairs:
            assert interval["rmse_m"] == pytest.approx(.01)
            assert interval["rmse_deg"] == pytest.approx(2.)
        else:
            assert interval["rmse_m"] is interval["rmse_deg"] is None


def test_nearest_interval_resolves_ties_and_measures_accumulated_path():
    seq = [8, 9, 10, 11]
    # Return to the start. A chord would miss the entire 5 cm travelled.
    truth = np.stack([_pose(x, 0., 0., 0.) for x in (0., .025, 0., 0.)])
    estimate = truth.copy()
    estimate[3] = _pose(1., 0., 0., 90.)
    result = score._intervals(truth, [0., .10, .19, .21], seq, estimate, seq)
    assert result["time"]["min_s"] == pytest.approx(.19)
    assert result["path"]["max_m"] == pytest.approx(.05)
    for interval in result.values():
        assert interval["valid"] == interval["possible"] == 1
        assert interval["rmse_m"] == interval["rmse_deg"] == 0.
    closer = score._intervals(truth, [0., .10, .19, .201], seq, estimate, seq)
    assert closer["time"]["rmse_m"] == pytest.approx(1.)
    assert closer["time"]["rmse_deg"] == pytest.approx(90.)


@pytest.mark.parametrize("gap", ["truth", "tracking", "image"])
def test_missing_inside_interval_invalidates_pair(gap):
    truth = np.stack([_pose(x, 0., 0., 0.) for x in (0., .025, .05)])
    seq = [3, 4, 6 if gap == "truth" else 5]
    observed = [0, 2] if gap == "tracking" else [0, 1, 2]
    images = [10, 12, 13] if gap == "image" else None
    result = score._intervals(truth, [0., .1, .2], seq, truth[observed],
                              np.array(seq)[observed], images=images)
    for interval in result.values():
        assert interval["possible"] == 1 and interval["valid"] == 0
        assert interval["rmse_m"] is interval["rmse_deg"] is None


def test_wrist_uses_only_exact_exposure_time_and_measured_wrist_path(tmp_path):
    session, path = _fixture(tmp_path, skew=True)
    truth = json.loads(path.read_text())
    # The scan interval 14 -> 15 is 0.22 s. Only the camera interval is 0.20 s.
    truth["samples"][6]["sim_time_s"] = .42
    truth["samples"][7]["sim_time_s"] = .46
    _write(path, truth)
    report, rows, _ = score.evaluate(session, path, DATA)
    intervals = report["interval_rpe"]
    assert intervals["body"]["time"]["valid"] == 0
    assert intervals["wrist"]["time"]["possible"] == 0
    assert "image_sim_time_s" not in rows[2]
    exposure = dict(truth["samples"][5], capture_time_s=rows[2]["image_stamp"], sim_time_s=.22)
    truth["camera_samples"] = [exposure]
    model = score._Wrist(DATA, truth["robot_joint_names"])
    def center(sample):
        return (score._body(sample) @ model.measured(sample))[:3, 3]
    # Shift only the camera exposure to obtain an exact 5 cm optical path.
    exposure["root_pos"] = (exposure["root_pos"] + center(truth["samples"][6])
                            - center(exposure) + [.05, 0., 0.]).tolist()
    _write(path, truth)
    report, rows, _ = score.evaluate(session, path, DATA)
    assert rows[2]["image_sim_time_s"] == .22
    wrist = report["interval_rpe"]["wrist"]
    assert wrist["time"]["valid"] == wrist["path"]["valid"] == 1
    assert wrist["time"]["min_s"] == pytest.approx(.20)
    assert wrist["path"]["min_m"] == pytest.approx(.05)
    assert wrist["time"]["rmse_m"] == pytest.approx(wrist["path"]["rmse_m"])
    assert wrist["time"]["rmse_m"] > .01


def test_cli_keeps_evaluation_separate_from_recording(tmp_path, monkeypatch):
    session, path = _fixture(tmp_path, all_cameras=True)
    out = tmp_path/"scores"
    monkeypatch.setattr(sys, "argv", ["slam_step_poses", "--session", str(session), "--truth", str(path),
                                      "--output", str(out), "--data", str(DATA)])
    score.main()
    assert len(list(csv.DictReader((out/"nodes.csv").read_text().splitlines()))) == 4
    assert len(list(csv.DictReader((out/"coverage.csv").read_text().splitlines()))) == 8
    assert json.loads((out/"report.json").read_text())["wrist"]["samples"] == 4
    assert not (session/"truth.json").exists()
    with pytest.raises(ValueError, match="outside"):
        score.evaluate(session, session/"sensors/manifest.json", DATA)
