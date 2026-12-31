"""Tiny recorded Sim-like v4 data exercise both real ICP and both mesh exports."""
import json
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from elesim_pilot.slam.replay import replay
from elesim_pilot.slam.timing import CaptureClock
from elesim_protocol.environment_artifact import EnvironmentArtifact
from workbench.research.experiments.slam import vent_live_pair as pair


DATA = Path(__file__).resolve().parents[4] / "payload/data"


def _session(root, *, advance=True, masked=True):
    plate = np.eye(4)
    plate[:3, 3] = [.315, 0., .087]
    wrist = Wrist(DATA/"models/arm/default.json", DATA/"calibration/cameras/zed_mini.hand_eye.json", plate)
    # The camera starts past a bright foreground plane. Two other orientations
    # make even the small stationary point cloud observable for ICP.
    a, b = np.mgrid[-20:21, -20:21].reshape(2, -1) * .02
    surface = np.full_like(a, .5)
    cloud = np.vstack([np.column_stack(triple) for triple in (
        (surface, a, b), (a, surface, b), (a, b, -surface))]).astype(np.float32)
    k = np.array([[90., 0, 24.], [0., 90., 24.], [0., 0., 1.]])
    frames = []
    for i in range(6):
        stamp = 100. + i/10
        q = np.array([-.12 + (.018*i if advance else 0.), 0., 0., 0.])
        photo = {}
        if i != 1:
            photo = dict(q=q, bgr=np.full((48, 48, 3), (18, 140, 205), np.uint8),
                         K=k, image_seq=121+i, image_stamp=stamp+.004)
            if i != 5:  # One colour-only image, as in a longer inspection.
                photo["depth_m"] = np.full((48, 48), 1.25 - wrist(q)[0, 3], np.float32)
        if masked:
            keep = np.ones(len(cloud), bool)
            keep[::73] = False
            photo.update(mask_model="fixture-self-mask", lidar_valid=keep,
                         joint_samples=np.array([[stamp, *q]]))
            if "bgr" in photo:
                photo["valid_mask"] = np.ones((48, 48), bool)
        frames.append(Observation(37+i, stamp, lidar=cloud, lidar_stamp=stamp, deskewed=True,
                                  capture_clock=CaptureClock(stamp, stamp+.005, "sim", .001), **photo))
    meta = write_recording(root/"sensors", frames, source="sim_vent", boot="trial", T_BL=np.eye(4),
                           calibration=wrist.digest, lidar_calibration="lidar", baseline_m=None)
    report = replay(root/"sensors", root/"map", wrist, "lidar", voxel=.03, min_scans=3, icp_points=3072)
    assert report["tracked"] == len(frames)
    return meta


def test_cli_replays_identical_scans_and_exports_visual_only_wrist_layer(tmp_path, capsys):
    session, out = tmp_path/"slam-pair", tmp_path/"results"
    meta = _session(session)
    pair.main(["--session", str(session), "--output", str(out), "--data", str(DATA),
               "--surface-voxel", ".06"])
    result = json.loads((out/"comparison.json").read_text())
    assert json.loads(capsys.readouterr().out) == result
    assert result["original"] == meta["sha256"]
    assert result["scans"] == result["tracked"] == 6
    assert result["photos"] == 5 and result["depth_frames"] == 4
    assert result["icp_points"] == 3072 and result["min_scans"] == 3
    assert result["map_voxel_m"] == .03 and result["surface_voxel_m"] == .06
    assert result["inspection"]["observed_faces"] > 0
    assert not result["inspection"]["collision"]
    assert result["blind"]["collision_sha256"] == result["full"]["collision_sha256"]
    assert not result["blind"]["baked_seq"]
    assert result["full"]["baked_seq"] == [37, 39, 40, 41, 42]
    assert result["mask_model"] == "fixture-self-mask"
    assert "camera_seq" in result["identical_to_live"]["full"]
    assert set(result["identical_to_live"]["blind"]) == {
        "seq", "bodies", "points", "uncorrected_bodies", "timestamps", "origins"}
    for kind in ("full", "blind"):
        path = out / result[kind]["scene"]
        bundle = EnvironmentArtifact.load(path)
        assert bool(bundle.inspection_file) == (kind == "full")
        placement = np.eye(4)
        placement[2, 3] = .32
        np.testing.assert_array_equal(json.loads(path.read_text())["world_from_map"], placement)
        with np.load(out/kind/"map/estimate.npz") as data:
            np.testing.assert_array_equal(data["bodies"][0], np.eye(4))
    split, scans = read_recording(out/"blind/sensors")
    assert split["channels"] == ["lidar"]
    for raw, scan in zip(read_recording(session/"sensors")[1], scans, strict=True):
        assert scan.q is scan.joint_samples is scan.bgr is scan.depth_m is scan.image_stamp is None
        assert scan.capture_clock == raw.capture_clock and scan.deskewed
        np.testing.assert_array_equal(scan.lidar, raw.lidar)
        np.testing.assert_array_equal(scan.lidar_valid, raw.lidar_valid)
    assert read_recording(session/"sensors")[0] == meta
    assert not (session/"environment").exists()


def test_missing_parallax_records_reason_without_inventing_inspection(tmp_path):
    session, out = tmp_path/"slam-constant", tmp_path/"results"
    _session(session, advance=False, masked=False)
    result = pair.run(session, out, DATA)
    assert result["surface_voxel_m"] == .10
    assert not result["inspection"]["faces"] and result["inspection"]["reason"]
    assert (out/"full/environment/bundle/scene.json").is_file()
    assert not (out/"full/environment/bundle/inspection").exists()
    with pytest.raises(FileExistsError):
        pair.run(session, out, DATA)
    with pytest.raises(ValueError, match="outside"):
        pair.run(session, session/"new", DATA)


def test_mismatched_session_and_live_estimate_are_rejected(tmp_path):
    session, out = tmp_path/"slam-invalid", tmp_path/"results"
    _session(session)
    report = session/"map/report.json"
    original = report.read_bytes()
    for change in ({"icp_points": 6000}, {"sensor_digest": "unrelated"}):
        report.write_text(json.dumps(json.loads(original) | change))
        with pytest.raises(ValueError, match="matching"):
            pair.run(session, out, DATA)
        assert not out.exists()
    report.write_bytes(original)
    archive = session/"map/rays.npz"
    with np.load(archive) as stream:
        values = dict(stream)
    values["origins"][0, 0] += 1e-7
    np.savez(archive, **values)
    with pytest.raises(ValueError, match="origins"):
        pair.run(session, out, DATA)
    assert not (out/"comparison.json").exists()


def test_split_preserves_point_times_but_rejects_extra_attitude():
    scan = np.zeros((60, 3), np.float32)
    times = np.linspace(-.1, 0., len(scan))
    frame = Observation(11, 3., lidar=scan, point_time_s=times, mask_model="model",
                        lidar_valid=np.ones(len(scan), bool))
    np.testing.assert_array_equal(pair._laser(frame).point_time_s, times)
    with pytest.raises(ValueError, match="attitude"):
        pair._laser(Observation(12, 3.1, lidar=scan, up_body=np.array([0., 0., 1.])))
