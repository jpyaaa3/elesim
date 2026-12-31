"""The blind recording has its own sensor schema and is not a Sim scene archive."""
from dataclasses import replace
from hashlib import sha256
import json
import zlib

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from elesim_pilot.slam.replay import replay
from elesim_pilot.slam.timing import CaptureClock


SESSION = dict(source="robot", boot="one", calibration="zed-pair", baseline_m=.063, T_BL=np.eye(4))
K = np.array([[54., 0., 9.], [0., 53., 6.], [0., 0., 1.]])
BGR = np.arange(14*20*3, dtype=np.uint8).reshape(14, 20, 3)
RGB = Observation(1, 1.0, np.array([.03, -.45, .1, .2]), BGR, K)
LASER = Observation(2, 1.1, lidar=np.array([[1., 2., 3.], [4., 1., 2.]], np.float32))
PAIR = replace(RGB, lidar=LASER.lidar, image_seq=24, image_stamp=3.25)


def test_sparse_channels_roundtrip_without_depth_or_truth(tmp_path):
    first = replace(RGB, lidar=np.array([[1, 2, 3], [0, 0, 1]], np.float32),
                    lidar_stamp=.95, point_time_s=np.array([0., .01]),
                    capture_clock=CaptureClock(5., 5.002, "image", .001))
    second = replace(RGB, seq=3, stamp=1.05, right_bgr=BGR[:, ::-1], right_K=K)
    third = replace(RGB, seq=4, stamp=1.08, depth_m=np.full((14, 20), .86, np.float32))
    root = tmp_path / "sensors"
    manifest = write_recording(root, iter((first, second, third)), **SESSION)
    metadata, observations = read_recording(root)
    assert metadata == manifest
    assert metadata["count"] == 3 and len(metadata["sha256"]) == 64
    assert metadata["channels"] == ["bgr", "depth_m", "lidar", "point_time_s", "right_bgr"]
    a, b, c = observations
    assert a.depth_m is b.depth_m is a.right_bgr is b.lidar is None
    np.testing.assert_array_equal(a.lidar, first.lidar)
    np.testing.assert_array_equal(a.point_time_s, first.point_time_s)
    assert a.lidar_stamp == .95 and a.capture_clock == first.capture_clock
    np.testing.assert_array_equal(b.right_bgr, second.right_bgr)
    np.testing.assert_array_equal(b.right_K, K)
    np.testing.assert_array_equal(c.depth_m, third.depth_m)
    np.testing.assert_array_equal(c.q, RGB.q)
    np.testing.assert_array_equal(c.bgr, BGR)
    with pytest.raises(ValueError, match="empty directory"):
        write_recording(root, [RGB], **SESSION)


def test_truth_and_scene_files_cannot_share_the_sensor_mount(tmp_path):
    write_recording(tmp_path, [RGB], **SESSION)
    (tmp_path / "truth.npz").write_bytes(b"not a sensor")
    with pytest.raises(ValueError, match="unexpected file"):
        read_recording(tmp_path)


@pytest.mark.parametrize("changes", [
    dict(q=np.full(4, np.inf)), dict(seq=1.5), dict(stamp=float("nan")),
    dict(depth_m=np.full((14, 20), -.01)), dict(depth_m=np.ones((13, 20))),
    dict(bgr=BGR[:, :, :2]), dict(point_time_s=np.ones(1)), dict(lidar_stamp=1.1),
    dict(lidar=np.ones((20, 4))), dict(K=np.diag([1, -1, 1])),
    dict(right_K=K), dict(right_bgr=BGR[:5]),
])
def test_bad_input_leaves_no_completed_recording(tmp_path, changes):
    with pytest.raises(ValueError):
        write_recording(tmp_path, [replace(RGB, **changes)], **SESSION)
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("changes", [dict(seq=1, stamp=1.1), dict(seq=2, stamp=1)])
def test_reboot_or_timestamp_jump_requires_new_session(tmp_path, changes):
    with pytest.raises(ValueError, match="non-increasing"):
        write_recording(tmp_path, [RGB, replace(RGB, **changes)], **SESSION)


@pytest.mark.parametrize("changes", [
    dict(boot=""), dict(T_BL=np.diag([-1., 1, 1, 1])), dict(T_BL=None), dict(baseline_m=None),
])
def test_sensor_provenance_and_rigid_extrinsics_are_required(tmp_path, changes):
    frame = replace(RGB, right_bgr=BGR, lidar=np.ones((1, 3)))
    with pytest.raises(ValueError):
        write_recording(tmp_path, [frame], **(SESSION | changes))


@pytest.mark.parametrize("file", ["manifest.json", "digests.bin", "000000.frame"])
def test_tamper_or_link_detected_at_replay(tmp_path, file):
    root = tmp_path / "sensors"
    write_recording(root, [RGB], **SESSION)
    path = root / file
    path.rename(tmp_path / file)
    path.symlink_to(tmp_path / file)
    with pytest.raises(ValueError):
        list(read_recording(root)[1])
    path.unlink()
    path.write_bytes((tmp_path / file).read_bytes() + b" ")
    with pytest.raises(ValueError):
        list(read_recording(root)[1])


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_bytes_and_calibration_keys_are_unchanged(tmp_path, version):
    up = None if version == 1 else np.array([0., 0., 1.], dtype="<f8")
    write_recording(tmp_path, [replace(RGB, up_body=up)], **SESSION)
    channels = ["bgr"] if up is None else ["bgr", "up_body"]
    header = dict(seq=1, stamp=1., q=RGB.q.tolist(), K=K.tolist(), width=20, height=14,
                  points=0, channels=channels, right_K=None, lidar_stamp=None, capture_clock=None)
    raw = BGR.tobytes() + (b"" if up is None else up.tobytes())
    expected = _canonical(header) + b"\n" + zlib.compress(raw, level=1)
    index = sha256(expected).digest()
    manifest = dict(SESSION, schema_version=version, count=1, channels=channels, T_BL=np.eye(4).tolist())
    manifest["sha256"] = sha256(index + _canonical(manifest)).hexdigest()
    assert (tmp_path/"000000.frame").read_bytes() == expected
    assert (tmp_path/"digests.bin").read_bytes() == index
    assert (tmp_path/"manifest.json").read_bytes() == _canonical(manifest)
    meta, frames = read_recording(tmp_path)
    assert meta == manifest
    item, = frames
    assert item.image_seq is item.image_stamp is None


def test_late_upgrade_with_ordinary_header_and_optional_arm(tmp_path):
    final = replace(PAIR, seq=3, stamp=1.2, right_bgr=BGR, right_K=K)
    frames = (f for f in [RGB, replace(LASER, q=RGB.q, up_body=np.array([0., 0., 1.])), final])
    meta = write_recording(tmp_path, frames, **SESSION)
    assert meta["schema_version"] == 3 and meta["lidar_calibration"] is None
    original, no_camera, paired = read_recording(tmp_path)[1]
    np.testing.assert_array_equal(original.bgr, BGR)
    np.testing.assert_array_equal(no_camera.q, RGB.q)
    np.testing.assert_array_equal(no_camera.up_body, [0., 0., 1.])
    assert no_camera.bgr is no_camera.K is no_camera.depth_m is None
    assert no_camera.image_seq is no_camera.image_stamp is None
    assert (paired.image_seq, paired.image_stamp) == (24, 3.25)
    assert (paired.seq, paired.stamp) == (3, 1.2)
    np.testing.assert_array_equal(paired.right_bgr, BGR)
    header = json.loads((tmp_path/"000001.frame").read_bytes().split(b"\n", 1)[0])
    assert (header["height"], header["width"], header["K"]) == (0, 0, None)
    assert "image_seq" not in header and "image_stamp" not in header


def test_deskew_provenance_is_tristate_and_promotes_a_paired_scan_on_its_own(tmp_path):
    first = replace(RGB, lidar=LASER.lidar, deskewed=False, point_time_s=np.array([0., .02]))
    last = replace(PAIR, seq=3, stamp=1.2, deskewed=True)
    meta = write_recording(tmp_path/"one", [first], **SESSION)
    assert meta["schema_version"] == 3
    write_recording(tmp_path/"mixed", [first, LASER, last], **SESSION)
    a, b, c = read_recording(tmp_path/"mixed")[1]
    assert a.deskewed is False and b.deskewed is None and c.deskewed is True
    np.testing.assert_array_equal(a.point_time_s, first.point_time_s)
    assert c.point_time_s is None and c.image_seq == last.image_seq


@pytest.mark.parametrize("blackout", [False, True])
def test_lidar_replay_does_not_invent_missing_camera_nodes(tmp_path, blackout):
    class Wrist:
        digest = SESSION["calibration"]

        def __call__(self, q):
            assert q is not None and not blackout
            return np.eye(4)

    # Three nonparallel planes make all six ICP directions observable.
    grid = np.indices((15, 15)).reshape(2, -1).T*.06 - .42
    plane = np.column_stack((np.ones(len(grid)), grid))
    points = np.vstack([np.roll(plane, i, axis=1) for i in range(3)])
    frames = []
    for i in range(3):
        stamp = 1 + .1*i
        frame = Observation(i, stamp, lidar=points, lidar_stamp=stamp)
        if not blackout and i != 1:
            frame = replace(frame, q=RGB.q, bgr=BGR, K=K, image_seq=i+100, image_stamp=stamp+.005)
        frames.append(frame)
    sensors = tmp_path/"sensors"
    meta = write_recording(sensors, frames, **SESSION, lidar_calibration="go2:L1:factory-A")
    assert meta["schema_version"] == 3 and meta["calibration"] == SESSION["calibration"]
    assert meta["lidar_calibration"] == "go2:L1:factory-A"
    assert meta["channels"] == (["lidar"] if blackout else ["bgr", "lidar"])
    missing = list(read_recording(sensors)[1])[1]
    assert missing.q is missing.K is missing.bgr is None
    report = replay(sensors, tmp_path/"map", Wrist(), "lidar")
    assert report["tracked"] == 3 and not report["failed"]
    with np.load(tmp_path/"map/estimate.npz", allow_pickle=False) as result:
        np.testing.assert_array_equal(result["seq"], [0, 1, 2])
        np.testing.assert_array_equal(result["camera_seq"], [] if blackout else [0, 2])
        assert result["cameras"].shape == (0 if blackout else 2, 4, 4)
        assert len(result["points"]) > 0


@pytest.mark.parametrize("frame", [
    replace(LASER, lidar=None), replace(LASER, lidar=np.empty((0, 3))),
    replace(LASER, depth_m=np.ones((14, 20))), replace(LASER, K=K),
    replace(LASER, right_bgr=BGR), replace(LASER, right_K=K),
    replace(LASER, q=np.zeros(3)), replace(LASER, image_seq=3, image_stamp=2.),
    replace(PAIR, K=None), replace(PAIR, q=None), replace(PAIR, lidar=None),
    replace(PAIR, image_seq=None), replace(PAIR, image_stamp=None),
    replace(PAIR, image_seq=True), replace(PAIR, image_seq=2**64),
    replace(PAIR, image_stamp=-.01), replace(PAIR, image_stamp=np.inf),
    replace(PAIR, deskewed=True, point_time_s=np.zeros(2)), replace(RGB, deskewed=False),
    replace(LASER, deskewed=1), replace(LASER, deskewed="false"),
])
def test_incomplete_v3_observation_is_not_committed(tmp_path, frame):
    with pytest.raises(ValueError):
        write_recording(tmp_path, [frame], **SESSION)
    assert not (tmp_path/"manifest.json").exists()


@pytest.mark.parametrize("identity", ["", " " * 5, "x"*129, 3])
def test_bad_lidar_calibration_identity(tmp_path, identity):
    with pytest.raises(ValueError):
        write_recording(tmp_path, [LASER], **SESSION, lidar_calibration=identity)


def test_laser_identity_requires_extrinsics_and_real_channel(tmp_path):
    with pytest.raises(ValueError):
        write_recording(tmp_path/"bad", [LASER], **(SESSION | dict(T_BL=None)), lidar_calibration="A")
    with pytest.raises(ValueError):
        write_recording(tmp_path/"empty", [RGB], **SESSION, lidar_calibration="A")
    frame = replace(RGB, lidar=LASER.lidar)
    a, b = (write_recording(tmp_path/key, [frame], **SESSION, lidar_calibration=key)
            for key in ("A", "B"))
    assert a["schema_version"] == b["schema_version"] == 3
    assert a["sha256"] != b["sha256"]


@pytest.mark.parametrize("seq,stamp", [(24, 3.5), (25, 3.25)])
def test_matched_images_must_advance_even_across_an_outage(tmp_path, seq, stamp):
    final = replace(PAIR, seq=3, stamp=1.2, image_seq=seq, image_stamp=stamp)
    with pytest.raises(ValueError, match="non-increasing"):
        write_recording(tmp_path, [PAIR, LASER, final], **SESSION)


@pytest.mark.parametrize("fault", [
    "unpaired", "repeat", "width", "depth", "empty", "phantom", "undeclared",
    "legacy", "wrong_identity", "missing_identity_field", "truth", "deskew_type", "offsets",
])
def test_resigned_v3_metadata_still_requires_consistent_channels_and_pairs(tmp_path, fault):
    final = replace(PAIR, seq=3, stamp=1.2, image_seq=25, image_stamp=3.5)
    manifest = write_recording(tmp_path, [PAIR, LASER, final], **SESSION, lidar_calibration="A")
    path = tmp_path/("000002.frame" if fault in ("unpaired", "repeat") else "000001.frame")
    line, stream = path.read_bytes().split(b"\n", 1)
    header = json.loads(line)
    if fault == "unpaired":
        del header["image_stamp"]
    elif fault == "repeat":
        header["image_seq"] = 24
    elif fault == "width":
        header["width"] = 1
    elif fault == "depth":
        header["channels"] = ["depth_m", "lidar"]
        manifest["channels"] = ["bgr", "depth_m", "lidar"]
    elif fault == "empty":
        header["points"] = 0
        stream = zlib.compress(b"")
    elif fault == "phantom":
        manifest["channels"].append("up_body")
    elif fault == "undeclared":
        manifest["channels"] = ["lidar"]
    elif fault == "legacy":
        manifest["schema_version"] = 1
        del manifest["lidar_calibration"]
    elif fault == "wrong_identity":
        manifest["lidar_calibration"] = 123
    elif fault == "missing_identity_field":
        del manifest["lidar_calibration"]
    elif fault == "deskew_type":
        header["deskewed"] = 0
    elif fault == "offsets":
        header["deskewed"] = True
        header["channels"].append("point_time_s")
        manifest["channels"].append("point_time_s")
        stream = zlib.compress(zlib.decompress(stream) + np.zeros(2, dtype="<f8").tobytes())
    else:
        header["camera_world_origin"] = [0, 0, 0]
    path.write_bytes(_canonical(header) + b"\n" + stream)
    index = b"".join(sha256(f.read_bytes()).digest() for f in sorted(tmp_path.glob("*.frame")))
    (tmp_path/"digests.bin").write_bytes(index)
    del manifest["sha256"]
    manifest["sha256"] = sha256(index + _canonical(manifest)).hexdigest()
    (tmp_path/"manifest.json").write_bytes(_canonical(manifest))
    with pytest.raises(ValueError):
        list(read_recording(tmp_path)[1])


@pytest.mark.parametrize("change", ["truth", "size", "trailing", "overrun"])
def test_even_self_consistent_hashes_cannot_admit_truth_or_oversized_payload(tmp_path, change):
    manifest = write_recording(tmp_path, [RGB], **SESSION)
    path = tmp_path / "000000.frame"
    line, stream = path.read_bytes().split(b"\n", 1)
    header = json.loads(line)
    if change == "truth":
        header["camera_world_origin"] = [0, 1, 2]
    elif change == "size":
        header["width"] = 2**40
    elif change == "trailing":
        stream += b"truth"
    else:
        stream = zlib.compress(bytes(1_000_000))
    payload = _canonical(header) + b"\n" + stream
    path.write_bytes(payload)
    index = sha256(payload).digest()
    (tmp_path / "digests.bin").write_bytes(index)
    del manifest["sha256"]
    manifest["sha256"] = sha256(index + _canonical(manifest)).hexdigest()
    (tmp_path / "manifest.json").write_bytes(_canonical(manifest))
    _, replay = read_recording(tmp_path)
    with pytest.raises(ValueError):
        list(replay)
