"""Schema 4 keeps raw sensor samples and the per-capture filtering decision."""
from dataclasses import replace
from hashlib import sha256
import json
import zlib

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation, read_recording, valid_returns, write_recording
from elesim_pilot.slam.timing import CaptureClock


_SESSION = dict(source="go2", boot="boot", calibration="wrist", baseline_m=.063,
                T_BL=np.eye(4), lidar_calibration="radar")
_CAMERA_ONLY = dict(_SESSION, T_BL=None, lidar_calibration=None)
_IMAGE = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
_MASK = np.arange(12).reshape(3, 4) % 3 != 0
_MODEL = "synthetic-mask-v1"
_RGB = Observation(1, 1., np.array([-.1, .02, .03, .04]), _IMAGE, np.diag([56., 56., 1.]),
                   mask_model=_MODEL, valid_mask=_MASK)
_SCAN = Observation(2, 1.1, lidar=np.arange(12, dtype=np.float32).reshape(4, 3),
                    lidar_stamp=1.1, point_time_s=np.array([-.009, 0., .002, .014]), deskewed=False,
                    capture_clock=CaptureClock(1.103, 4., "laser", .001),
                    mask_model=_MODEL, lidar_valid=np.array([False, True, False, True]))
_JOINTS = np.array([[1.09, -.11, -.2, .2, -.3], [1.12, -.10, .05, -.1, .04]])
_PAIRED = replace(_SCAN, q=_RGB.q, bgr=_IMAGE, K=_RGB.K, image_seq=57, image_stamp=1.102,
                  depth_m=np.ones((3, 4), np.float32), right_bgr=_IMAGE[:, ::-1],
                  valid_mask=_MASK, right_valid_mask=~_MASK, joint_samples=_JOINTS)


def test_raw_multimodal_data_and_decisions_roundtrip_before_filtering(tmp_path):
    meta = write_recording(tmp_path, [_PAIRED], **_SESSION)
    actual, stream = read_recording(tmp_path)
    assert meta == actual and meta["schema_version"] == 4 and meta["mask_model"] == _MODEL
    assert meta["channels"] == ["bgr", "depth_m", "lidar", "point_time_s", "right_bgr"]
    frame, = stream
    for key in ("valid_mask", "right_valid_mask", "lidar_valid", "joint_samples", "q",
                "bgr", "right_bgr", "lidar", "point_time_s", "depth_m"):
        np.testing.assert_array_equal(getattr(frame, key), getattr(_PAIRED, key))
    assert frame.mask_model == _MODEL and frame.capture_clock == _SCAN.capture_clock
    assert frame.image_seq == 57 and frame.image_stamp == 1.102 and frame.lidar_stamp == 1.1
    selected = valid_returns(frame)
    np.testing.assert_array_equal(selected.lidar, _SCAN.lidar[[1, 3]])
    np.testing.assert_array_equal(selected.point_time_s, [0., .014])
    assert selected.lidar_valid is None and valid_returns(selected) is selected
    assert selected.joint_samples is frame.joint_samples and selected.valid_mask is frame.valid_mask
    assert selected.mask_model == frame.mask_model and selected.capture_clock == frame.capture_clock
    assert len(frame.lidar) == 4 and len(frame.point_time_s) == 4
    with pytest.raises(ValueError, match="lidar_valid"):
        write_recording(tmp_path/"selected", [selected], **_SESSION)


def test_optional_channels_follow_each_observation_not_the_session_union(tmp_path):
    last = replace(_SCAN, seq=4, stamp=1.3, lidar_stamp=1.3, point_time_s=None, deskewed=True,
                   lidar_valid=np.zeros(4, bool))
    records = (_RGB, _PAIRED, replace(_SCAN, seq=3, stamp=1.2, lidar_stamp=1.2), last)
    write_recording(tmp_path, iter(records), **_SESSION)
    first, paired, blind, empty = read_recording(tmp_path)[1]
    assert first.lidar_valid is first.right_valid_mask is first.joint_samples is None
    np.testing.assert_array_equal(first.valid_mask, _MASK)
    np.testing.assert_array_equal(paired.right_valid_mask, ~_MASK)
    assert blind.valid_mask is blind.right_valid_mask is blind.joint_samples is blind.bgr is None
    np.testing.assert_array_equal(valid_returns(blind).point_time_s, [0., .014])
    assert len(empty.lidar) == 4 and valid_returns(empty).lidar.shape == (0, 3)
    assert valid_returns(empty).point_time_s is None


def test_stereo_only_and_maximum_joint_history(tmp_path):
    stereo = replace(_RGB, right_bgr=_IMAGE, right_valid_mask=_MASK[:, ::-1], right_K=_RGB.K)
    meta = write_recording(tmp_path/"eyes", [stereo], **_CAMERA_ONLY)
    assert meta["schema_version"] == 4 and meta["lidar_calibration"] is None
    eye, = read_recording(tmp_path/"eyes")[1]
    np.testing.assert_array_equal(eye.right_valid_mask, _MASK[:, ::-1])
    joints = np.column_stack((np.linspace(.91, 1.2, 64), np.tile(_RGB.q, (64, 1))))
    write_recording(tmp_path/"timed", [replace(_SCAN, joint_samples=joints)], **_SESSION)
    scan, = read_recording(tmp_path/"timed")[1]
    np.testing.assert_array_equal(scan.joint_samples, joints)
    assert scan.bgr is scan.q is scan.valid_mask is None


@pytest.mark.parametrize("bad", [
    dict(lidar=None), dict(lidar=np.ones((4, 2))), dict(lidar=_SCAN.lidar.tolist()),
    dict(lidar_valid=np.ones((4, 1), bool)), dict(lidar_valid=np.ones(3, bool)),
    dict(lidar_valid=np.ones(4, np.uint8)), dict(lidar_valid=np.array(True)),
    dict(lidar_valid=np.array([0, 1, 2, 0], np.uint8).view("?")),
    dict(point_time_s=np.ones(3)), dict(point_time_s=[0.]*4),
])
def test_selection_rejects_ambiguous_in_memory_layout(bad):
    with pytest.raises(ValueError):
        valid_returns(replace(_SCAN, **bad))


@pytest.mark.parametrize("bad", [
    dict(valid_mask=None), dict(valid_mask=_MASK.T), dict(valid_mask=_MASK.astype("u1")),
    dict(right_valid_mask=None), dict(right_bgr=None), dict(lidar_valid=None),
    dict(lidar_valid=np.ones(5, bool)), dict(mask_model=" "),
    dict(valid_mask=np.full(_MASK.shape, 255, np.uint8).view("?")),
    dict(joint_samples=np.zeros((0, 5))), dict(joint_samples=np.zeros((65, 5))),
    dict(joint_samples=_JOINTS[:, :-1]), dict(joint_samples=_JOINTS[::-1]),
    dict(joint_samples=np.zeros((2, 5))), dict(joint_samples=np.full((1, 5), -1.)),
    dict(joint_samples=np.full((1, 5), np.nan)),
])
def test_writer_rejects_invalid_masks_or_joint_layout_without_committing(tmp_path, bad):
    with pytest.raises(ValueError):
        write_recording(tmp_path, [replace(_PAIRED, **bad)], **_SESSION)
    assert not (tmp_path/"manifest.json").exists()


@pytest.mark.parametrize("first,second", [(_MODEL, "new"), (_MODEL, None), (None, _MODEL)])
def test_cannot_switch_mask_model_within_one_stream(tmp_path, first, second):
    records = [replace(_RGB, seq=i, stamp=float(i), mask_model=model, valid_mask=_MASK if model else None)
               for i, model in enumerate((first, second), 1)]
    with pytest.raises(ValueError, match="mask model"):
        write_recording(tmp_path, records, **_CAMERA_ONLY)
    assert not (tmp_path/"manifest.json").exists()


def _canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


@pytest.mark.parametrize("fault", [
    "left", "right", "laser", "oversize", "joint_missing", "joint_type", "joint_count",
    "joint_order", "joint_nan", "truncated", "trailing", "model_missing", "model_blank", "downgrade",
])
def test_reader_checks_v4_layout_even_with_consistent_index(tmp_path, fault):
    meta = write_recording(tmp_path, [_PAIRED], **_SESSION)
    path = tmp_path/"000000.frame"
    line, compressed = path.read_bytes().split(b"\n", 1)
    header = json.loads(line)
    raw = bytearray(zlib.decompress(compressed))
    # Independent wire offsets. All raw channels precede left/right/scan
    # masks (one canonical byte per sample), followed by the joint rows.
    masks = sum(getattr(_PAIRED, k).nbytes for k in meta["channels"])
    joints = masks + 2*_MASK.size + len(_SCAN.lidar)
    assert len(raw) == joints + _JOINTS.nbytes
    if fault in ("left", "right", "laser"):
        raw[masks + _MASK.size*("left", "right", "laser").index(fault)] = 2
    elif fault == "oversize":
        # Both dimensions and point count fit separately, and the raw
        # channels fit 64 MiB. Including the masks exceeds that budget.
        header.update(height=2048, width=2048, points=850000)
    elif fault == "joint_missing":
        del header["joint_count"]
    elif fault == "joint_type":
        header["joint_count"] = True
    elif fault == "joint_count":
        header["joint_count"] = 65
    elif fault in ("joint_order", "joint_nan"):
        rows = np.frombuffer(raw, "<f8", offset=joints).reshape(2, 5)
        if fault == "joint_order":
            rows[1, 0] = rows[0, 0]
        else:
            rows[1, 3] = np.nan
    elif fault == "truncated":
        raw.pop()
    elif fault == "trailing":
        raw.append(0)
    elif fault == "model_missing":
        del meta["mask_model"]
    elif fault == "model_blank":
        meta["mask_model"] = ""
    else:
        meta["schema_version"] = 3
        del meta["mask_model"]
    payload = _canonical(header) + b"\n" + zlib.compress(raw)
    path.write_bytes(payload)
    index = sha256(payload).digest()
    (tmp_path/"digests.bin").write_bytes(index)
    del meta["sha256"]
    meta["sha256"] = sha256(index + _canonical(meta)).hexdigest()
    (tmp_path/"manifest.json").write_bytes(_canonical(meta))
    match = "oversized" if fault == "oversize" else None
    with pytest.raises(ValueError, match=match):
        list(read_recording(tmp_path)[1])


@pytest.mark.parametrize("version", (1, 2, 3))
def test_legacy_streams_keep_unmasked_layout_and_selection(tmp_path, version):
    frame = replace(_RGB, mask_model=None, valid_mask=None)
    if version == 2:
        frame = replace(frame, up_body=np.array([0., 0., 1.]))
    if version == 3:
        frame = replace(_SCAN, mask_model=None, lidar_valid=None)
    meta = write_recording(tmp_path, [frame], **(_SESSION if version == 3 else _CAMERA_ONLY))
    assert meta["schema_version"] == version and "mask_model" not in meta
    header, compressed = (tmp_path/"000000.frame").read_bytes().split(b"\n", 1)
    assert "joint_count" not in json.loads(header)
    assert len(zlib.decompress(compressed)) == sum(getattr(frame, k).nbytes for k in meta["channels"])
    recovered, = read_recording(tmp_path)[1]
    assert recovered.mask_model is recovered.joint_samples is recovered.lidar_valid is None
    assert recovered.valid_mask is recovered.right_valid_mask is None
    assert valid_returns(recovered) is recovered
