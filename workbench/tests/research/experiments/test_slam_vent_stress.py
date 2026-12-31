"""Sensor-only v4 vent recordings with unequal image/scan IDs and masked returns."""
from collections import Counter
from dataclasses import replace
import json

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation, read_recording, valid_returns, write_recording
from elesim_pilot.slam.timing import CaptureClock
from workbench.research.experiments.slam import degrade, vent_stress


def _frames(*, timed=True):
    angles = np.linspace(-np.pi, np.pi, 1200, endpoint=False)
    points = np.column_stack((np.cos(angles), np.sin(angles), .3*np.sin(2*angles))).astype(np.float32)
    points[0] = 0.  # A missing range can never turn into a measured return.
    times = np.linspace(-.015, 0., len(points)) if timed else None
    keep = np.arange(len(points)) % 7 != 0
    mask = np.ones((48, 80), bool)
    mask[8:32, 24:40] = False
    bgr = np.full((*mask.shape, 3), (27, 76, 153), np.uint8)
    bgr[~mask] = 255
    depth = np.full(mask.shape, .70, np.float32)
    depth[:4] = 0.
    depth[-4:] = .18
    for i in range(3):
        stamp = 101. + i*.1
        q = np.array([-.12+.01*i, .01, .02, -.03])
        image = {} if i == 1 else dict(
            image_seq=71+i, image_stamp=stamp+.003, q=q, bgr=bgr, valid_mask=mask,
            depth_m=depth, K=np.array([[74., 0., 39.5], [0., 74., 23.5], [0., 0., 1.]]))
        yield Observation(39+2*i, stamp, lidar=points.copy(), lidar_valid=keep,
                          lidar_stamp=stamp, deskewed=not timed, point_time_s=times,
                          capture_clock=CaptureClock(stamp, 8.+i*.1, "sim_wall", .001),
                          mask_model="synthetic-mask", joint_samples=np.array(
                              [[stamp-.02, *q], [stamp+.005, *q]]), **image)


def _record(path, frames, **overrides):
    mount = np.eye(4)
    mount[:3, 3] = [.28945, 0., -.046825]
    config = dict(source="sim_vent", boot="fixture", calibration="wrist-v1", baseline_m=None,
                  lidar_calibration="laser-v1", T_BL=mount)
    return write_recording(path, frames, **(config | overrides))


def _load(path):
    meta, stream = read_recording(path/"sensors")
    return meta, list(stream)


def test_cli_preserves_v4_clocks_masks_calibrations_and_missing_photos(tmp_path, capsys):
    source, output = tmp_path/"source", tmp_path/"result"
    parent = _record(source, _frames())
    vent_stress.main(["--sensors", str(source), "--output", str(output), "--profile", "harsh"])
    details = json.loads((output/"stress.json").read_text())
    meta, frames = _load(output)
    assert details == json.loads(capsys.readouterr().out)
    assert details["synthetic"] and details["assumed_disparity_scale_m"] == .063
    assert details["parent"] == parent["sha256"] != details["digest"] == meta["sha256"]
    assert meta["boot"] != parent["boot"]
    assert meta == parent | {"boot": meta["boot"], "sha256": meta["sha256"]}
    assert meta["schema_version"] == 4 and meta["baseline_m"] is None
    original, stream = read_recording(source)
    assert original == parent
    counts = details["counts"]
    assert counts["usable_after"] == sum(len(valid_returns(f).lidar) for f in frames)
    assert counts["usable_before"] > counts["usable_after"] > 0
    assert counts["photos"] == 2
    assert counts["depth_after"] == sum(np.count_nonzero(f.depth_m) for f in frames if f.bgr is not None)
    assert 0 < counts["depth_after"] < counts["depth_before"]
    for a, b in zip(stream, frames, strict=True):
        for key in ("seq", "stamp", "image_seq", "image_stamp", "lidar_stamp", "capture_clock",
                    "deskewed", "mask_model", "q", "joint_samples", "K", "valid_mask"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        indices = np.searchsorted(a.point_time_s, b.point_time_s)
        assert 0 < len(indices) < len(a.lidar) and 0 not in indices
        np.testing.assert_array_equal(b.point_time_s, a.point_time_s[indices])
        np.testing.assert_array_equal(b.lidar_valid, a.lidar_valid[indices])
        assert b.lidar_valid.any() and not b.lidar_valid.all()
        if a.bgr is None:
            assert b.bgr is b.depth_m is b.valid_mask is None
        else:
            assert not np.any(b.depth_m[(a.depth_m < .33) | ~a.valid_mask])
            assert not np.any(b.bgr[~a.valid_mask])


def test_seeded_groups_are_independent_and_sparse_is_a_radial_subset(tmp_path):
    source = tmp_path/"source"
    _record(source, _frames())

    def run(name, group="both", profile="harsh", seed=98):
        vent_stress.generate(source, tmp_path/name, group=group, profile=profile, seed=seed)
        return _load(tmp_path/name)

    meta, both = run("both")
    assert run("repeat")[0] == meta
    _, other = run("other", seed=99)
    _, wrist = run("wrist", group="wrist")
    _, laser = run("laser", group="lidar")
    _, sparse = run("sparse", profile="sparse")
    for a, b, c, w, l, s in zip(_frames(), both, other, wrist, laser, sparse, strict=True):
        assert not np.array_equal(b.lidar, c.lidar)
        for key in ("bgr", "depth_m"):
            np.testing.assert_array_equal(getattr(l, key), getattr(a, key))
            np.testing.assert_array_equal(getattr(w, key), getattr(b, key))
            np.testing.assert_array_equal(getattr(s, key), getattr(b, key))
            if a.bgr is not None:
                assert not np.array_equal(getattr(b, key), getattr(c, key))
        keep = np.searchsorted(b.point_time_s, s.point_time_s)
        assert 0 < len(keep) < len(b.lidar)
        for key in ("lidar", "point_time_s", "lidar_valid"):
            np.testing.assert_array_equal(getattr(w, key), getattr(a, key))
            np.testing.assert_array_equal(getattr(l, key), getattr(b, key))
            np.testing.assert_array_equal(getattr(s, key), getattr(b, key)[keep])


def test_masked_claw_neither_bleeds_nor_darkens_valid_texture():
    frame = next(_frames(timed=False))
    settings = replace(degrade.PROFILES["harsh"], image_sigma_dn=0.)
    for color in (0, 255):
        bgr = frame.bgr.copy()
        bgr[~frame.valid_mask] = color
        altered = vent_stress._sample(replace(frame, bgr=bgr), "both", settings, 11, Counter())
        np.testing.assert_array_equal(altered.bgr[frame.valid_mask], frame.bgr[frame.valid_mask])
        assert not altered.bgr[~frame.valid_mask].any()
        assert altered.deskewed and altered.point_time_s is None


def test_missing_range_does_not_change_rgb_or_scan_draws(tmp_path):
    frames = list(_frames(timed=False))
    _record(tmp_path/"paired", frames)
    frames[0] = replace(frames[0], depth_m=None)
    _record(tmp_path/"mixed", frames)
    for source in ("paired", "mixed"):
        vent_stress.generate(tmp_path/source, tmp_path/(source+"-out"), group="both", profile="mild")
    _, paired = _load(tmp_path/"paired-out")
    _, mixed = _load(tmp_path/"mixed-out")
    assert mixed[0].depth_m is None and mixed[0].image_seq == frames[0].image_seq
    assert not np.array_equal(mixed[0].bgr, frames[0].bgr)
    assert mixed[1].bgr is mixed[1].depth_m is None
    np.testing.assert_array_equal(mixed[2].depth_m, paired[2].depth_m)
    for a, b in zip(paired, mixed, strict=True):
        for key in ("bgr", "valid_mask", "lidar", "lidar_valid"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    counts = json.loads((tmp_path/"mixed-out/stress.json").read_text())["counts"]
    assert counts["photos"] == 2 and counts["depth_after"] == np.count_nonzero(mixed[2].depth_m)


def test_cannot_overwrite_a_result_or_degrade_it_again(tmp_path):
    source, first, second = tmp_path/"source", tmp_path/"first", tmp_path/"second"
    _record(source, _frames())
    original = vent_stress.generate(source, first, group="lidar", profile="mild")
    with pytest.raises(ValueError):
        vent_stress.generate(source, first, group="both", profile="harsh")
    with pytest.raises(ValueError):
        vent_stress.generate(first/"sensors", second, group="wrist", profile="sparse")
    assert not second.exists() and _load(first)[0]["sha256"] == original["digest"]


def test_shared_radial_model_keeps_beam_directions_without_reviving_zero_range():
    frame = next(_frames())
    counts = Counter()
    profile = replace(degrade.PROFILES["harsh"], range_drop_probability=0.)
    points, keep = degrade._rays(frame, profile, np.random.default_rng(1701), counts)
    assert not keep[0] and keep[1:].all()
    assert counts["beams"] == len(frame.lidar) and counts["returns"] == len(points)
    assert counts["range_outliers"] > 0
    assert points.dtype == np.float32 and len(points) == keep.sum()
    original = frame.lidar[keep]
    assert np.all(np.sum(points*original, axis=1) > 0.)
    np.testing.assert_allclose(np.cross(points, original), 0., atol=2e-7)


@pytest.mark.parametrize("target", ["manifest.json", "000002.frame", "digests.bin", "truth.json"])
def test_tampered_input_or_extra_truth_never_publishes_a_partial_result(tmp_path, target):
    source, output = tmp_path/"source", tmp_path/"output"
    _record(source, _frames())
    path = source/target
    if target == "manifest.json":
        path.write_bytes(path.read_bytes().replace(b"laser-v1", b"laser-v2"))
    elif target == "truth.json":
        path.write_text("{}")
    else:
        raw = path.read_bytes()
        path.write_bytes(raw[:-1]+bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="digest mismatch|unexpected file"):
        vent_stress.generate(source, output, group="both", profile="mild")
    assert not output.exists() and not list(tmp_path.glob(".stress-*"))


@pytest.mark.parametrize("config", [dict(source="robot"), dict(baseline_m=.063), dict(lidar_calibration=None)])
def test_rejects_non_sim_or_mismatched_camera_and_laser_contract(tmp_path, config):
    _record(tmp_path/"source", _frames(), **config)
    with pytest.raises(ValueError):
        vent_stress.generate(tmp_path/"source", tmp_path/"output", group="both", profile="mild")
    assert not (tmp_path/"output").exists()


def test_total_range_loss_rejects_the_whole_stream_and_preserves_source(tmp_path):
    frames = list(_frames())
    frames[-1].lidar.fill(0.)
    source, output = tmp_path/"source", tmp_path/"output"
    _record(source, frames)
    with pytest.raises(ValueError, match="all beams missing"):
        vent_stress.generate(source, output, group="lidar", profile="mild")
    assert not output.exists()
    with pytest.raises(ValueError, match="outside"):
        vent_stress.generate(source, source/"child", group="both", profile="harsh")
    assert not (source/"child").exists()
    assert not list(read_recording(source)[1])[-1].lidar.any()
