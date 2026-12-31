"""Stereo ray support and separation of live and final-map processing."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from elesim_pilot.slam import subpixel
from elesim_pilot.slam import tracker as tracking
from elesim_pilot.slam.odometry import stereo_depth
from elesim_pilot.slam.preview import Preview
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.slam.replay import fused_samples, save_result


K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
SESSION = dict(source="sim", boot="one", calibration="wrist", baseline_m=.063, T_BL=None)
SCALE = K[0, 0] * SESSION["baseline_m"]


class Wrist:
    digest = "wrist"

    def __call__(self, q):
        return np.eye(4)


def _pair(disparity=5.5):
    field = np.random.default_rng(312).integers(8, 248, (240, 320, 3), np.uint8)
    left = cv2.GaussianBlur(field, (5, 5), .8)
    right = cv2.warpAffine(left, np.array([[1., 0., -disparity], [0., 1., 0.]]), (320, 240))
    return Observation(0, 1., np.zeros(4), left, K, right_bgr=right, right_K=K.copy())


@pytest.mark.parametrize("disparity", [5.5, 37.])
def test_final_map_recovers_both_margins_and_retains_close_range(disparity):
    tracker = tracking.Tracker(Wrist(), SESSION, "stereo")
    frame = _pair(disparity)
    live = tracker.sample(frame).depth
    refined = tracker.sample(frame, stereo_map_stride=4).depth
    y, x = np.nonzero(refined)
    assert len(y) > 3500 and np.all(y % 4 == 0) and np.all(x % 4 == 0)
    assert np.min(x) >= disparity + 5 and x.max() <= 314
    assert y.min() >= 5 and y.max() <= 234
    assert np.count_nonzero(x < 80) > 320 and np.count_nonzero(x > 280) > 350
    error = np.abs(refined[y, x] - SCALE / disparity)
    assert np.percentile(error, 95) < .035
    if disparity == 5.5:
        assert np.percentile(error, 95) < .4 * np.percentile(
            np.abs(live[live > 0] - SCALE / disparity), 95)


def test_refinement_cannot_fill_unsupported_pixels_or_use_camera_depth():
    frame = _pair(8.)
    frame.bgr[60:110, 45:100] = 78
    frame.right_bgr[110:180, 218:276] = 81
    frame = replace(frame, depth_m=np.ones((240, 320), np.float32))
    tracker = tracking.Tracker(Wrist(), SESSION, "stereo")
    depth = tracker.sample(frame, stereo_map_stride=4).depth
    assert np.count_nonzero(depth) > 2000
    assert not depth[68:100, 56:92].any() and not depth[120:170, 238:272].any()
    assert np.median(depth[depth > 0]) == pytest.approx(SCALE/8, abs=.005)
    with pytest.raises(ValueError, match="common rectified K"):
        tracker.sample(replace(frame, right_K=K+np.eye(3)), stereo_map_stride=4)
    with pytest.raises(ValueError, match="missing stereo"):
        tracker.sample(replace(frame, right_bgr=None), stereo_map_stride=4)


def test_refinement_requires_in_image_patches_and_consistent_reverse_flow(monkeypatch):
    left = np.zeros((64, 64), np.uint8)
    points = np.array([[3., 12.], [10., 30.], [20., 30.], [32., 30.], [45., 30.]], np.float32)

    def track(_left, _right, pixels, seed, size):
        xy = seed.copy()
        xy[2, 1] += 1.
        back = np.zeros(len(pixels))
        back[3] = .51
        return xy, np.ones(len(pixels), bool), np.zeros(len(pixels)), back

    monkeypatch.setattr(subpixel, "single_scale_flow", track)
    keep, depth = subpixel.refine_disparity(left, left, points, np.full(5, 2.), 16., require_patch=True)
    np.testing.assert_array_equal(keep, [False, False, False, False, True])
    np.testing.assert_array_equal(depth, [2.])


def test_reintegration_is_the_only_consumer_and_preserves_recorded_rays(tmp_path, monkeypatch):
    frame = _pair()
    sensors = tmp_path/"sensors"
    meta = write_recording(sensors, [frame], **SESSION)
    tracker = tracking.Tracker(Wrist(), meta, "stereo")
    calls = []
    original = tracking.refine_map_depth

    def audited(*args):
        calls.append(args[-1])
        return original(*args)

    monkeypatch.setattr(tracking, "refine_map_depth", audited)
    assert tracker.push(frame) is not None
    preview = Preview().update(tracker)
    assert preview["points"] and not calls
    live = stereo_depth(frame.bgr, frame.right_bgr, K, SESSION["baseline_m"])
    np.testing.assert_array_equal(tracker.last.depth, live)
    output = tmp_path/"map"
    save_result(tracker, sensors, output, meta, voxel=.04)
    assert calls == [tracking.MAP_STRIDE]
    np.testing.assert_array_equal(tracker.last.depth, live)
    with np.load(output/"estimate.npz", allow_pickle=False) as data:
        points = data["points"]
        assert len(points) > 2500
        assert np.percentile(np.abs(points[:, 2] - SCALE/5.5), 95) < .035
    with np.load(output/"rays.npz", allow_pickle=False) as rays:
        np.testing.assert_array_equal(rays["origins"], np.zeros_like(points))
    with pytest.raises(ValueError, match="session changed"):
        fused_samples(tracker, sensors, np.stack(tracker.poses), "wrong", .04)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="requested support"):
        fused_samples(tracker, sensors, np.stack(tracker.poses), meta["sha256"], .04, min_scans=2)
