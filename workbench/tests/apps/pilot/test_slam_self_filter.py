"""Body-frame filtering, source-clock interpolation, and full ray reintegration."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.geometry import Wrist, inverse, transform
from elesim_pilot.slam.measured_arm import MeasuredArm
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.slam.replay import fused_samples
from elesim_pilot.slam.self_filter import _blocks
from elesim_pilot.slam.session import SlamSession
from elesim_pilot.slam.tracker import Tracker


_T = 1_800_000_000.125
_Q = np.array([-.08, 0., 0., 0.])
_SOURCE = dict(source_id="robot", source_boot_id="first")
_PLATE = np.eye(4)
_PLATE[:3, 3] = (.315, 0., .087)
_SENSOR = np.array([[0., -1., 0., .23], [1., 0., 0., -.01],
                    [0., 0., 1., -.04], [0., 0., 0., 1.]])
_K = np.array([[56., 0., 79.5], [0., 56., 44.5], [0., 0., 1.]])


@pytest.fixture(scope="module")
def wrist():
    data = Path(__file__).resolve().parents[4] / "payload/data"
    return Wrist(data/"models/arm/default.json",
                 data/"calibration/cameras/zed_mini.hand_eye.json", _PLATE)


def test_float32_offsets_do_not_round_unix_capture_to_minutes():
    offsets = np.array([.010, -.010, 0., .065, -.020, -.075], dtype=np.float32)
    samples = [(_T+t, [.0, t*10., 0., 0.]) for t in (-.02, .02, .11)]
    results = {}
    for indices, q in _blocks(offsets, _T, samples):
        for i in indices:
            assert i not in results
            results[i] = None if q is None else q[1]
    assert results == {0: pytest.approx(.1, abs=2e-6), 1: pytest.approx(-.1, abs=2e-6),
                       2: 0., 3: None, 4: -.2, 5: None}


def test_missing_q_is_not_the_last_photo(wrist):
    robot = wrist.robot_filter()
    body = np.array([[0., 0., 0.], [.5, .21, .2], [2., .1, .1], [.23, 0., -.32]])
    def keep(samples):
        return robot.lidar_mask(transform(inverse(_SENSOR), body), _SENSOR, _T, samples=samples)
    np.testing.assert_array_equal(keep([(_T, _Q)]), [False, True, True, True])
    expected = [False, False, True, True]
    for window in ([], [(_T-.03, _Q)], [(_T, [2., 0., 0., 0.])],
                   [(_T-.035, _Q), (_T+.035, _Q)]):
        np.testing.assert_array_equal(keep(window), expected)
    assert robot.unknown_returns == 4*len(expected)


def test_moving_arm_known_at_each_return(wrist):
    robot = wrist.robot_filter()
    q0, q1 = _Q.copy(), _Q.copy()
    q0[2], q1[2] = -.28, .28
    p0, p1 = (wrist(q)[:3, 3] for q in (q0, q1))
    points = transform(inverse(_SENSOR), np.array([p0, p1, p1, p0]))
    offsets = np.array([-.02, .02, -.02, .02], dtype=np.float32)
    keep = robot.lidar_mask(points, _SENSOR, _T, offsets=offsets,
                            samples=[(_T-.02, q0), (_T+.02, q1)])
    np.testing.assert_array_equal(keep, [False, False, True, True])
    assert robot.unknown_returns == 0


def test_real_eye_axes_project_independently(wrist):
    robot = wrist.robot_filter()
    image = np.ones((90, 160, 3), np.uint8)
    frame = Observation(1, _T, _Q, image, _K, right_bgr=image.copy())
    out = robot.apply(frame, T_BL=None, baseline_m=.063)
    for keep in (out.valid_mask, out.right_valid_mask):
        assert keep.dtype == bool and 0 < (~keep).sum() < keep.size/4
        assert keep[45, 80]
    assert np.any(out.valid_mask != out.right_valid_mask)
    assert out.bgr is image and image.all()
    with pytest.raises(ValueError):
        robot.apply(out, T_BL=None, baseline_m=.063)


def test_moving_scan_mask_precedes_ray_reintegration(wrist, tmp_path):
    robot = wrist.robot_filter()
    scene = np.column_stack((np.full(74, 2.), np.arange(74)*.06, np.full(74, .08)))
    body = np.vstack(([0., 0., 0.], scene, wrist(_Q)[:3, 3]))
    points = transform(inverse(_SENSOR), body)
    offsets = np.linspace(-.02, 0., len(points), dtype=np.float32)
    raw = Observation(1, _T, lidar=points, lidar_stamp=_T, deskewed=False, point_time_s=offsets)
    frame = robot.apply(raw, T_BL=_SENSOR, baseline_m=None, samples=[(_T-.025, _Q), (_T, _Q)])
    meta = write_recording(tmp_path, [frame], source="robot", boot="first",
                           calibration=wrist.digest, T_BL=_SENSOR, baseline_m=None, lidar_calibration="test")
    tracker = Tracker(wrist, meta, "lidar")
    sample = tracker.sample(frame)
    np.testing.assert_array_equal(sample.frame.point_time_s, offsets[1:-1])
    tracker.seq, tracker.stamps = [1, 2], [_T, _T+.125]
    following = np.eye(4)
    following[0, 3] = .125
    xyz, origins = fused_samples(tracker, tmp_path, [np.eye(4), following], meta["sha256"], .04)
    assert len(xyz) == len(scene) == len(origins)
    order = np.argsort(xyz[:, 1])
    shift = offsets[1:-1, None] * np.array([1., 0., 0.])
    np.testing.assert_allclose(xyz[order], scene+shift, atol=1e-6)
    np.testing.assert_allclose(origins[order], _SENSOR[:3, 3]+shift, atol=1e-6)


def _values(*offsets, shift=0., **extra):
    return dict(q_source="measured", slam_arm_samples=[
        [_T+t+shift, 100.+t, *_Q] for t in offsets], **extra)


def test_arm_feedback_is_bound_to_identity_clock_and_overlap():
    arm = MeasuredArm("robot", "first")
    payload = _values(-.03, -.02)
    for source, boot in (("robot", "stale"), ("other", "first")):
        arm.accept(payload, source_id=source, source_boot_id=boot)
    for malformed in (dict(payload, q_source="target"), _values(.01, -.02)):
        arm.accept(malformed, **_SOURCE)
    assert arm.samples(_T) == ()
    frame = Observation(1, _T, lidar=np.ones((8, 3)))
    assert not arm.awaiting(frame)
    arm.accept(payload, **_SOURCE)
    assert arm.awaiting(frame)
    arm.accept(_values(-.02, -.01, 0.), **_SOURCE)
    arm.accept(payload, **_SOURCE)
    assert not arm.awaiting(frame)
    assert len(arm.samples(_T)) == 4
    arm.accept(_values(.01, .02), **_SOURCE)
    assert len(arm.samples(_T, [(_T, _Q)])) == 2
    arm.accept(_values(.02, .03, shift=.01), **_SOURCE)
    assert len(arm.samples(_T)) == 1
    arm.clear()
    arm.accept(payload, **_SOURCE)
    assert not arm.samples(_T)


def test_overshoot_only_drops_bad_photo(tmp_path, wrist):
    image = np.ones((90, 160, 3), np.uint8)
    frame = Observation(1, _T, np.array([1., 0., 0., 0.]), image, _K,
                        depth_m=image[:, :, 0], lidar=np.ones((100, 3)),
                        image_stamp=_T, image_seq=100)
    source = SimpleNamespace(metadata=dict(T_BL=_SENSOR, baseline_m=None), read=lambda **kw: frame)
    session = SlamSession(tmp_path, wrist)
    session._view.update(phase="tracking")
    stream = session._pending(source, None)
    _, output = next(stream)
    stream.close()
    assert output.lidar_valid.all()
    assert output.q is output.image_seq is output.image_stamp is output.depth_m is output.bgr is None


def test_last_photo_pairs_even_if_gravity_arrives_during_blackout(tmp_path, wrist):
    from elesim_pilot.slam.gravity import GravityPairing

    image = np.ones((90, 160, 3), np.uint8)
    frame = Observation(1, _T, _Q, image, _K, lidar=np.ones((100, 3)), image_stamp=_T, image_seq=77)
    pairing = GravityPairing("robot", "first")
    session = SlamSession(tmp_path, wrist)
    session._view.update(phase="tracking")
    calls = []

    def read(**kw):
        calls.append(1)
        if len(calls) == 1:
            return frame
        assert len(calls) == 2
        pairing.accept(dict(slam_gravity=dict(seq=77, stamp=_T, calibration_id="cam",
                                              up_optical=[0., -1., 0.])), **_SOURCE)

    source = SimpleNamespace(metadata=dict(T_BL=_SENSOR, baseline_m=None), read=read, camera_calibration="cam")
    stream = session._pending(source, pairing)
    _, output = next(stream)
    stream.close()
    np.testing.assert_allclose(output.up_body, -wrist(_Q)[:3, 1])
    assert not pairing.poll()
