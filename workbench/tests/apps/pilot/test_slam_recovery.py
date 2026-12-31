"""A verified range restart still leaves an explicit gap in the map."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from elesim_pilot.slam.continuity import ImageTracks
from elesim_pilot.slam.deskew import map_rays
from elesim_pilot.slam.graph import _accepted
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.slam.replay import replay
from elesim_pilot.slam.tracker import Tracker


class Wrist:
    digest = "mount"

    def __call__(self, q):
        T = np.eye(4)
        T[0, 3] = q[0]
        return T


META = dict(source="cam", boot="one", T_BL=None, calibration="mount", baseline_m=None)


def _frames():
    rng = np.random.default_rng(20)
    wall = cv2.GaussianBlur(rng.integers(0, 256, (160, 290, 3), np.uint8), (3, 3), .75)
    K = np.array([[180., 0., 110.], [0., 180., 80.], [0., 0., 1.]])
    for i in range(24):
        # Calibrated wall at Z = 1 m. Pixels move with both base and arm.
        base = min(i*2, 16) + max(i-8, 0)
        arm = i % 5
        shift = base + arm
        bgr = wall[:, shift:shift+220].copy()
        depth = np.ones(bgr.shape[:2], np.float32)
        if 9 <= i < 21:
            depth[:] = 0.
        yield Observation(i, 1.+i*.1, np.array([arm/180., 0., 0., 0.]), bgr, K, depth)


def test_recovery_has_two_verified_edges_and_no_range_integration_during_loss(tmp_path):
    tracker = Tracker(Wrist(), META, 'rgbd')
    observations = list(_frames())
    for frame in observations:
        pose = tracker.push(frame)
        if 9 <= frame.seq < 21:
            assert pose is None and tracker.state == 'lost'
            assert tracker.seq[-1] == 8 and len(tracker.edges) == 8
        else:
            assert pose is not None
    recovery, = tracker.recoveries
    assert (recovery['seq'], recovery['previous_seq']) == (21, 8)
    assert recovery['images'] == 13 and recovery['landmarks'] >= 24
    assert recovery['keyframe_seq'] == 0
    constraints = [e for e in _accepted(np.stack(tracker.poses), tracker.edges) if e.j == 9]
    assert sorted(e.i for e in constraints) == [0, 8] and all(e.loop for e in constraints)
    assert tracker.optimized()[-1, 0, 3] == pytest.approx(31/180, abs=.005)
    write_recording(tmp_path/'input', observations, **META)
    report = replay(tmp_path/'input', tmp_path/'map', Wrist(), 'rgbd')
    assert report['recoveries'] == tracker.recoveries
    assert report['tracked'] == 12 and len(report['failed']) == 12
    with np.load(tmp_path/'map/estimate.npz') as data:
        np.testing.assert_array_equal(data['seq'], [*range(9), 21, 22, 23])
        np.testing.assert_allclose(data['bodies'], tracker.optimized(), atol=1e-7)


@pytest.mark.parametrize('fault', ['blank', 'time', 'q', 'intrinsics', 'no second reference'])
def test_repeated_room_match_cannot_repair_a_broken_chain_or_missing_constraint(fault):
    tracker = Tracker(Wrist(), META, 'rgbd')
    for frame in _frames():
        if frame.seq == 11:
            if fault == 'blank':
                frame = replace(frame, bgr=frame.bgr*0)
            if fault == 'q':
                frame = replace(frame, q=None)
            if fault == 'intrinsics':
                frame = replace(frame, K=frame.K*2)
            if fault == 'no second reference':
                tracker.refs.clear()
        if fault == "time" and 11 <= frame.seq < 17:
            continue
        tracker.push(frame)
    assert tracker.seq == list(range(9)) and tracker.state == 'lost'
    assert not tracker.recoveries and not tracker.loops


def test_tracks_reject_large_false_metric_shift_even_for_a_familiar_image():
    initial, nxt, *_ = _frames()
    sample = Tracker(Wrist(), META, 'rgbd').sample(initial)
    tracks = ImageTracks(sample, None)
    tracks.advance(nxt)
    wrong = np.eye(4)
    wrong[0, 3] = .12
    with pytest.raises(ValueError, match='reject'):
        tracks.verify(wrong, Wrist()(nxt.q))


def test_timed_scan_never_uses_a_velocity_from_across_a_gap():
    f = Observation(5, 5., lidar=np.array([[0., 1., 2.]]), point_time_s=np.array([.04]))
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, 0, 3] = [0., .1, 8., 8.05]
    stamps = [1., 1.1, 5., 5.1]
    hit, eye = map_rays(f, np.eye(4), poses, stamps, 2)
    np.testing.assert_allclose(eye, [[8.02, 0., 0.]])
    np.testing.assert_allclose(hit, eye + f.lidar)
    with pytest.raises(ValueError, match='local motion'):
        map_rays(f, np.eye(4), poses[:3], stamps[:3], 2)
