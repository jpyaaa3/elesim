"""Full sweeps and joint brackets on a source clock measured in Unix seconds."""
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.deskew import compensate, map_rays
from elesim_pilot.slam.recording import Observation
from elesim_pilot.slam.self_filter import _blocks
from elesim_pilot.slam.timing import JointHistory
from elesim_pilot.slam.tracker import Tracker


_T = 1_800_000_000.
_SOURCE = dict(source="robot", boot="first")


def test_joint_history_and_grouping_accept_only_rounded_brackets():
    stamps = _T + np.arange(101) * .05
    history = JointHistory(max_gap_s=.05)
    gaps = np.diff(stamps)
    assert gaps.min() < .05 < gaps.max()
    assert history.can_interpolate(stamps[:-1], stamps[1:]).all()
    i = np.argmax(gaps)
    lo, hi = stamps[i:i+2]
    later = np.nextafter(hi, np.inf)
    assert history.can_interpolate(lo, hi)
    assert not history.can_interpolate(lo, later)
    assert not history.can_interpolate(1., 1.050000001)
    np.testing.assert_array_equal(history.can_interpolate(lo, [lo, hi, later]), [False, True, False])

    for end, valid in [(hi, True), (later, False)]:
        history.clear()
        rows = [(lo, np.zeros(4)), (end, np.array([0., .4, 0., 0.]))]
        for t, q in rows:
            history.add(t, q, **_SOURCE)
        (_, interpolated), = _blocks(np.array([.025], np.float32), lo, rows)
        if valid:
            np.testing.assert_allclose(interpolated, [0., .2, 0., 0.], atol=3e-6)
            np.testing.assert_array_equal(interpolated, history.at(lo+.025, **_SOURCE))
        else:
            assert interpolated is None
            with pytest.raises(ValueError, match="gap"):
                history.at(lo+.025, **_SOURCE)


@pytest.mark.parametrize("period", [.04, .1])
def test_full_sweep_live_pair_and_archived_rays_use_the_same_motion(monkeypatch, period):
    stamps = [_T, _T + period]
    assert stamps[1] - stamps[0] < period - 2e-8
    tracker = Tracker(SimpleNamespace(digest="m"),
                      dict(calibration="m", T_BL=np.eye(4), baseline_m=None), "lidar")
    motion = np.eye(4)
    motion[0, 3] = .03
    # Isolate time support from the geometric estimator.
    monkeypatch.setattr(tracker, "_align", lambda *args: motion)
    for i, stamp in enumerate(stamps):
        offsets = np.linspace(0., period if not i else -period, 64, dtype=np.float32)
        frame = Observation(i, stamp, lidar=np.ones((64, 3), np.float32),
                            lidar_stamp=stamp, point_time_s=offsets)
        assert tracker.push(frame) is not None
    assert tracker.timed_scans == 2 and not tracker.failures
    for i, sample in enumerate((tracker.refs[0], tracker.last)):
        assert sample.frame.point_time_s[-1] == np.float32(period if not i else -period)
        assert sample.cloud[-1, 0] == pytest.approx(1.03 if not i else .97, abs=1e-14)
        # The recording stores the original DDS float32 values in float64.
        frame = Observation(i, stamps[i], lidar=sample.frame.lidar,
                            point_time_s=sample.frame.point_time_s.astype(float))
        hits, origins = map_rays(frame, np.eye(4), tracker.poses, stamps, i)
        np.testing.assert_allclose(hits[:, 0], sample.cloud[:, 0] + i*.03, atol=1e-14, rtol=0.)
        assert origins[-1, 0] == pytest.approx(.03 if not i else 0., abs=1e-14)


def test_rounded_full_sweep_retains_adjacent_motion_in_final_map():
    stamps = [_T, _T+.1, _T+.2]
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [0., .03, .11]
    frame = Observation(1, stamps[1], lidar=np.ones((3, 3)),
                        point_time_s=np.array([-.1, 0., .1], np.float32))
    hits, origins = map_rays(frame, np.eye(4), poses, stamps, 1)
    np.testing.assert_allclose(origins[:, 0], [0., .03, .11], atol=3e-7)
    np.testing.assert_allclose(hits, origins + 1., atol=1e-14)


def test_no_unix_allowance_without_matching_stamps_or_beyond_hard_limit():
    def check(stamps, offset, *, interval=None):
        return compensate([[0., 0., 1.]], [offset], body_from_lidar=np.eye(4),
                          previous_from_current=np.eye(4), interval_stamps=stamps,
                          interval_s=stamps[1]-stamps[0] if interval is None else interval)

    stamps = (_T, _T+.1)
    dt = stamps[1] - stamps[0]
    for endpoints, offset, interval in [
        (stamps, dt+np.spacing(_T)+2.1e-8, dt),
        (stamps, .1, .1),  # different from the supplied timestamps
        (None, .1, dt),
        ((1., 1.1), .1000001, None),
        ((_T, _T+.25), .2000001, None),
    ]:
        with pytest.raises(ValueError, match="motion (support|interval)"):
            check(endpoints, offset, interval=interval)
