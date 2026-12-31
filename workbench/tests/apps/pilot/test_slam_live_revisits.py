"""Revisit workers may read frozen checks, only capture may change the graph."""
from dataclasses import replace
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.graph import Edge
from elesim_pilot.slam.recording import Observation
from elesim_pilot.slam.tracker import Tracker


def _tracker(mode="lidar"):
    return Tracker(SimpleNamespace(digest="x"), dict(T_BL=np.eye(4), calibration="x", baseline_m=None),
                   mode, loop_gap=5)


def _frame(i):
    points = np.random.default_rng(0).uniform(-1., 1., (900, 3))
    for j in range(3):
        points[j::3, j] = 1.
    return Observation(i, 1. + i*.1, lidar=points.astype(np.float32))


def test_replaced_sample_does_not_reuse_planes():
    raw = _tracker().sample(_frame(0))
    before = raw.icp
    corrected = replace(raw, cloud=raw.cloud + .05)
    assert raw.icp is before and corrected.icp is not before
    np.testing.assert_array_equal(corrected.icp.xyz, corrected.cloud)


def test_delayed_revisit_does_not_stop_capture_or_reorder_graph(monkeypatch):
    tracker, replay = _tracker(), _tracker()
    entered, release = Event(), Event()
    owner = get_ident()
    match = tracker._match_revisit

    def delayed(sample, idx, checks):
        assert get_ident() != owner
        entered.set()
        assert release.wait(5)
        return match(sample, idx, checks)

    monkeypatch.setattr(tracker, "_match_revisit", delayed)
    with tracker.live_tracking():
        try:
            for i in range(6):
                assert tracker.push(_frame(i)) is not None
            assert entered.wait(3)
            assert tracker.push(_frame(6)) is not None
            assert not tracker.loops and len(tracker.edges) == 6
            tracker.refs.clear()  # Must not change the job already submitted.
        finally:
            release.set()
    assert tracker._worker is None and tracker._pending is None
    for i in range(7):
        replay.push(_frame(i))
    assert tracker.loops == replay.loops == [(0, 5)]
    assert [(e.i, e.j, e.loop) for e in tracker.edges] == [(e.i, e.j, e.loop) for e in replay.edges]
    np.testing.assert_array_equal(tracker.optimized(), replay.optimized())


def test_collects_previous_job_before_another_submit_or_recovery(monkeypatch):
    tracker = _tracker()
    monkeypatch.setattr(tracker, "_align", lambda *args: np.eye(4))
    events = []

    def match(sample, idx, checks):
        events.append(("match", idx))
        return Edge(checks[0][0], idx, np.eye(4), loop=True)

    monkeypatch.setattr(tracker, "_match_revisit", match)
    original = tracker._collect

    def observe(*, wait=True):
        original(wait=wait)
        if tracker.loops:
            events.append(("commit", tracker.loops[-1][1]))

    monkeypatch.setattr(tracker, "_collect", observe)
    with tracker.live_tracking():
        for i in range(11):
            tracker.push(_frame(i))
        assert tracker.push(_frame(25)) is None
        assert tracker._pending is None
        assert [j for _, j in tracker.loops] == [5, 10]
    assert events.index(("commit", 5)) < events.index(("match", 10))


def test_no_worker_error_hidden_by_last_observation(monkeypatch):
    tracker = _tracker()
    monkeypatch.setattr(tracker, "_align", lambda *args: np.eye(4))

    def fail(*args):
        raise ValueError("background failure")

    monkeypatch.setattr(tracker, "_match_revisit", fail)
    with pytest.raises(ValueError, match="background failure"), tracker.live_tracking():
        for i in range(6):
            tracker.push(_frame(i))
    assert tracker._worker is None and tracker._pending is None
    assert not tracker.loops and not tracker.failures


def test_capture_error_joins_and_discards_pending_result(monkeypatch):
    tracker = _tracker()
    monkeypatch.setattr(tracker, "_align", lambda *args: np.eye(4))
    done = Event()

    def match(*args):
        done.set()
        return Edge(0, 5, np.eye(4), loop=True)

    monkeypatch.setattr(tracker, "_match_revisit", match)
    with pytest.raises(OSError), tracker.live_tracking():
        for i in range(6):
            tracker.push(_frame(i))
        raise OSError("capture failed")
    assert done.is_set()
    assert not tracker.loops and tracker._worker is None and tracker._pending is None


@pytest.mark.parametrize("mode", ["rgbd", "stereo", "fixed"])
def test_visual_modes_never_submit_a_plane_fit(mode):
    tracker = _tracker(mode)
    with tracker.live_tracking():
        tracker._prefetch(SimpleNamespace(frame=_frame(0)))
        assert tracker._preparing is None
        if mode == "fixed":
            assert tracker._worker is None


def test_prefetch_skips_busy_worker_and_never_changes_registration(monkeypatch):
    from elesim_pilot.slam import tracker as module

    entered, release = Event(), Event()
    calls = []

    def delayed(cloud):
        calls.append(cloud)
        entered.set()
        assert release.wait(4)

    monkeypatch.setattr(module, "_prepare_reference", delayed)
    tracker = _tracker()
    with tracker.live_tracking():
        try:
            assert tracker.push(_frame(0)) is not None
            first = tracker.last.icp
            assert entered.wait(2)
            assert tracker.push(_frame(1)) is not None
            assert tracker.last.icp is not first
        finally:
            release.set()
    assert calls == [first] and tracker._preparing is None


def test_no_raw_prefetch_or_early_rejection_of_degenerate_source():
    tracker = _tracker()
    with tracker.live_tracking():
        assert tracker.push(replace(_frame(0), point_time_s=np.zeros(900))) is not None
        assert tracker._preparing is None
    tracker = _tracker()
    flat = np.zeros((100, 3), dtype=np.float32)
    with tracker.live_tracking():
        assert tracker.push(replace(_frame(0), lidar=flat)) is not None
        assert tracker.push(_frame(1)) is None
    assert "planar" in tracker.failures[-1][1]


@pytest.mark.parametrize("mode", ["rgbd", "stereo", "lidar"])
@pytest.mark.parametrize("failure", ["forward", "reverse", "both", "none"])
def test_parallel_recovery_joins_reverse_and_keeps_first_failure(monkeypatch, mode, failure):
    tracker = _tracker(mode)
    forward, reverse, joined = Event(), Event(), Event()
    owner = get_ident()

    def match(source, target, guess):
        if source == "old":
            assert get_ident() == owner
            forward.set()
            assert reverse.wait(3)
            if failure in ("forward", "both"):
                raise ValueError("forward failed")
        else:
            assert get_ident() != owner
            try:
                reverse.set()
                assert forward.wait(3)
                if failure in ("reverse", "both"):
                    raise ValueError("reverse failed")
            finally:
                joined.set()
        return guess

    monkeypatch.setattr(tracker, "_align", match)
    prior = np.eye(4)
    prior[0, 3] = .1
    with tracker.live_tracking():
        if failure == "none":
            fwd, rev = tracker._bidirectional("old", "new", prior, recovery=True)
            np.testing.assert_array_equal(fwd, prior)
            np.testing.assert_array_equal(rev, np.linalg.inv(prior))
        else:
            with pytest.raises(ValueError, match="reverse" if failure == "reverse" else "forward"):
                tracker._bidirectional("old", "new", prior, recovery=True)
        assert joined.is_set()
