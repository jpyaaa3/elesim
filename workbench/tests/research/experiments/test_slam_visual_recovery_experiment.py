"""Synthetic unit-depth wall with a 68-pixel gap and separate arm motion."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation
from workbench.research.experiments.slam.visual_recovery import Recovery, _register


@pytest.fixture(autouse=True, scope="module")
def _one_thread():
    before = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(before)


class _Wrist:
    digest = "test"

    def __call__(self, q):
        mount = np.eye(4)
        mount[0, 3] = q[0]
        return mount


def _frames(mode):
    k = np.array([[250., 0., 159.5], [0., 250., 119.5], [0., 0., 1.]])
    pixels = np.random.default_rng(24).integers(0, 256, (120, 260), np.uint8)
    wall = cv2.resize(pixels, (520, 240), interpolation=cv2.INTER_NEAREST)
    wall = cv2.cvtColor(cv2.GaussianBlur(wall, (3, 3), .8), cv2.COLOR_GRAY2BGR)
    for i in range(27):
        x = 4*i + i % 4
        image = wall[:, x:x+320].copy()
        depth = right = None
        if i < 10 or i == 26:
            if mode == "rgbd":
                depth = np.ones((240, 320), np.float32)
            else:
                right = wall[:, x+16:x+336].copy()
        q = np.array([i % 4 / 250., 0., 0., 0.])
        yield Observation(i, 1+i/15, q, image, k, depth, right,
                          right_K=k if right is not None else None)


def _tracker(mode):
    return Recovery(_Wrist(), dict(T_BL=None, calibration="test", baseline_m=.064), mode)


@pytest.mark.parametrize("mode", ["rgbd", "stereo"])
def test_recovery_requires_two_graph_edges_and_independent_tracks(mode):
    tracker = _tracker(mode)
    for frame in _frames(mode):
        if frame.seq == 26:
            proposal, veto = tracker._split()
            assert set(map(tuple, proposal.body)).isdisjoint(map(tuple, veto.body))
            assert len(proposal.body) + len(veto.body) == len(tracker._tracks.body)
        tracker.push(frame)
    assert tracker.seq == [*range(10), 26]
    recovery, = tracker.recoveries
    assert (recovery["previous_seq"], recovery["seq"]) == (9, 26)
    assert recovery["reserved_support"]["landmarks"] >= 24
    assert tracker.optimized()[-1, 0, 3] == pytest.approx(104/250, abs=.005)
    assert sorted(i for i, j in tracker.accepted_loops if j == 10) == [recovery["keyframe_seq"], 9]


@pytest.mark.parametrize("fault", ["blank", "missing", "no_keyframe", "bad_veto"])
def test_no_recovery_with_interrupted_or_contradictory_support(fault):
    tracker = _tracker("rgbd")
    for frame in _frames("rgbd"):
        if frame.seq == 16:
            if fault == "blank":
                frame = replace(frame, bgr=np.zeros_like(frame.bgr))
            if fault == "missing":
                frame = replace(frame, bgr=None, K=None)
            if fault == "no_keyframe":
                tracker.refs.clear()
        if fault == "bad_veto" and frame.seq == 26:
            tracker._follow(frame)
            # Perturb just the withheld landmarks. The proposal and both
            # original images remain consistent with the true camera pose.
            tracks = tracker._tracks
            reserved = [tuple(p) not in tracker._proposal for p in tracks.body]
            tracks.pixels[reserved, 0] += 6
            sample = tracker.sample(frame)
            with pytest.raises(ValueError, match="image tracks reject"):
                tracker._recover(sample, len(tracker.poses))
        else:
            tracker.push(frame)
    assert tracker.state == "lost" and tracker.seq == list(range(10))
    assert not tracker.recoveries and not tracker.loops and len(tracker.edges) == 9


def test_blank_reference_cannot_return_a_prior():
    tracker = _tracker("rgbd")
    first, second, *_ = _frames("rgbd")
    blank = tracker.sample(replace(first, bgr=np.zeros_like(first.bgr)))
    with pytest.raises(ValueError, match="no textured features"):
        _register(blank, tracker.sample(second), np.eye(4), None)
