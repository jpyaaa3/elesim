"""A large shift with wrist rotation across an otherwise continuous image chain."""
from contextlib import nullcontext
from copy import deepcopy

import cv2
import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation
from elesim_pilot.slam.tracker import Tracker


class _Wrist:
    digest = "test"

    def __call__(self, q):
        mount = np.eye(4)
        c, s = np.cos(q[0]), np.sin(q[0])
        mount[:2, :2] = [[c, -s], [s, c]]
        return mount


def _frames(mode):
    # Rigid one-metre wall. Body moves in X while the wrist rolls
    # independently. Right observations are offset along optical X.
    k = np.array([[250., 0., 159.5], [0., 250., 119.5], [0., 0., 1.]])
    pixels = np.random.default_rng(24).integers(0, 256, (200, 320), np.uint8)
    wall = cv2.resize(pixels, (640, 400), interpolation=cv2.INTER_NEAREST)
    wall = cv2.cvtColor(cv2.GaussianBlur(wall, (3, 3), .8), cv2.COLOR_GRAY2BGR)
    for i in range(28):
        q = np.array([.01 * i, 0., 0., 0.])
        warp = cv2.getRotationMatrix2D((159.5, 119.5), np.degrees(q[0]), 1.)
        warp[:, 2] -= warp[:, :2] @ [80 + 4 * i, 80]
        image = cv2.warpAffine(wall, warp, (320, 240))
        depth = right = None
        if i < 10 or i >= 26:
            if mode == "rgbd":
                depth = np.ones((240, 320), np.float32)
            else:
                warp[0, 2] -= 16
                right = cv2.warpAffine(wall, warp, (320, 240))
        yield Observation(i, 1 + i / 15, q, image, k, depth, right,
                          right_K=k if right is not None else None)


def _tracker(mode):
    return Tracker(_Wrist(), dict(T_BL=None, calibration="test", baseline_m=.064), mode)


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    before = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        yield
    finally:
        cv2.setNumThreads(before)


@pytest.fixture(scope="module")
def interrupted():
    tracker = _tracker("rgbd")
    frames = list(_frames("rgbd"))
    for frame in frames[:26]:
        tracker.push(frame)
    assert tracker.state == "lost" and tracker.seq == list(range(10))
    return tracker, frames[26:]


@pytest.mark.parametrize(("mode", "live"), [("rgbd", False), ("stereo", True)])
def test_derotated_fit_checks_both_anchors_and_resumes_normal_odometry(mode, live):
    tracker = _tracker(mode)
    with tracker.live_tracking() if live else nullcontext():
        for frame in _frames(mode):
            tracker.push(frame)
    assert tracker.seq == [*range(10), 26, 27]
    recovery, = tracker.recoveries
    assert (recovery["previous_seq"], recovery["seq"]) == (9, 26)
    assert recovery["reserved_support"]["landmarks"] >= 24
    poses = tracker.optimized()
    assert sorted(i for i, j in tracker.accepted_loops if j == 10) == [recovery["keyframe_seq"], 9]
    expected = np.eye(4)
    expected[0, 3] = 108 / 250
    np.testing.assert_allclose(poses[-1], expected, atol=.006)


def test_proposal_and_veto_keep_the_same_ids_after_landmark_loss(interrupted):
    tracker, (frame, _) = deepcopy(interrupted)
    tracker._follow(frame)
    tracks = tracker._tracks
    assert len(tracks.ids) < tracks.initial
    proposal, reserved = tracks.split()
    np.testing.assert_array_equal(proposal.ids, tracks.ids[tracks.ids % 2 == 0])
    np.testing.assert_array_equal(reserved.ids, tracks.ids[tracks.ids % 2 == 1])
    # Corrupt 40% of just the withheld tracks. The ordinary check across all
    # landmarks still passes and the proposal is unchanged.
    sample = tracker.sample(frame)
    delta = proposal.body_prior(sample.mount)
    idx = np.flatnonzero(tracks.ids % 2)
    tracks.pixels[idx[:len(idx)*2//5], 0] += 6
    tracks.verify(delta, sample.mount)
    original, bad = tracks.split()
    np.testing.assert_array_equal(original.pixels, proposal.pixels)
    with pytest.raises(ValueError, match="image tracks reject"):
        bad.verify(delta, sample.mount)
    with pytest.raises(ValueError, match="image tracks reject"):
        tracker._recover(sample, len(tracker.poses))
    assert not tracker.recoveries and not tracker.loops and len(tracker.edges) == 9


def test_missing_anchor_rejects_then_retries_from_identity(interrupted, monkeypatch):
    tracker, (frame, nxt) = deepcopy(interrupted)
    refs, tracker.refs = tracker.refs, {}
    assert tracker.push(frame) is None
    assert "second keyframe" in tracker.failures[-1][1]
    assert not tracker.recoveries and not tracker.loops and len(tracker.edges) == 9
    tracker.refs = refs
    calls = []
    align = tracker._align

    def record(a, b, prior):
        calls.append(prior.copy())
        return align(a, b, prior)

    monkeypatch.setattr(tracker, "_align", record)
    assert tracker.push(nxt) is not None
    np.testing.assert_array_equal(calls[0], np.eye(4))
    assert tracker.recoveries[0]["seq"] == 27


@pytest.mark.parametrize("reason", ["insufficient bidirectional image overlap",
                                    "insufficient PnP consensus",
                                    "inconsistent forward and reverse registration"])
def test_ordinary_rejections_even_with_same_message_never_start_retry(interrupted, monkeypatch, reason):
    tracker, (frame, _) = deepcopy(interrupted)

    def reject(*args):
        raise ValueError(reason)

    monkeypatch.setattr(tracker, "_align", reject)
    monkeypatch.setattr(tracker._tracks, "split", lambda: pytest.fail("unexpected fallback"))
    assert tracker.push(frame) is None
    assert tracker.failures[-1] == (26, reason)
    assert not tracker.recoveries and not tracker.loops
