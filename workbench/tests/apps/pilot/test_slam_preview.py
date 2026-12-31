"""Live and finalized SLAM paths respect raw capture gaps at every scale."""
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.preview import Preview, trajectory


def _views(root, stamps):
    bodies = np.repeat(np.eye(4)[None], len(stamps), axis=0)
    bodies[:, 0, 3] = np.arange(len(stamps)) * .01
    frame = SimpleNamespace(bgr=None, q=None)
    sample = SimpleNamespace(frame=frame, depth=None, mount=None)
    points = np.array([[.1, .2, .3]])
    tracker = SimpleNamespace(last=sample, poses=list(bodies), gravity={}, stamps=list(stamps),
                              rays=lambda *args, **kwargs: (points, None))
    live = Preview().update(tracker)
    np.savez(root / "estimate.npz", bodies=bodies, points=points)
    np.savez(root / "rays.npz", timestamps=stamps)
    final = Preview.final(root, frame)
    assert final == live
    return live


def test_gap_begins_at_first_pose_after_one_second_window(tmp_path):
    view = _views(tmp_path, [1., 2., 3.001, 3.5, 6.])
    assert view["path_breaks"] == [2, 4]
    assert view["path"] == [[i / 100, 0., 0.] for i in range(5)]
    assert view["pose"] == [.04, 0., 0., 0.]


def test_long_continuous_track_keeps_legacy_path_without_false_breaks(tmp_path):
    # Retained poses are two seconds apart. Raw intervals are only 0.5 s.
    view = _views(tmp_path, np.arange(1021) * .5 + 1.)
    assert "path_breaks" not in view
    assert view["path"] == [[i / 100, 0., 0.] for i in range(0, 1021, 4)]


def test_decimation_collapses_gaps_that_skip_a_whole_segment(tmp_path):
    stamps = np.arange(1021) * .5 + 1.
    for i in (5, 6, 16, 1020):
        stamps[i:] += 1.
    view = _views(tmp_path, stamps)
    assert len(view["path"]) == 256
    assert view["path_breaks"] == [2, 4, 255]


def test_all_edges_may_be_broken_but_metadata_stays_bounded(tmp_path):
    view = _views(tmp_path, np.arange(1021) * 2. + 1.)
    assert view["path_breaks"] == list(range(1, 256))


@pytest.mark.parametrize("stamps", [[1.], [1., np.nan, 2.], [3, 2, 1], [1, 1, 2], ["1", "2", "3"]])
def test_invalid_timeline_keeps_poses_without_claiming_continuity(stamps):
    view = trajectory(np.repeat(np.eye(4)[None], 3, axis=0), None, SimpleNamespace(bgr=None), stamps)
    assert view["path_breaks"] == [1, 2] and len(view["path"]) == 3
