"""Analytical checks for cloud filtering and visible front-surface recall."""
import json

import numpy as np
import pytest

from workbench.research.analysis.slam_cloud_quality import (
    _CASES, _front, _metrics, main, radius, score, statistical,
)


def test_neighbours_exclude_query_and_filtering_preserves_measurements():
    near = np.column_stack((np.arange(4)*.01, np.zeros((4, 2))))
    assert not len(radius(near[:3]))
    points = np.vstack((near, [5., 0., 0.]))
    np.testing.assert_array_equal(radius(points), near)
    cluster = np.column_stack((np.arange(21)*.001, np.zeros((21, 2))))
    np.testing.assert_array_equal(statistical(np.vstack((cluster, [5., 0., 0.]))), cluster)
    with pytest.raises(ValueError):
        statistical(cluster[:-1])


def test_visible_area_excludes_obstruction_and_tracks_deleted_surface():
    # The occluder blocks exactly the positive-Y half of the sample plate.
    boxes = np.array([[[-3., -3., -1.], [3., 3., 3.]],
                      [[.5, 0., -.2], [.6, .3, .3]],
                      [[.82, -.10, .10], [.86, .10, .14]]])
    centres, weights = _front(boxes, boxes[2:])
    assert np.all(centres[:, 1] < 0.) and weights.sum() == pytest.approx(.004)
    surfaces = dict(rim=(centres, weights))
    all_hits = _metrics(np.vstack((centres, [.72, -.05, .13])), boxes, surfaces)
    assert all_hits["rim"]["recall_2cm"] == pytest.approx(1.)
    assert all_hits["precision_2cm"] == pytest.approx(40/41)
    few_hits = _metrics(centres[:3], boxes, surfaces)
    assert few_hits["precision_2cm"] == 1.
    assert 0. < few_hits["rim"]["recall_2cm"] < 1.
    empty = _metrics(np.empty((0, 3)), boxes, surfaces)
    assert empty["rim"]["recall_2cm"] == 0. and empty["precision_2cm"] is None


def fixture(root, *, shifted=False, forged=False):
    for sub in ("lidar", "supported", "evaluation"):
        (root/sub).mkdir(parents=True)
    boxes = np.array([[[-3., -3., -1.], [3., 3., 3.]]]
                     + [[[.82, -.1, .1], [.86, .1, .14]]] * 15)
    poses = np.eye(4)[None]
    np.savez(root/"evaluation/truth.npz", bodies=poses, cameras=poses, boxes=boxes)
    poses[0, 1, 3] = 1.5
    points = np.column_stack((np.full(21, .82), 1.5 + np.linspace(-.1, .1, 21),
                              np.full(21, .12)))
    fields = dict(seq=[0], bodies=poses, cameras=poses, uncorrected_bodies=poses, timings_s=[8.])
    np.savez(root/"lidar/estimate.npz", points=points, **fields)
    poses[0, 0, 3] += int(shifted)
    np.savez(root/"supported/estimate.npz", points=points[:12]+int(forged), **fields)


def test_cli_no_truth_alignment_of_individual_points_or_odometry_timing(tmp_path):
    for name in _CASES:
        fixture(tmp_path/name)
    path = tmp_path/"results.json"
    main([str(tmp_path), str(path)])
    result = json.loads(path.read_text())
    for row in result["cases"].values():
        assert row["raw"]["p95_m"] == pytest.approx(0., abs=1e-12)
        assert row["supported"]["filter_s"] is None
        assert row["supported"]["points"] == 12
        assert row["supported"]["wall"]["recall_2cm"] < row["raw"]["wall"]["recall_2cm"]
    with pytest.raises(FileExistsError):
        main([str(tmp_path), str(path)])


@pytest.mark.parametrize("case", ["shifted", "forged"])
def test_different_trajectory_or_non_witness_point_refused(tmp_path, case):
    fixture(tmp_path, **{case: True})
    with pytest.raises(ValueError):
        score(tmp_path)
