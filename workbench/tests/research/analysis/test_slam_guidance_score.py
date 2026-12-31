"""Depth completion can increase coverage while degrading precision."""
import json

import numpy as np
import pytest

from workbench.research.analysis.slam_guidance_score import score


def test_measured_filled_and_excluded_are_scored_separately():
    truth = np.array([[.3, .5, 1., 1.5, .1, 2., 0.]])
    sparse = np.array([[.31, 0., .9, 0., 0., 0., 0.]])
    result = score(truth, sparse, [[.31, .75, 0., 0., .35, 1.6, .4]])
    assert result["pixels"] == 4 and result["predictions"] == 2
    assert result["coverage"] == result["input_coverage"] == .5
    assert result["fill_fraction"] == .5
    assert result["precision_2cm"] == .5 and result["recall_2cm"] == .25
    assert result["median_m"] == pytest.approx(.13)
    assert result["p95_m"] == pytest.approx(.238)
    assert result["abs_rel"] == pytest.approx((.01/.3 + .25/.5)/2)
    assert result["p95_relative"] == pytest.approx(np.percentile([.01/.3, .25/.5], 95))
    assert result["filled"]["precision_2cm"] == 0.
    assert result["measured"]["removed"] == 1 and result["measured"]["changed"] == 0
    assert result["measured"]["precision_2cm"] == 1.
    for region in ("near", "far", "unknown"):
        assert result["excluded"][region+"_pixels"] == 1
        assert result["excluded"][region+"_fills"] == 1


@pytest.mark.parametrize("transpose", [False, True])
def test_false_bridges_include_smear_and_foreground_copy_only(transpose):
    truth = np.tile([.5, 1.], (5, 1))
    prediction = np.array([[.75, 1.], [.5, .5], [.3, 1.2], [0., 0.], [.49, .99]])
    if transpose:
        truth, prediction = truth.T, prediction.T
    result = score(truth, np.zeros_like(truth), prediction)
    edge = result["edges"]
    assert edge["pixels"] == 10 and edge["predictions"] == 8
    assert edge["false_bridge_pixels"] == 2 and edge["false_bridge_fraction"] == .25
    assert edge["intermediate_pixels"] == edge["opposite_surface_pixels"] == 1
    assert edge["precision_2cm"] == .5


def test_corner_counts_once_and_never_counts_a_measured_point_as_a_fill():
    truth = np.ones((3, 3))
    truth[1, 1] = .5
    sparse = truth.copy()
    sparse[1, 1] = 0.
    prediction = np.full_like(sparse, .75)
    result = score(truth, sparse, prediction)
    assert result["edges"]["false_bridge_pixels"] == result["edges"]["pixels"] == 1
    assert result["measured"]["changed"] == 8


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_inclusive_bounds_and_four_centimetre_step(dtype):
    truth = np.array([[.50, .54]], dtype)
    prediction = np.array([[.48, .56001]], dtype)
    result = score(truth, np.zeros_like(truth), prediction)
    assert result["edges"]["pixels"] == 0
    assert result["precision_2cm"] == .5
    limits = np.array([[.12, 1.6]], dtype)
    assert score(limits, limits, limits)["precision_2cm"] == 1.


def test_depth_restricted_holes_and_out_of_range_claims():
    truth = np.array([[.2, .5, .5, 1.5]])
    result = score(truth, [[0., .15, 0., 0.]], [[.5, .5, 0., 1.51]], near=.25, far=1.5)
    assert result["excluded"]["near_fills"] == 1
    assert result["excluded"]["out_of_range_inputs_on_valid_truth"] == 1
    assert result["filled"]["pixels"] == 2 and result["fill_fraction"] == 0.
    assert result["filled"]["precision_2cm"] == 0.


def test_unknown_is_neither_correct_nor_free_and_missing_claims_are_not_errors():
    blank = np.zeros((3, 3))
    result = score(blank, blank, np.ones_like(blank))
    assert result["excluded"]["unknown_predictions"] == 9
    assert result["coverage"] is result["precision_2cm"] is result["recall_2cm"] is None
    assert result["fill_fraction"] is result["abs_rel"] is None
    assert result["edges"]["false_bridge_fraction"] is None
    missing = score([[0., .8, .8]], [[0., 0., 0.]], [[0., 0., 0.]])
    assert missing["edges"]["pixels"] == 0
    assert missing["coverage"] == missing["recall_2cm"] == missing["fill_fraction"] == 0.
    assert missing["p95_m"] is None and missing["precision_2cm"] is None
    json.dumps([result, missing], allow_nan=False)


@pytest.mark.parametrize("bad", [[[np.nan]], [[np.inf]], [[-.2]], [[True]], [[1., 1.]], [1.], [[]]])
def test_malformed_images_are_rejected(bad):
    with pytest.raises(ValueError):
        score([[1.]], bad, [[1.]])


@pytest.mark.parametrize(("near", "far"), [(0., 1.), (1., .8), (.2, np.inf), (True, 2.)])
def test_invalid_ranges_are_rejected(near, far):
    with pytest.raises(ValueError):
        score([[1.]], [[1.]], [[1.]], near=near, far=far)
