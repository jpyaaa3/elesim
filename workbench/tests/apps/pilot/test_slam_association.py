"""Vetted image instance IDs are local to a view and never imply topology."""
import numpy as np
import pytest

from elesim_pilot.slam.association import mask_consensus


def view(x, ids):
    return (np.array([x, 0., 0.]), np.asarray(ids))


def test_joint_denominator_ignores_abstentions_and_cross_view_label_reuse():
    pairs = np.array([[0, 1], [0, 2], [1, 2], [0, 3]])
    views = [view(0., [7, 7, 0, 0]), view(.1, [3, 3, 7, 0]), view(.2, [8, 8, 8, 0]),
             view(.3, [0, 0, 3, 0]), view(.4, [1, 0, 1, 0])]
    for a in (pairs, *(array for pair in views for array in pair)):
        a.flags.writeable = False
    result = mask_consensus(pairs, iter(views))
    np.testing.assert_array_equal(result.joint, [3, 3, 2, 0])
    np.testing.assert_array_equal(result.same, [3, 2, 1, 0])
    np.testing.assert_allclose(result.fraction, [1., 2/3, .5, 0.])
    np.testing.assert_array_equal(result.accepted, [True, False, False, False])


def test_no_transitive_merge_at_inclusive_eighty_percent():
    # AB and BC reach four out of five. AC stays separate on its own votes.
    views = [view(i, [i+1]*3) for i in range(3)]
    views += [view(3., [3, 3, 9]), view(4., [7, 2, 2])]
    pairs = [[0, 1], [1, 2], [0, 2], [2, 0]]
    result = mask_consensus(pairs, views)
    np.testing.assert_array_equal(result.same, [4, 4, 3, 3])
    np.testing.assert_allclose(result.fraction, [.8, .8, .6, .6])
    np.testing.assert_array_equal(result.accepted, [True, True, False, False])
    assert not mask_consensus(pairs, views, min_fraction=.81).accepted.any()


def test_nearby_cameras_use_first_joint_vote_per_pair_even_after_revisit():
    views = [view(0., [1, 2, 0]), view(.005, [3, 3, 3]), view(.1, [2, 2, 2]),
             view(.2, [9, 9, 9]), view(.002, [7, 7, 7])]
    result = mask_consensus([[0, 1], [1, 2]], views)
    np.testing.assert_array_equal(result.joint, [3, 3])
    np.testing.assert_array_equal(result.same, [2, 3])
    np.testing.assert_array_equal(result.accepted, [False, True])
    # With a finer baseline all five centres are distinct.
    assert mask_consensus([[0, 1]], views, min_baseline_m=.001).accepted[0]


def test_both_words_retain_prior_votes_and_bound_the_view_stream():
    def views():
        for i in range(128):
            yield view(i if i != 127 else 63, [1, 1, int(i >= 64)])

    result = mask_consensus([[0, 1], [0, 2]], views())
    np.testing.assert_array_equal(result.joint, [127, 64])
    assert result.accepted.all()
    duplicates = [view(0., [1, 1])] * 128
    assert mask_consensus([[0, 1]], duplicates).joint[0] == 1
    with pytest.raises(ValueError, match="too many"):
        mask_consensus([[0, 1]], duplicates + duplicates[:1])


def test_no_votes_and_no_proposals():
    result = mask_consensus([[0, 1]], [])
    assert result.fraction[0] == result.joint[0] == 0 and not result.accepted[0]
    assert not mask_consensus(np.empty((0, 2), int), [view(.1, [1, 2])]).accepted.size


@pytest.mark.parametrize("pairs", [
    [0, 1], [[0, 1, 2]], [[-1, 0]], [[1, 1]], [[.0, 1.]], [[False, True]],
    [[0, 2]], np.broadcast_to([0, 1], (500_001, 2)),
])
def test_reject_invalid_or_oversized_proposals(pairs):
    with pytest.raises(ValueError):
        mask_consensus(pairs, [view(0., [2, 3])])


@pytest.mark.parametrize("views", [
    [([0., 1.], [1, 2])], [view(np.nan, [1, 2])], [view(0., [-1, 2])],
    [view(0., [1., 2.])], [view(0., [True, False])], [view(0., [[1], [2]])],
    [view(0., [1, 1, 1]), view(.1, [1, 1])],
    [view(0., np.broadcast_to(1, (1_000_001,)))],
])
def test_reject_bad_masks_and_camera_centres(views):
    with pytest.raises(ValueError):
        mask_consensus([[0, 1]], views)


@pytest.mark.parametrize("kwargs", [
    dict(min_views=0), dict(min_views=129), dict(min_views=True),
    dict(min_fraction=0.), dict(min_fraction=1.1), dict(min_fraction=np.nan),
    dict(min_baseline_m=0.), dict(min_baseline_m=np.inf), dict(min_baseline_m=True),
])
def test_invalid_thresholds(kwargs):
    with pytest.raises(ValueError):
        mask_consensus([[0, 1]], [], **kwargs)
