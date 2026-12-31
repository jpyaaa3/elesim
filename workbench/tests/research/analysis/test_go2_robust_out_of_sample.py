"""Hand-calculated counterfactual checks independent of any training directory."""
import numpy as np
import pytest

from workbench.research.analysis.go2_robust_out_of_sample import evaluate, fold, predict


def row(walk, brake, feature=1., head=0):
    return dict(head=head, observation=[feature], walk=walk, brake=brake, total=walk+brake)


def test_held_out_returns_never_enter_the_fit():
    train = [row(1, -5), row(2, -2, 2)]
    a = predict(train, [row(-100, 200, .5), row(50, 5, .5), row(3, 4, .5, 1)])
    np.testing.assert_allclose(a, [[5/11, -4/11], [5/11, -4/11], [0., 0.]])


def test_reversal_and_held_out_loss_are_separate():
    data = dict(a=[row(-1, 4), row(2, -3, head=1)],
                b=[row(-3, -1), row(5, 2, head=1)])
    result = fold(data, ["a"], "b")
    assert result["different_choices"] == 2
    assert result["total"]["walk_losses"] == 1
    assert result["total"]["worst"] == -4
    assert result["total"]["walk"] == -3
    assert result["walk"]["total"] == 7
    assert result["both"]["selected"] == 0
    assert result["total_by_head"]["forward_turn/launch"]["total"] == -4


def test_shared_head_and_observation_removed_from_training_only():
    data = dict(a=[row(1, 1), row(2, 1, head=1)], b=[row(1, 1), row(2, -2, 2, 1)])
    result = fold(data, ["a"], "b", purge=True)
    assert result["shared_before_purge"] == result["unsupported"] == 1
    assert (result["n_train"], result["n_test"]) == (1, 2)
    assert result["total"]["selected"] == 1
    assert result["total"]["total"] == 0
    all_shared = fold(dict(a=[row(1, 1)], b=[row(1, 1)]), ["a"], "b", purge=True)
    assert all_shared["n_train"] == all_shared["total"]["selected"] == 0


@pytest.mark.parametrize("training", [[], ["a", "a"], ["a", "b"]])
def test_no_empty_duplicate_or_leaked_folds(training):
    with pytest.raises(ValueError):
        fold(dict(a=[row(1, 1)], b=[row(1, 1)]), training, "b")


def test_unregistered_report_rejected_before_credit_reads(tmp_path):
    folder = tmp_path/"ct01/checks"
    folder.mkdir(parents=True)
    (folder/"training.json").write_text("{}")
    with pytest.raises(ValueError, match="changed training evidence"):
        evaluate(tmp_path)
