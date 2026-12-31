"""Checks for state/command exclusion and paired return interpretation."""
import pytest

from workbench.research.analysis.go2_robust_brake_transfer import (
    cross, paired_walk_change, samples, summary,
)


def row(gain, feature, cmd="WQ", head=3, noise=1):
    return dict(gain=gain, x=(feature,), cmd=cmd, head=head, noise=noise)


def test_excludes_same_command_and_all_held_observations():
    train = [row(100., 3.), row(100., 2., "WE"), row(-1., 4., "WE"),
             row(100., 5., "WE", 4)]
    held = [row(1., 1.), row(-1., 2., head=4)]
    predicted = cross(dict(a=train, b=held), ["a"], "b")
    assert predicted[0]["shared"] == predicted[0]["same_command"] == 1
    assert predicted[0]["support"] == 1 and not predicted[0]["on"]
    assert predicted[1]["on"]
    held[0]["gain"] *= -100
    assert not cross(dict(a=train, b=held), ["a"], "b")[0]["on"]


def test_unsupported_is_counted_but_never_a_correct_prediction():
    predictions = cross(dict(a=[row(1., 1.)], b=[row(-2., 2.)]), ["a"], "b")
    result = summary(predictions)["brake"]
    assert result["n"] == result["unsupported"] == 1
    assert result["correct"] == result["enabled"] == result["selected"] == 0
    assert result["always_on"] == -2.


def test_total_gain_does_not_hide_selected_losses():
    a = [row(2., 1., "WE")]
    b = [row(3., 2.), row(-1., 3.)]
    result = summary(cross(dict(a=a, b=b), ["a"], "b"))["brake"]
    assert result["enabled"] == result["selected"] == result["always_on"] == 2
    assert result["losses"] == result["correct"] == 1
    assert result["worst"] == -1


@pytest.mark.parametrize("training", [[], ["a", "a"], ["a", "b"]])
def test_rejects_bad_split(training):
    with pytest.raises(ValueError, match="fold leak"):
        cross({}, training, "b")


def test_shared_noise_alone_does_not_prove_same_intervention():
    with pytest.raises(ValueError, match="different intervention"):
        paired_walk_change([row(1., 1.)], [row(-1., 2., head=4)])
    result = paired_walk_change([row(1., 1.)], [row(-1., 2.)])
    assert result["brake"] == dict(pairs=1, sign_flips=1, same_input=0)


def test_unregistered_job_cannot_read_arbitrary_directory(tmp_path):
    with pytest.raises(KeyError):
        samples(tmp_path, "unknown")
