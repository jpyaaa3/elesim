import numpy as np
import pytest

from workbench.research.analysis.go2_robust_choice_transfer import evaluate
from workbench.research.experiments import go2_robust_context as ctx


def test_action_sign_is_evaluated_on_logged_choice_only():
    weights = np.zeros(ctx.SHAPE)
    weights[0, 0] = 1.
    x = np.eye(1, ctx.SHAPE[1])[0]
    rows = [[(x, 3., 99.), (x, -5., 50.), (-x, -2., -1.), (-x, 0., 11.)]]
    report, = evaluate(rows, dict(on=weights, off=weights*0))
    assert report['n'] == 3 and report['positive'] == 1
    assert report['models']['on'] == dict(enabled=2, correct=2, gain=-2., regret=5.)
    assert report['models']['off'] == dict(enabled=0, correct=2, gain=0., regret=3.)


def test_family_and_transfer_head_are_separate():
    weights = np.zeros(ctx.SHAPE)
    weights[-1, 0] = 1.
    rows = [[] for _ in weights]
    rows[-1].append((np.ones(ctx.SHAPE[1]), 1., 0.))
    row, = evaluate(rows, dict(actor=weights))
    assert row['family'] == 'lateral_opposite'
    assert row['action'] == 'translate_transfer'
    assert row['models']['actor']['gain'] == pytest.approx(1.)
