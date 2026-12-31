import numpy as np
import pytest

from workbench.research.analysis.go2_robust_conservative_fit import (
    SHAPE, approve, measure, score, update,
)


def row(**kw):
    return dict(dict(head=1, block=0, x=np.ones(SHAPE[1]), loss=False,
                     rescue=False, walk=.1, total=.3, tracking=-.2), **kw)


def test_single_outlier_cannot_dominate():
    assert not approve([row(total=1e7), row(total=-.1), row(total=-.1)])
    assert np.array_equal(update([row()] * 4), update([row()] * 3 + [row(total=1e9)]))


def test_tracking_or_safety_veto():
    assert not approve([row()] * 3 + [row(loss=True)])
    assert not approve([row(tracking=.001)] * 6)
    assert not approve([row(walk=-.01)] * 5)
    assert approve([row(block=1, walk=0, tracking=0)] * 4)


def test_delete_one_preserves_strict_majority():
    assert not approve([row()] * 2 + [row(total=-1)])
    assert approve([row()] * 3 + [row(total=-1)])
    with pytest.raises(ValueError, match="mixed phase"):
        update([row(), row(block=1)])


def test_unsupported_head_stays_off():
    w = update([row()] * 4)
    result = score(w, [row(head=2), row(loss=True)])
    assert result["selected"] == result["loss"] == 1
    assert result["available"] == 2


def test_measured_motion():
    rows = np.zeros((571, 59))
    rows[:, 1] = np.arange(571) * .008
    rows[:, 3] = .3
    rows[-100:, 9] = 1
    cmd = np.array([.8, 0., 0.])
    error, passed = measure(rows, cmd, 350)
    assert passed and error < 1e-7
    rows[-100, 9] = 0
    assert not measure(rows, cmd, 350)[1]
    rows[-100, 9] = 1
    rows[200, 5] = 10.01
    assert not measure(rows, cmd, 350)[1]
