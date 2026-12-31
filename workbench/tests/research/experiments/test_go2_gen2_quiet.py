import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_quiet import penalties,early_cost


def test_four_support_braking():
    r=np.zeros((220,59))
    r[:,10:14]=45.
    assert not early_cost(r).any()
    r[80:85,19]=.096
    slow=early_cost(r)
    assert slow.sum()==pytest.approx(5*.04*(1.2-.5))
    r[80:85,19]=.22
    large=early_cost(r)
    assert large.sum()>slow.sum()
    r[80:85,19]=0.
    r[80:85,10]=5.
    assert early_cost(r).sum()>=large.sum()
    r[:,10]=45.
    r[80:100,14]=.04
    assert early_cost(r).sum()>large.sum()
    r[120:,14]=.1
    assert not early_cost(r)[120:].any()


def test_clock_restart_and_truncation():
    r=np.zeros((250,59))
    r[:10,56]=.8
    r[211:213,57]=.35
    r[:,10:14]=45.
    r[[10,11,130,131,213,214],17]=.24
    assert list(np.flatnonzero(penalties(r)))==[10,129,213]
    np.testing.assert_equal(penalties(r[:52]),penalties(r)[:51])
    with pytest.raises(ValueError):
        penalties(r[:,:58])
