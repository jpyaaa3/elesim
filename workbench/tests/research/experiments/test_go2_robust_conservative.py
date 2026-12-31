import numpy as np
import pytest

from workbench.research.experiments.go2_robust_conservative import TICK, direction, improve, SHAPE


def test_insufficient_sample_is_off():
    vector = np.ones(SHAPE[1])
    for rows in ([], [(vector,1.,0.)]):
        weight,shift = direction(rows)
        assert not weight.any() and shift==0.


def test_jackknife_caps_one_large_rescue():
    vector = np.ones(SHAPE[1])
    w,shift = direction([(vector,50.,0.),(vector,-.01,0.)])
    assert shift>0 and vector@w<0.
    good,_ = direction([(vector,50.,0.),(vector,TICK,0.)])
    assert 0.<vector@good<.5


def test_logged_bound_and_symmetry_of_row_order():
    rng = np.random.default_rng(44)
    x = rng.uniform(-1.,1.,(6,SHAPE[1]))
    x[:,0] = 1.
    delta = rng.normal(size=6)
    rows = list(zip(x,delta,np.zeros(6)))
    y = delta/(TICK+abs(delta))
    w,shift = direction(rows)
    np.testing.assert_allclose(w,direction(rows[::-1])[0],atol=1e-12)
    for i in range(len(x)):
        a,b=np.delete(x,i,axis=0),np.delete(y,i)
        fit=np.linalg.solve(a.T@a+.5*np.eye(SHAPE[1]), a.T@b)
        assert (x@w <= x@fit+1e-12).all()
    assert shift>=0.


def test_incomplete_groups_and_invalid_bias_are_rejected():
    with pytest.raises(ValueError):
        improve([[]])
    with pytest.raises(ValueError):
        direction([(np.zeros(SHAPE[1]),1.,0.)]*2)
