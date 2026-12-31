import numpy as np
import pytest

from workbench.research.analysis.go2_robust_local_credit import estimates


def test_far_extrapolation_cannot_trigger_local_choice():
    X=np.array([[1.,0.],[1.,1.],[1.,2.]])
    y=np.array([1.,2.,3.])
    s=estimates(np.array([1.,10.]),X,y,np.zeros(2))
    assert s['outside'] and not s['stable']
    assert 1.<=s['local']<=3.


def test_one_outlier_cannot_trigger_local_choice():
    X=np.ones((4,1))
    x=np.ones(1)
    s=estimates(x,X,np.array([50.,-1.,-1.,-1.]),np.zeros(1))
    assert s['local']>0 and not s['stable']
    assert estimates(x,X,np.ones(4),np.zeros(1))['stable']
    with pytest.raises(ValueError):
        estimates(x,X,np.full(4,np.nan),np.zeros(1))
