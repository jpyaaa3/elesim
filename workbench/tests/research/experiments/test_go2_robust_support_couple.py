import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_support_couple import couple, request
from workbench.research.analysis.go2_robust_support_probe import verify_force
from workbench.research.analysis.go2_robust_support_bound import bound


def sample():
    x = np.zeros(52)
    x[3:12] = [.09,-.07,.4,.12,-.09,0.,.3,.1,-.1]
    x[12:16] = [85.,0.,0.,90.]
    x[16:28] = np.repeat([.02,.77,-1.55],4)
    x[40:] = [.2,.1,0.,.2,-.1,0.,-.2,.1,0.,-.2,-.1,0.]
    return x


def test_decline_and_swing_foot():
    x = sample()
    high = x.copy()
    high[12] = 140.
    assert request(6,'transfer',x,high,4,3) is None
    assert request(6,'place_FL',x,x,4,3) is None
    assert request(6,'hold',x,x,4,3) is None
    assert request(6,'place_RL',x,x,4,4) is None
    assert request(6,'place_RL',x,x,4,2) is None
    assert request(6,'place_RL',x,x,4,3) is not None
    x[13:15] = 35.
    assert request(6,'place_RL',x,x,4,3) is None


def test_force_check_and_support_bound():
    x=sample()
    d,f,m=request(8,'transfer',x,x,7,6)
    verify_force(x,x,1,'transfer',d,f,m)
    np.testing.assert_array_equal(f[[1,2]],0.)
    demand=20*x[3:5]+x[9:11]*[2.,3.5]
    assert 0 < m@demand/(demand@demand) <= bound(x,x,'transfer',1,demand)+1.e-9
    with pytest.raises(ValueError):
        verify_force(x,x,1,'transfer',d,f+1.,m)


def test_world_rotation_and_vertical_balance():
    x=sample()
    y=x.copy()
    y[5]+=1.
    y[6:9]=Rotation.from_euler('z',1.).apply(x[6:9])
    for a,b in zip(request(3,'transfer',x,x,3,2),request(3,'transfer',y,y,3,2),strict=True):
        np.testing.assert_allclose(a,b,atol=1.e-10)
    _,force,_,_=couple(3,'transfer',x,x,3,2)
    assert abs(force.sum())<1.e-9
