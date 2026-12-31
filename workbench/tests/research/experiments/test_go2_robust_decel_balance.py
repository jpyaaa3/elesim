import numpy as np
import pytest

from workbench.research.experiments.go2_robust_decel_balance import proposal
from workbench.research.analysis.go2_robust_support_probe import verify_force
from workbench.research.experiments.go2_robust_control import LEG_ORDER


def fixture():
    x=np.zeros(52)
    x[3:12]=[.09,-.07,.4,.12,-.09,0.,.3,.1,-.1]
    x[12:16]=[85.,0.,0.,90.]
    x[16:28]=np.repeat([.02,.77,-1.55],4)
    return x


@pytest.mark.parametrize('age',[11,24,25,50])
def test_outside_force_window(age):
    x=fixture()
    assert proposal(100,age,x,x,99,98) is None


def test_delivered_support_only():
    x=fixture()
    assert proposal(101,12,x,x,100,99) is None
    assert proposal(100,13,x,x,99,99) is None
    y=x.copy()
    y[12]=140.
    assert proposal(100,13,x,y,98,97) is None
    delta,f,m,d=proposal(100,13,x,x,98,97)
    assert 0<abs(delta).max()<=.00900001 and m@d>0
    assert not f[1:3].any()
    verify_force(x,x,2,'transfer',delta[LEG_ORDER]*20/90,f,m)
