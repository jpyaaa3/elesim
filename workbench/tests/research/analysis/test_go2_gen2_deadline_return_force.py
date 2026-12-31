import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_deadline_return_force import request, damper


@pytest.mark.parametrize("yaw",[0.,1.45,-1.5,np.pi])
def test_only_backward_request_changes(yaw):
    f=np.zeros(52)
    f[5]=yaw
    f[12:16]=35.
    axis=np.array([np.cos(yaw),np.sin(yaw)])
    left=np.array([-axis[1],axis[0]])
    f[6:8]=-.08*axis+.04*left
    before,after=request(f,1.),request(f,.5)
    assert after@axis==pytest.approx(.5*(before@axis))
    assert after@left==pytest.approx(before@left)
    f[12]=5.
    np.testing.assert_array_equal(request(f,.5),before)
    f[12]=35.
    f[6:8]*=-1.
    np.testing.assert_array_equal(request(f,.5),request(f,1.))


def test_caps_and_airborne():
    f=np.zeros(52)
    f[6:8]=[-10.,-10.]
    f[12:16]=[0.,10.,100.,10000.]
    out=damper(f,1.,np.full((4,3),90.)).reshape(4,3)
    assert not out[0].any()
    assert abs(out[1]).max()<=.53*.25*5/90.
    assert abs(out).max()==pytest.approx(.06)
