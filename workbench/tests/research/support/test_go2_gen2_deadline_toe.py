from types import SimpleNamespace
import numpy as np
import pytest

from workbench.research.support.go2_gen2_deadline_toe import ToeRamp, MODES


@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("reflect",[True,False])
def test_supported_short_toe(mode,reflect):
    x=ToeRamp(mode)
    u=np.array([.85,0.,-.8])
    s=SimpleNamespace(rpy=np.zeros((1,3)),pos=np.zeros((1,3)),world_velocity=np.array([[.84,0,0]]),
                      loads=np.array([[111.,79.,40.,35.]]),feet=np.zeros((1,4,3)))
    s.feet[0,:2,0]=[.24,.07]
    if reflect:
        u[2]*=-1
        s.feet=s.feet[:,[1,0,3,2]]
        s.loads=s.loads[:,[1,0,3,2]]
    out=[]
    for t in range(25):
        nominal=u*(1-t/24.)**4.5
        a=x.apply(t,t,u,np.zeros(3),s,nominal)
        np.testing.assert_array_equal(a[1:],nominal[1:])
        out.append(a[0])
    assert out[0]==.85 and out[-1]==0. and np.max(np.diff(out))<=0
    assert out[2]>.8 and len(x.rows)==24 and len(x.rows[0])==19
    assert x.offset==(6 if mode=='diagonal' else 0)
    s.loads[0,2:]=0.
    for t in range(24):
        nominal=u*(1-t/24.)**4.5
        np.testing.assert_array_equal(x.apply(t,t,u,np.zeros(3),s,nominal),nominal)
