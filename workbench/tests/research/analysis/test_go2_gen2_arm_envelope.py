import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_arm_envelope import profile


def test_prescribed_velocity_keeps_bends_per_node():
    q=[[0.,0.,0.,0.],[.001,-.01,.002,-.001],[0.,0.,0.,0.]]
    result=profile(q,{"sim":[.2,2.,.25,.25],"native":[.2,2.,.5,1.]})
    np.testing.assert_allclose(result["peak"],[.1,1.,.2,.1])
    np.testing.assert_allclose(result["ratio"]["sim"],[.5,.5,.8,.4])
    np.testing.assert_allclose(result["ratio"]["native"],[.5,.5,.4,.1])


def test_bad_profile_cannot_be_reported():
    with pytest.raises(ValueError):
        profile(np.zeros((1,4)),{})
    with pytest.raises(ValueError):
        profile(np.zeros((3,4)),{"native":[1,1,1,0]})
