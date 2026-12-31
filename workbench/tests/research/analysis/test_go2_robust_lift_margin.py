import numpy as np
import pytest
from workbench.research.analysis.go2_robust_lift_margin import margin
from workbench.research.experiments.go2_robust_tripod_drag import pair
from workbench.research.experiments.go2_robust_rear_damping import _arms_and_jacobian


def test_edge_projection_reflection_and_translation():
    r=np.zeros(59)
    feet=r[44:56].reshape(4,3)
    feet[:,:2]=[[.2,.15],[.2,-.15],[-.2,.15],[-.2,-.15]]
    r[3]=.3
    r[15]=.25
    original=margin(r,3,0)
    assert original['position_mm']==pytest.approx(0.)
    assert original['projected_mm']==pytest.approx(-.8*.25*np.sqrt(.3/9.81)*1000)
    r[15]*=-1
    r[1:3]=[3.,-2.]
    feet[:,:2]+=r[1:3]
    assert margin(r,2,1)==pytest.approx(original)


def test_moment_control_keeps_shear_and_respects_load():
    q=np.repeat([[0.],[.8],[-1.5]],4,axis=1)
    arms,j=_arms_and_jacobian(q)
    floor=np.array([55.,60.,70.,0.])
    plain,balanced=pair(q,np.zeros(3),1,floor,.2,True)
    def force(a):
        return np.linalg.solve(j.transpose(0,2,1),90.*a.reshape(3,4).T[...,None])[...,0]
    a,b=force(plain),force(balanced)
    np.testing.assert_allclose(a.sum(0),b.sum(0),atol=1.e-12)
    assert np.cross(arms,a).sum(0)[0]>0.
    np.testing.assert_allclose(np.cross(arms,b).sum(0),0.,atol=1.e-12)
    assert np.all(np.linalg.norm(b,axis=1)<=.06*np.maximum(floor-5.,0.)+1.e-12)
    floor[0]=4.
    assert pair(q,np.zeros(3),1,floor,.2,True) is None


@pytest.mark.parametrize('sign',[1,-1])
def test_release_symmetry_and_monotone_axes(sign):
    from workbench.research.experiments.go2_robust_lateral_ramp import engage, reference
    last=np.array([0.,.385*sign,.815*sign])
    pose=np.array([-.08*sign,.01,np.pi/2])
    velocity=np.array([-.31*sign,0.,0.])
    assert engage(last,pose,velocity)
    assert not engage(last,pose,-velocity)
    assert not engage(last,-pose,velocity)
    assert not engage(last,pose*[0.,1.,1.],velocity)
    for mode in ('lateral','yaw','both'):
        profile=np.array([reference(last,k,mode) for k in range(26)])
        np.testing.assert_array_equal(profile[0],last)
        assert not profile[24:].any()
        assert np.all(np.diff(abs(profile),axis=0)<=0.)
        assert profile[12,1]==last[1]*(.5 if mode=='yaw' else .25)
        assert profile[12,2]==last[2]*(.5 if mode=='lateral' else .25)
