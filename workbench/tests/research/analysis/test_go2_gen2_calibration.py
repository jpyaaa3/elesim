import hashlib
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from workbench.research.analysis.go2_gen2_calibration import body_properties, friction
from workbench.research.experiments.go2_gen2_payload import MODEL
from workbench.research.experiments.go2_gen2_static import check_xml
from workbench.research.support.go2_gen2_calibration import calibration


def test_two_bodies_repeated_poses():
    mass=np.array([3.,1.])
    inertia=np.stack((np.eye(3),np.diag([1.,2.,3.])))
    center=np.array([[0.,0.,0.],[1.,0.,0.]])
    pose=np.zeros((2,5,2,3))
    pose[...,1,1]=1
    q=np.tile(np.array([1.,0.,0.,0.]),(2,5,2,1))
    q[...,1,:]=Rotation.from_euler("z",90,degrees=True).as_quat()[[3,0,1,2]]
    cm, tensor=body_properties(mass,center,inertia,pose,q)
    np.testing.assert_allclose(cm,np.tile([0.,.5,0.],(2,5,1)),atol=1.e-12)
    np.testing.assert_allclose(tensor,np.tile(np.diag([6.,2.,7.]),(2,5,1,1)),atol=1.e-12)
    pose[0,0,0,0]=np.nan
    with pytest.raises(ValueError):
        body_properties(mass,center,inertia,pose,q)


def test_bad_xml_even_with_matching_digest():
    raw=MODEL.read_bytes()
    cases=list(calibration())
    assert check_xml(raw,cases[0]) == raw
    for c in cases[1:]:
        assert check_xml(raw,c)!=raw
        c["robot_xml"]=c["robot_xml"].replace('name="plate"','name="wrong"')
        c["expected"]["model_sha256"]=hashlib.sha256(c["robot_xml"].encode()).hexdigest()
        with pytest.raises(ValueError):
            check_xml(raw,c)


def test_foot_lift_is_not_friction():
    z=dict(materials=np.full((2,4),.8),after=np.full((2,4),.8),initial_states=np.zeros((2,5)),
           positions=np.zeros((2,5,4,3)),reaction=np.zeros((2,5,4,3)),force=np.zeros((5,4,3)))
    z["reaction"][:,:,:,2]=50
    z["reaction"][:,1,1,2]=0
    z["positions"][:,2:,:,0]=.001
    row=friction(z)[0]
    assert row["onset_1mm"][0]["tick"]==2 and row["onset_1mm"][1] is None


def test_separated_cap_and_grazing_side():
    from workbench.research.experiments.go2_gen2_hug import bounds
    tri=np.array([[[-2.,1.,-2.],[2.,1.,-2.],[0.,1.,2.]]])
    assert bounds(tri,.5,.3)[0]==pytest.approx(.7)
    tri=np.array([[[-2.,0.,1.],[2.,0.,1.],[0.,0.,2.]]])
    assert bounds(tri,1.,.3)==pytest.approx((0.,0.))


def test_static_certificate_rejects_denied_pose():
    from workbench.research.experiments.go2_gen2_hug import static_certificate
    with pytest.raises(ValueError,match="arm posture denied"):
        static_certificate(40)
    q,ok=static_certificate(42)
    assert ok["contact_links"]==["node3","gripper_base"]
    assert abs(np.asarray(ok["contact_errors_mm"])).max()<.05
    assert np.array_equal(q,np.tile(q[0],(320,1)))
    assert min(ok["clearance_margin_mm"])>0


def test_friction_checks_excitation_and_repeats():
    from workbench.research.analysis.go2_gen2_calibration import friction_contrast
    y=np.zeros((6,153,4,3))
    y[...,2]=40.
    f=np.zeros((153,4,3))
    f[:,:,0]=np.repeat(np.arange(0.,101.,2.),3)[:,None]*[1,1,-1,-1]
    m=np.repeat([.8,.8,.3,.55,.9,1.2],4).reshape(6,4)
    z=dict(positions=np.zeros_like(y),reaction=y,force=f,materials=m,after=m,
           initial_states=np.zeros((6,1)),rest=np.zeros((6,100,4,3)))
    assert not any(r["response_observed"] for r in friction_contrast(z))
    y[2:,2:,:,0]=1.
    z["positions"][2:,2:,:,0]=.002
    assert all(r["response_observed"] for r in friction_contrast(z)[2:])
    y[1,5,1,1]=1.
    with pytest.raises(ValueError):
        friction_contrast(z)
