import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis.go2_gen2_support import compare
from workbench.research.experiments.go2_gen2_support import StaticSupport


def test_internal_gravity_moving_axes_and_fixed_descendant():
    xml = """<robot>
    <joint name="slide" type="prismatic"><parent link="base"/><child link="a"/>
    <axis xyz="1 0 0"/><limit effort="100"/></joint>
    <joint name="turn" type="revolute"><parent link="a"/><child link="b"/>
    <axis xyz="0 1 0"/><limit effort="100"/></joint>
    <joint name="camera" type="fixed"><parent link="b"/><child link="c"/></joint></robot>"""
    info = dict(links=["base","a","b","c"], mass=[10.,2.,1.,3.],
                centers=np.zeros((4,3)),arm_names=["turn","slide"])
    info["centers"][3,0] = .1
    p = np.zeros((4,3))
    p[3,0] = .2
    q = np.tile([1.,0.,0.,0.],(4,1))
    model = StaticSupport(xml,info)
    np.testing.assert_allclose(model.effort(p,q),[-.9*9.81,0.])
    q[:] = Rotation.from_euler("y",-90,degrees=True).as_quat()[[3,0,1,2]]
    p[3] = [0.,0.,.2]
    np.testing.assert_allclose(model.effort(p,q),[0.,6*9.81],atol=1.e-10)
    with pytest.raises(ValueError):
        StaticSupport(xml.replace('effort="100"', 'effort="2"'),info).effort(p,q)


def test_off_center_increment_per_mode():
    def record(extra):
        z = dict(links=np.array(["base","FL_foot","FR_foot","RL_foot","RR_foot","tip"]),
                 mass=np.array([10.,0.,0.,0.,0.,extra]),centers=np.zeros((6,3)),
                 tensors=np.zeros((6,3,3)),poses=np.zeros((3,1,6,3)),
                 quats=np.tile([1.,0.,0.,0.],(3,1,6,1)),rest=np.zeros((3,1,4,3)),
                 samples=np.zeros((3,1,6)))
        xml="<robot>"+"".join(f'<link name="{f}_foot"><collision><origin xyz="0 0 0"/><geometry><sphere radius=".022"/></geometry></collision></link>' for f in ["FL","FR","RL","RR"])+"</robot>"
        z["case"]=json.dumps({"robot_xml":xml})
        z["poses"][...,0]=[2.,2.1,2.1,1.9,1.9,2.1]
        z["rest"][...,2]=9.81*2.5
        z["rest"][2,:,0:2,2]+=9.81*extra/2
        return z
    a,b,c=compare(record(.3),record(0.),.3)
    assert not a["delta_pass"] and not b["delta_pass"] and c["delta_pass"]
    assert c["delta_error_n"]==pytest.approx(0.)
    np.testing.assert_allclose(c["support_delta_nm"],[0.,-.2943,0.])
    np.testing.assert_allclose(c["moment_error_nm"],0.,atol=1.e-12)


def test_moving_arm_coriolis_inertia_and_gravity():
    from workbench.research.experiments.go2_gen2_inverse import InverseArm
    xml="""<robot>
        <joint name="rotate" type="revolute"><parent link="plate"/><child link="link"/>
        <axis xyz="0 0 1"/><limit effort="120"/></joint>
        <joint name="extend" type="prismatic"><parent link="link"/><child link="hand"/>
        <axis xyz="1 0 0"/><limit effort="120"/></joint>
        <joint name="fixed" type="fixed"><parent link="hand"/><child link="object"/></joint></robot>"""
    info=dict(links=["plate","link","hand","object"],arm_names=["extend","rotate"],
              centers=np.zeros((4,3)),mass=[1.,0.,0.,2.],tensors=np.zeros((4,3,3)))
    info["tensors"][3,2,2]=.01
    model=InverseArm(xml,info)
    xyz=np.zeros((4,3))
    xyz[2:,0]=.3
    q=np.tile([1.,0.,0.,0.],(4,1))
    tau,plate=model.solve(xyz,q,[.5,2.],[.4,3.],root_omega=[0.,0.,0.],root_alpha=[0.,0.,0.],root_acc=[0.,0.,0.])
    fx=2*(.4-.3*4)
    fy=2*(.3*3+2*2*.5)
    np.testing.assert_allclose(tau,[fx,.3*fy+.01*3])
    np.testing.assert_allclose(plate,[fx,fy,3*9.81,0.,-.3*2*9.81,tau[1]])


def test_rotated_sphere_shifts_roll_moment():
    from workbench.research.analysis.go2_gen2_support import sphere_offsets
    xml='<robot><link name="FL_foot"><collision><origin xyz="-0.002 0 0"/><geometry><sphere radius=".022"/></geometry></collision></link></robot>'
    q=Rotation.from_euler("z",90,degrees=True).as_quat()[[3,0,1,2]]
    z=dict(links=["FL_foot"],case=json.dumps(dict(robot_xml=xml)),quats=q.reshape(1,1,1,4))
    d=sphere_offsets(z,[0])[0,0,0]
    np.testing.assert_allclose(np.cross(d,[0.,0.,50.]),[-.1,0.,0.],atol=1.e-12)


def test_body_basis_under_rotation():
    from workbench.research.experiments.go2_gen2_walk_support import local_basis,body_up
    xml="""<robot>
    <joint name="slide" type="prismatic"><parent link="base"/><child link="a"/>
    <axis xyz="1 0 0"/><limit effort="100"/></joint>
    <joint name="turn" type="revolute"><parent link="a"/><child link="b"/>
    <axis xyz="0 1 0"/><limit effort="100"/></joint></robot>"""
    model=StaticSupport(xml,dict(links=["base","a","b"],mass=[14.,1.,2.],
         centers=np.array([[0,0,0],[0,0,0],[.1,.01,.02]]),arm_names=["turn","slide"]))
    xyz=np.array([[0.,0.,0.],[.03,.11,.4],[.09,.2,.5]])
    rot=Rotation.from_euler("xyz",[[0,0,0],[0,0,0],[0,.5,0]])
    basis=local_basis(model,xyz,rot.as_quat()[:,[3,0,1,2]],0)
    for r in Rotation.random(14,random_state=403):
        q=(r*rot).as_quat()[:,[3,0,1,2]]
        expected=model.effort(r.apply(xyz)+[4.,-3.,1.],q)
        np.testing.assert_allclose(basis@body_up(q[0]),expected,atol=1.e-12)


def test_load_walk_plan():
    from workbench.research.support.go2_gen2_ideal_plan import walk_support_plan
    a=walk_support_plan()
    assert len({c["name"] for c in a})==48
    for mode,n in [(None,8),("restore",8),("gravity",32)]:
        cases=[c for c in a if c.get("gen2_walk_support")==mode]
        assert len(cases)==n and len({c["key"] for c in cases})==8
        assert all(c["path"]=="D2" and c["gen2_ideal"] and c["arm_diagnostics"] for c in cases)


def test_offline_delta_only_accepts_reviewed_contract_text():
    from workbench.research.analysis.go2_gen2_walk_support import diagnostic_protocol
    path="elesim_protocol/contracts.py"
    before={path:dict(bytes=14679,sha256="bf50cb948b8a34f89f2dfed4b7759b78bce63e8abbf190d3e546e36e0dd909b2")}
    after={path:dict(bytes=14696,sha256="6b5d49eda1509e8b48dcb9c28023abb7958d9e09b1f1976dd347fa1b79bd018a")}
    assert diagnostic_protocol(before,before)=="identical"
    assert diagnostic_protocol(before,after).startswith("offline_only")
    with pytest.raises(ValueError,match="unexpected protocol"):
        diagnostic_protocol(before,dict(after,other={}))
    with pytest.raises(ValueError,match="unexpected protocol"):
        diagnostic_protocol(before,{path:dict(after[path],sha256="0"*64)})
