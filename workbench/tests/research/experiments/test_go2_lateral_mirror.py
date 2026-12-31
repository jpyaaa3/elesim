import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

research=Path(__file__).resolve().parents[3]/'research'
with patch.object(sys,'path',[str(research/'experiments'),str(research/'analysis'),*sys.path]):
    from go2_lateral_mirror import LateralGait, LEFT_PROFILE, STAND, STAND_Q, ab, mirror, motor_goal, support_effort


def test_mirrored_sensor_history_yields_mirrored_motor_goals_through_stop():
    params=np.tile([.055,.62,.55,.09,.75,.045],(2,1))
    sign=np.array([1,-1])
    with np.load(STAND) as archive:
        ref=dict(archive)
    for t in np.arange(0,3.4,.01):
        xy=np.array([[.013,.12],[.013,-.12]])
        vel=np.array([[.017,.21],[.017,-.21]])
        goal=motor_goal(t,1.92,ref,params,sign,xy,vel,sign*.023,sign*.11)
        legs=goal[:,ab.LEG_ORDER]
        np.testing.assert_array_equal(legs[1],mirror(legs[0]))
    np.testing.assert_allclose(goal,np.tile(STAND_Q,(2,1)),atol=1e-12)


def test_reflected_loads_and_wrench_give_reflected_joint_efforts():
    from scipy.spatial.transform import Rotation

    with np.load(STAND) as data:
        feet=data['feet']
        q=data['joints']
    reflection=np.array([1.,-1.,1.])
    swap=[1,0,3,2]
    positions=np.stack((feet,feet[swap]*reflection))
    joint=np.stack((q,mirror(q[ab.LEG_ORDER])[ab.JOINT_ORDER]))
    weight=np.array([.04,1.,.94,.2])
    weights=np.stack((weight,weight[swap]))
    center=np.array([-.014,.008,.03])
    accel=np.array([.3,2.,9.81]); moment=np.array([.4,.2,-1.8])
    effort=support_effort(joint,positions,np.zeros((2,3)),Rotation.identity(2),
                          np.array([240.,240.]),weights,np.stack((center,center*reflection)),
                          np.stack((accel,accel*reflection)),np.stack((moment,-moment*reflection)))
    np.testing.assert_allclose(effort[1,ab.LEG_ORDER],mirror(effort[0,ab.LEG_ORDER]),atol=1e-12)


def test_shared_policy_reflects_final_goal_through_start_cruise_and_brake():
    from scipy.spatial.transform import Rotation

    with np.load(LEFT_PROFILE) as archive:
        params=np.tile(archive['params'],(2,1))
    with np.load(STAND) as archive:
        ref=dict(archive)
    sign=np.array([1,-1]);polar=np.array([1,-1,1])
    axis=np.tile([1.,0.],(2,1));side=np.tile([0.,1.],(2,1))
    offset=np.array([-.014,.008,.0])
    controller=LateralGait(ref,params,sign,axis,side,np.full(2,240.),np.stack([offset,offset*polar]))
    q=ref['joints'];q=np.stack((q,mirror(q[ab.LEG_ORDER])[ab.JOINT_ORDER]))
    pos=np.array([[0,.12,.31],[0,-.12,.31]])
    rpy=np.array([[.008,.013,-.007],[-.008,.013,.007]])
    rot=Rotation.from_euler('xyz',rpy).inv()
    omega=np.array([[.006,.014,-.004],[-.006,.014,.004]])
    velocity=np.array([[-.015,.29,.003],[-.015,-.29,.003]])
    foot=ref['feet']+pos[0]
    feet=np.stack([foot,foot[[1,0,3,2]]*polar])
    state=tuple(np.full(2,v) for v in (0.,.12,-.015,.29,-.007))
    for tick in range(312):
        load=np.array([15.,60.,80.,9.]) if tick%48<24 else np.array([78.,10.,12.,65.])
        goal=controller.step(tick*.01,1.92,pos,rot,velocity,omega,q,feet,
                             np.stack((load,load[[1,0,3,2]])),rpy,state)
        np.testing.assert_allclose(goal[1,ab.LEG_ORDER],mirror(goal[0,ab.LEG_ORDER]),rtol=0,atol=1e-12)
    np.testing.assert_array_equal(goal,np.tile(STAND_Q,(2,1)))
