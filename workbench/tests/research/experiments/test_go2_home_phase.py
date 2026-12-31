"""Check the isolated clock projection, including the original position handoff."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_home_phase as p
from workbench.research.experiments.go2_compound_regression import LEG
from workbench.research.analysis.go2_brake_yaw import sole_centers


Q = np.array([.1,-.1,.1,-.1,.8,.8,1.,1.,-1.5,-1.5,-1.5,-1.5])
BOUNDS = np.repeat([[-1.0472,-1.57,-2.72],[1.0472,3.49,-.838]],4,axis=1)
REF = {'kp':np.full(12,90.),'kd':np.full(12,6.)}


def test_world_horizontal_rotation_preserves_origin_relative_shape_and_height():
    rng = np.random.default_rng(4401)
    for _ in range(100):
        q = Q+rng.uniform(-.25,.25,12)
        rot = Rotation.random(random_state=rng).as_matrix()
        feet = p.feet_of(q)
        np.testing.assert_allclose(feet,sole_centers(q[LEG])[0],atol=1.e-12)
        np.testing.assert_allclose(p.joints_of(feet),q,atol=1.e-12)
        theta = rng.uniform(-.012,.012)
        start = feet@rot.T
        end = p.feet_of(p.turn(feet,rot,theta))@rot.T
        np.testing.assert_allclose(start.mean(0),end.mean(0),atol=1.e-12)
        np.testing.assert_allclose(start[:,2],end[:,2],atol=1.e-12)
        expected = Rotation.from_euler('z',theta).apply(start-start.mean(0))
        np.testing.assert_allclose(end-end.mean(0),expected,atol=1.e-12)
    assert p.joints_of(np.ones((4,3))) is None


def test_timing_does_not_create_rotation_on_a_flat_target_or_shift_the_clock():
    args = (1.,.03,.1)
    for start,end in p.WINDOW.values():
        assert p.phase_time(*args,start,(start,end))==0.
        assert p.phase_time(*args,end,(start,end))==0.
        assert p.phase_time(0.,.1,1.,start+10,(start,end))==0.
        assert p.phase_time(1.,0.,0.,start+10,(start,end))==0.
        assert p.phase_time(*args,start+10,(start,end))==.01
        assert p.phase_time(-1.,-.03,-.1,start+10,(start,end))==.01
        assert p.phase_time(-1.,.03,.1,start+10,(start,end))==-.01


def test_common_angular_scale_includes_motor_speed_and_joint_and_slew_limits():
    rng = np.random.default_rng(127)
    prev = np.zeros(12)
    nonzero = 0
    for i in range(160):
        goal = Q+rng.uniform(-.13,.13,12)
        rot = Rotation.from_euler('xyz',rng.uniform(-.2,.2,3)).as_matrix()
        dq = rng.uniform(-2.,2.,12)
        if i%4==0:
            dq[0] = 29.
        if i%4==1:
            goal[1] = BOUNDS[0,1]
        delta,angle = p.feasible_turn(goal,prev,rot,Q,dq,REF,BOUNDS,rng.uniform(-.1,.1))
        assert abs(delta).max()<=.005 and abs(delta-prev).max()<=.005
        if i%4<2:
            assert not delta.any()
        if angle:
            nonzero += 1
            tau = 90*(goal+delta-Q)-6*dq
            assert (tau>=np.clip(23.5*(-1.-dq/30.),-23.5,0.)).all()
            assert (tau<=np.clip(23.5*(1.-dq/30.),0.,23.5)).all()
            assert (goal+delta>=BOUNDS[0]).all() and (goal+delta<=BOUNDS[1]).all()
            np.testing.assert_allclose(goal+delta,p.turn(p.feet_of(goal),rot,angle))
        prev = delta
    assert nonzero>20


@pytest.mark.parametrize('key',['W','S'])
def test_replay_no_extra_calls_hold_and_bad_support_disable_shift(key):
    a,b = p.WINDOW[key]
    calls = []
    def base(*args):
        i = round(args[0][0]*100)
        calls.append(i)
        return p.turn(p.feet_of(Q),np.eye(3),.002*(i-a))[None],np.array([True]),np.array([i==a+7])
    clock = p.PhaseTrajectory(SimpleNamespace(start=.01*a,goals=base),key,REF,BOUNDS[:,LEG])
    for t in range(a+1,b+3):
        body = np.r_[0.,0.,.3,1.,0.,0.,0.,0.,0.,0.][None]
        loads = np.array([[60.,0.,0.,44.]])
        if t==a+5:
            loads[0,3] = 1.
        if t==a+6:
            loads[:] = 45.
        _,active,hold = clock.goals(np.array([t*.01]),Q[None],np.zeros((1,12)),None,None,
                                    loads,body,np.array([-.02]))
        assert active[0] and hold[0]==(t==a+7)
    assert calls==list(range(a+1,b+3))
    log = np.array(clock.records)
    assert log.shape==(b-a,p.LOG_WIDTH)
    assert not log[[0,4,5,6,-1],20:].any()
    assert log[2,20:].any()
    assert abs(np.diff(log[:,20:],axis=0)).max()<=.005
    assert abs(log[2:,20:]-log[:-2,20:]).max()<=.01


def test_wrap_occurs_after_original_handoff_and_preserves_existing_receipt(monkeypatch):
    receipt = SimpleNamespace(start=.20)
    policy = SimpleNamespace(stand=None,bounds=BOUNDS[:,LEG])
    gait = SimpleNamespace(policy=policy,ref=REF)
    trial = p.PhaseRegression.__new__(p.PhaseRegression)
    trial.case,trial.key,trial.gait = {'n':1452},'W',gait
    def original(_self,k,_sample):
        assert policy.stand is None and k==1472
        policy.stand = receipt
    monkeypatch.setattr(p.RepairRegression,'step',original)
    trial.step(1472,None)
    assert trial.phase_trajectory.base is receipt
    assert trial.phase_trajectory is policy.stand
    with pytest.raises(ValueError,match='sole phase'):
        p.PhaseRegression(dict(path='RFixed',key='W',r_phase=True,repair_home=True,r_precision=True),gait)
