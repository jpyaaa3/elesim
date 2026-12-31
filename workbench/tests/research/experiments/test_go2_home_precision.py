"""Contract tests for the separate precision experiment and read-only audit."""
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis.go2_home_precision import anchors_and_travel, events
from workbench.research.experiments.go2_home_precision import (
    FootContacts,PrecisionRegression,internal_forces,redistribute,JOINT,LEG,
)
from workbench.research.experiments.go2_repair_home_landing import leg_jacobians


def model():
    feet = np.array([[[.2,.16,0.],[.2,-.16,0.],[-.2,.16,0.],[-.2,-.16,0.]]])
    q = np.array([[.10,-.10,.10,-.10,.8,.8,1.,1.,-1.5,-1.5,-1.5,-1.5]])
    s = NS(q=q,dq=np.zeros_like(q),feet=feet,loads=np.array([[52.,45.,72.,62.]]),
           rot=Rotation.from_euler('z',[0.]),rpy=np.zeros((1,3)))
    policy = NS(goal=q.copy(),kp=50.,kd=np.sqrt(.625),bounds=np.tile([[-3.],[3.]],(1,12)),
                stop=NS(shear_caps=np.array([.70,.70,.67,.67]),settings=np.array([[1100.]])))
    return s,policy


@pytest.mark.parametrize('origin',[[0.,0.],[-3.15,1.25]])
def test_measured_float32_loads_preserve_force_and_yaw_balance(origin):
    state,_ = model()
    feet = (state.feet[0,:,:2]+origin).astype(np.float32)
    weights = np.array([51.33,37.016,0.,46.10],dtype=np.float32)
    demand = np.array([[17.,5.],[-2.,1.],[1.,0.],[-4.,7.]],dtype=np.float32)
    force = internal_forces(feet,weights,demand)
    assert np.linalg.norm(force)>1.
    np.testing.assert_array_equal(force[2],np.zeros(2))
    np.testing.assert_allclose(force.sum(0),0.,atol=1.e-10)
    moment = feet[:,0]*force[:,1]-feet[:,1]*force[:,0]
    np.testing.assert_allclose(moment.sum(),0.,atol=1.e-10)


def test_recorded_contacts_use_strict_one_newton_and_strict_ten_mm():
    feet = np.zeros((7,4,2))
    feet[:,2,0] = [0.,.010,.011,.011,.020,.022,.023]
    loads = np.full((7,4),50.)
    loads[3,2] = 1.
    anchors,d = anchors_and_travel(feet,loads)
    np.testing.assert_array_equal(anchors[:,2],[0,0,0,3,4,4,4])
    reports = events(anchors,d,np.zeros_like(d),loads)
    assert len(reports)==1 and reports[0]['first']==2
    assert reports[0]['foot']=='RL' and reports[0]['peak_mm']==pytest.approx(11.)


def test_no_change_to_measured_sample_or_anchor_z_at_handoff():
    contact = FootContacts()
    s,_ = model()
    contact.observe(s)
    original = s.feet.copy()
    s.feet[0,:,:2] += [.004,.003]
    s.feet[0,:,2] = .021
    s.loads[0,1] = 1.
    contact.observe(s)
    saved = s.feet.copy()
    base = NS(contact=s.loads>1.,anchor=s.feet.copy())
    contact.forward_handoff(NS(trajectory=base))
    np.testing.assert_array_equal(s.feet,saved)
    np.testing.assert_array_equal(base.anchor[:,[0,2,3],:2],original[:,[0,2,3],:2])
    np.testing.assert_array_equal(base.anchor[:,1],saved[:,1])
    np.testing.assert_array_equal(base.anchor[:,:,2],saved[:,:,2])
    s.loads[0,1] = 80.
    contact.observe(s)
    np.testing.assert_array_equal(contact.travel[1],0.)
    np.testing.assert_array_equal(contact.predicted[1],0.)


def test_no_reaction_on_swinging_or_actuator_limited_legs():
    s,p = model()
    s.loads[0,1] = 0.
    p.goal[0,0] = .95
    s.dq[0,0] = 16.
    future = np.zeros((4,2))
    future[2] = [-.007,.019]
    delta,force = redistribute(s,p,p.goal[0],future)
    assert force.any()
    np.testing.assert_array_equal(force[:2],0.)
    np.testing.assert_array_equal(delta.reshape(3,4)[:,:2],0.)
    np.testing.assert_allclose(force.sum(0),0.,atol=1.e-12)
    assert abs((s.feet[0,:,1]*force[:,0]-s.feet[0,:,0]*force[:,1]).sum())<1.e-12
    assert np.sum(force*future)<0.
    assert abs(delta).max()<=.04+1.e-12
    s.loads[0,3] = 4.99
    assert not redistribute(s,p,p.goal[0],future)[1].any()


def test_support_and_velocity_dependent_actuator_limits():
    rng = np.random.default_rng(1812)
    s,p = model()
    executed = 0
    for _ in range(150):
        s.dq[:] = rng.uniform(-14.,14.,(1,12))
        s.loads[:] = rng.uniform(0.,170.,(1,4))
        s.rot = Rotation.from_euler('xyz',rng.uniform(-.2,.2,(1,3)))
        initial = rng.uniform(-.2,.2,12)+s.q[0]
        change,force = redistribute(s,p,initial,rng.normal(0.,.02,(4,2)))
        if not force.any():
            continue
        executed += 1
        old = p.kp*(initial-s.q[0])-p.kd*s.dq[0]
        new = old+p.kp*change
        upper = np.clip(23.5*(1.-s.dq[0]/30.),0.,23.5)
        lower = np.clip(23.5*(-1.-s.dq[0]/30.),-23.5,0.)
        np.testing.assert_allclose(np.clip(new,lower,upper)-np.clip(old,lower,upper),p.kp*change,atol=1.e-9)
        jt = (s.rot.inv().as_matrix()[0]@leg_jacobians(s.q[0])).transpose(0,2,1)
        measured = np.linalg.solve(jt,new.reshape(3,4).T[...,None])[...,0]
        legs = np.linalg.norm(force,axis=1)>1.e-9
        assert np.all(np.linalg.norm(measured[legs,:2],axis=1)<=(p.stop.shear_caps*s.loads[0])[legs]+1.e-9)
        assert np.all(np.linalg.norm(force,axis=1)<=.2*np.maximum(s.loads[0]-5.,0.)+1.e-9)
        np.testing.assert_allclose(force.sum(0),0.,atol=1.e-12)
        assert abs((s.feet[0,:,1]*force[:,0]-s.feet[0,:,0]*force[:,1]).sum())<1.e-12
    assert executed>40


def test_same_two_tick_hold_is_recomputed_once_without_accumulation(monkeypatch):
    app = Path(__file__).resolve().parents[4]/'payload/runtime'
    monkeypatch.syspath_prepend(str(app/'docker/sim/app'))
    monkeypatch.syspath_prepend(str(app/'common/protocol'))
    pytest.importorskip('torch')
    from elesim_sim.robot.go2.home_gait.straight_tracking import REF
    s,p = model()
    p.finish = {'start':.45,'signatures':np.zeros((5,24))}
    nominal = p.goal.copy()
    def original(*args):
        return (nominal[:,LEG]-REF)/.25
    p.track = original
    gait = NS(tick=32,policy=p,airborne_ticks=0,loaded_stand_target=None,phase='brake')
    writes = []
    def advance(sample):
        if gait.tick%2==0:
            p.goal = (REF+.25*p.track())[:,JOINT]
        writes.append(p.goal.copy())
        gait.tick += 1
    gait.advance = advance
    trial = PrecisionRegression.__new__(PrecisionRegression)
    trial.case = dict(n=2)
    trial.gait,trial.key = gait,'S'
    trial.precision,trial.targets,trial.owned = [],[],[]
    trial.nominal = None
    trial.contacts = FootContacts()
    for tick in range(32,49):
        if tick==33:
            s.feet[0,2,:2] += [-.012,-.007]
        trial.step(tick,s)
        assert p.track is original
        assert len(writes)==tick-31
    assert np.max(abs(writes[1]-nominal))>0.
    np.testing.assert_allclose(writes[2],writes[3],atol=1.e-12)
    np.testing.assert_allclose(writes[-2],nominal,atol=1.e-12)
    np.testing.assert_allclose(writes[-1],nominal,atol=1.e-12)


def test_forward_carries_contact_after_first_servo_write_only():
    s,p = model()
    p.finish = {'start':.20,'lead_begin':.07,'signatures':np.zeros((1,24))}
    p.stand = NS(start=.20,contact=s.loads>1.,anchor=s.feet.copy())
    base = p.stand
    initial = s.feet.copy()
    gait = NS(tick=20,policy=p,airborne_ticks=0,loaded_stand_target=None,phase='brake')
    snapshots = []
    def advance(sample):
        if gait.tick==22:
            base.anchor[:] = sample.feet
        snapshots.append(base.anchor.copy())
        gait.tick += 1
    gait.advance = advance
    trial = PrecisionRegression.__new__(PrecisionRegression)
    trial.case = dict(n=2,r_receive_mm=40.)
    trial.gait,trial.key = gait,'W'
    trial.precision,trial.targets,trial.owned = [],[],[]
    trial.contacts = FootContacts()
    for tick in range(20,24):
        s.feet[:] = initial
        s.feet[0,3,:2] += (tick-20)*.001
        trial.step(tick,s)
    assert len(snapshots)==4 and len(trial.precision)==3
    np.testing.assert_array_equal(snapshots[2][0,3,:2],initial[0,3,:2]+.002)
    np.testing.assert_array_equal(snapshots[3][0,3,:2],initial[0,3,:2])
    assert trial.precision[-1][1]==1


def test_readonly_pair_audit_detects_an_early_motor_change(tmp_path,monkeypatch):
    import json
    from workbench.research.analysis import go2_home_precision as check
    case = dict(key='S',n=2,cmd=[-.8,0.,0.],repair_home=True)
    base,candidate = (tmp_path/'base.npz',tmp_path/'candidate.npz')
    records = dict(rows=np.zeros((49,59)),write=np.zeros((48,19)),arm0=np.zeros(2),
                   history0=np.zeros(237),stand=np.zeros(12),mu=np.ones(4),r_target=np.zeros((48,12)),
                   r_base_table=np.zeros((24,12)),r_ref_feet=np.zeros((4,3)),r_ref_joints=np.zeros(12))
    records['rows'][:,10:14] = 10.
    records['write'][:,0] = 1.
    np.savez(base,case=json.dumps(case),**records)
    log = np.zeros((46,30))
    log[:,0] = np.arange(46)
    records.update(case=json.dumps(dict(case,r_precision=True)),r_precision_log=log)
    monkeypatch.setattr(check,'inspect',lambda path:dict(completed=True,name=path.stem))
    np.savez(candidate,**records)
    assert check.pair(base,candidate)['first_write_after_stop'] is None
    records['write'][1,9] = .2
    np.savez(candidate,**records)
    with pytest.raises(ValueError,match='before intervention'):
        check.pair(base,candidate)
