from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_pivot as pivot


@dataclass
class Sample:
    simulation_time_s: float
    rpy: np.ndarray
    desired_rpy: np.ndarray
    desired_angular_velocity_body: np.ndarray
    desired_com_position: np.ndarray
    desired_com_velocity: np.ndarray


def fixture(t=0.,turn=-.15,delta=0.):
    rpy = np.array([.01,-.02,delta])
    body = Rotation.from_euler('xyz',rpy).inv().apply([0.,0.,turn])
    return Sample(t,rpy,rpy+[0.,0.,.12*turn],body,np.array([0.,0.,.3]),np.zeros(3))


def test_schedules():
    assert pivot.schedule(['dev2:42','novel1:45','novel2:46']) == [
        ('dev2',42,817,1.),('novel1',45,809,1.035),('novel2',46,825,.965)]
    for wrong in ([],['dev2:42','dev2:42'],['novel2:42'],['dev2:042'],['missing:45']):
        with pytest.raises(ValueError):
            pivot.schedule(wrong)


@pytest.mark.parametrize('rate',[.15,-.15,.055,-.055])
def test_signed_preview(rate):
    loop = pivot.SlowTurn()
    for i in range(120):
        sample = fixture(i*.02,rate,3.14+.02*i*rate*.5)
        actual = loop.update(sample,rate,True)
        inertial = Rotation.from_euler('xyz',sample.rpy).apply(actual.desired_angular_velocity_body)
        assert 1.99 <= inertial[2]/rate <= 2.65+1.e-10
        np.testing.assert_allclose(inertial[:2],0.,atol=1.e-15)
        assert pivot.residual.wrap(actual.desired_rpy[2]-sample.rpy[2]) == pytest.approx(.12*inertial[2])
        np.testing.assert_array_equal(sample.desired_rpy,sample.rpy+[0.,0.,.12*rate])
    assert abs(loop.error)<=.032
    stop = loop.stopping_heading(sample.rpy[2])
    assert 0 < np.sign(rate)*pivot.residual.wrap(stop-sample.rpy[2])<=.015+1.e-12
    assert not loop.history and loop.error==loop.previous_rate==0.


def test_cancel_block_and_stale_measurements():
    loop = pivot.SlowTurn()
    for cause in ('blocked','zero','stale','reversed'):
        for t in (0.,.02,.04):
            loop.update(fixture(t),-.15,True)
        assert loop.error!=0.
        sample = fixture(.5 if cause=='stale' else .06)
        result = loop.update(sample,{'zero':0.,'reversed':.15}.get(cause,-.15),cause!='blocked')
        assert not loop.error
        if cause in ('blocked','zero'):
            assert result is sample and not loop.history
        assert loop.stopping_heading(.6) == .6
    with pytest.raises(ValueError):
        loop.update(fixture(np.nan),-.15,True)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_loaded_heading_only_tracks_reverse_travel(sign):
    wrap = pivot.residual.wrap
    release = sign*(np.pi-.001)
    target = wrap(release+sign*.010)
    assert pivot.loaded_heading(None, target, release) == target
    assert pivot.loaded_heading(release, None, release) is None
    assert pivot.loaded_heading(release, target, wrap(release+sign*.005)) == target
    assert pivot.loaded_heading(release, release, release-sign*.002) == release
    corrected = pivot.loaded_heading(release, release, release-sign*.002, sign*.07)
    assert wrap(corrected-release) == pytest.approx(sign*.004)
    assert pivot.loaded_heading(release, release, wrap(release+sign*.002), sign*.07) == release
    for reverse, advance in ((.002, .014), (.008, .015)):
        yaw = pivot.loaded_heading(release, target, wrap(release-sign*reverse))
        assert wrap(yaw-release) == pytest.approx(sign*advance)
    with pytest.raises(ValueError):
        pivot.loaded_heading(release, target, np.nan)


def test_center_budget_and_load_floor():
    sample=fixture()
    for f,bound in ((0.,.035),(1.,.11)):
        actual=pivot.damp_center(sample,np.array([.03,-.02]),np.array([.4,-.3]),f)
        assert np.linalg.norm(actual.desired_com_velocity)==pytest.approx(bound)
        np.testing.assert_allclose(actual.desired_com_position-sample.desired_com_position,
                                   .12*actual.desired_com_velocity)
        assert actual.desired_com_position[2]==sample.desired_com_position[2]
    forces = pivot.support_force(np.array([4.,91.,51.,66.]),2,np.array([.03,.04]),np.ones(2))
    np.testing.assert_allclose(np.linalg.norm(forces,axis=1),[0.,86.*.25,0.,61.*.25])
    assert np.all(forces[:,2]==0.)
    np.testing.assert_array_equal(pivot.support_force(np.zeros(4),None,np.ones(2),np.ones(2)),0.)


def test_landing_uses_original_support_and_restore(monkeypatch):
    payload=Path(__file__).resolve().parents[4]/'payload'/'runtime'
    monkeypatch.syspath_prepend(str(payload/'docker'/'sim'/'app'))
    monkeypatch.syspath_prepend(str(payload/'common'/'protocol'))

    class Base:
        def clear(self):
            self.phase='mpc'
            self.pivot_segment='cw'
            self.request='brake'
            self.reason='stand'
            self.blocked=None

        def drive(self,mpc,arm_home,moving):
            return False

        def sample(self):
            return SimpleNamespace(pos=np.zeros((1,3)),rpy=np.zeros((1,3)))

    cls = pivot.turn_class(Base,np.zeros(12))
    driver=cls()
    driver.clear()
    target=SimpleNamespace(vx=0.,vy=0.,yaw_rate=-.15)
    identity=lambda sample: sample
    prior=lambda *_: np.zeros(12)
    c=SimpleNamespace(_command_shaper=SimpleNamespace(target=target),_cmd=target,
                      _contact_gait=SimpleNamespace(blocked=False,confirmed=np.ones(4,bool),
                                                  search=np.zeros(4,bool),load=np.ones(4),
                                                  observed_normal=np.full(4,5.)),
                      _walking_recovery=False,_walking_reference=identity,_stance_damping_reference=prior,fault_reason='',
                      _bridge=SimpleNamespace(last_q=np.zeros(3)),_base_velocity_world=np.zeros(3),
                      _settling=False,_pose_stage='to_stand',_stand_check_started=None)
    driver.ref={}
    assert driver.drive(c,True,True) is False
    assert c._walking_reference(fixture()).desired_angular_velocity_body[2] < -.29
    jacobians=np.broadcast_to(np.eye(3),(4,3,3))
    contact=SimpleNamespace(contacts=np.ones((4,1)))
    c._base_velocity_world[0]=.19
    c._contact_gait.observed_normal[:]=[15.,80.,77.,0.]
    c._contact_gait.search[0]=True
    assert not np.any(c._stance_damping_reference(contact,jacobians))
    target.yaw_rate=-.09
    force=c._stance_damping_reference(contact,jacobians).reshape(4,3)
    assert (force[[1,2],0]>0.).all() and abs(force).max()<=2.5
    assert not np.any(force[[0,3]])
    c._walking_recovery=True
    assert not np.any(c._stance_damping_reference(contact,jacobians))
    c._walking_recovery=False
    c._contact_gait.confirmed[2]=False
    assert not np.any(c._stance_damping_reference(contact,jacobians))
    c._contact_gait.confirmed[:]=True
    c._contact_gait.observed_normal[:]=5.
    c._contact_gait.blocked=True
    sample=fixture(.02)
    assert c._walking_reference(sample) is sample
    c._contact_gait.blocked=False
    for t in (.04, .06):
        c._walking_reference(fixture(t, target.yaw_rate, t*target.yaw_rate))
    target.yaw_rate=0.
    assert driver.drive(c,True,False) is False
    assert driver.transition is None
    assert driver.release_yaw == 0. and driver.stop_yaw < 0.
    c._contact_gait.posture_hold=True
    c._walking_reference(fixture(.08))
    assert not hasattr(driver.yaw_loop, "release_yaw")
    assert driver.drive(c,True,False) is False and driver.release_yaw == 0.
    assert driver.last_turn == -.15
    target.vx=.15
    driver.drive(c,True,True)
    assert c._walking_reference is identity and driver.owner is None
    assert c._stance_damping_reference is prior
    driver.clear()
    assert driver.release_yaw is None
    assert driver.last_turn == 0.


def test_only_loaded_stance_damping_and_no_extra_budget():
    weight=np.array([0.,78.,65.,0.])
    speed=np.array([.1,-.1])
    force=pivot.restraint(weight,speed,np.zeros(2),1.)
    np.testing.assert_array_equal(force[[0,3]],np.zeros((2,2)))
    np.testing.assert_allclose(np.linalg.norm(force,axis=1),weight*.12)
    assert (force.sum(0)@speed)>0.
    np.testing.assert_array_equal(pivot.restraint(weight,speed,np.zeros(2),0.),0.)
    with pytest.raises(ValueError):
        pivot.restraint(weight,speed,[0.,np.nan],1.)


def _settling(monkeypatch, last):
    payload=Path(__file__).resolve().parents[4]/'payload'/'runtime'
    monkeypatch.syspath_prepend(str(payload/'docker'/'sim'/'app'))
    monkeypatch.syspath_prepend(str(payload/'common'/'protocol'))
    from workbench.tests.research.experiments.test_go2_compound_finish import sample
    from workbench.research.experiments.go2_repair_finish import RepairFinish

    s, original = sample()
    landing = pivot.centered_return(RepairFinish)(original.ref, original.stand,
                                                 dict(mode='guard', damp=2.))
    landing.request_xy = s.pos[0, :2].copy()
    landing._begin(s, np.zeros(12))
    landing.age = 58
    landing.done = [i for i in range(4) if i != last] + [last]
    landing.floor_weight[last] = .4
    s.pos[0, :2] += [.001, -.001]
    s.omega[0, :] = [.025, -.01, -.02]
    return s, landing


@pytest.mark.parametrize('last', [2, 3])
def test_hold_releases_only_settled_offsets_inside_existing_window(monkeypatch, last):
    s, landing = _settling(monkeypatch, last)
    before = landing.command(s, np.zeros(12))
    assert landing.phase == 'settle' and not landing.hold
    assert np.linalg.norm(landing.landed_offset[last]) > 0.
    np.testing.assert_allclose(np.delete(landing.landed_offset, last, axis=0), 0., atol=1.e-13)
    # Fixed measurements isolate the blend from subsequent physical motion.
    commanded = np.stack([landing.command(s, np.zeros(12)) for _ in range(10)])
    assert landing.hold and landing.phase == 'hold'
    assert landing.age == 69 and landing.hold_ticks == 8 and not landing.fault
    np.testing.assert_allclose(commanded[0], before, atol=1.e-13)
    # The parent angular damper is still active, even at the end of the blend.
    assert not np.array_equal(commanded[-1], landing.stand.ravel())
    np.testing.assert_array_equal(commanded[8], commanded[9])
    change = np.linalg.norm(commanded[:-1]-commanded[-1], axis=1)
    assert (np.diff(change) < 0.).all()
    assert np.max(abs(np.diff(commanded, axis=0))) < .19*np.max(abs(commanded[0]-commanded[-1]))


def test_hold_uses_current_velocity_and_aborts_if_support_lost(monkeypatch):
    s, landing = _settling(monkeypatch, 3)
    landing.command(s, np.zeros(12))
    s.omega[:] = 0.
    s.world_velocity[0, :2] = -(4200./320.)*(s.pos[0, :2]-landing.request_xy)
    goal = landing.command(s, np.zeros(12))
    # The spring and measured velocity cancel. Only the floor offset remains.
    np.testing.assert_allclose(goal, (landing.stand+landing.landed_offset).ravel(), atol=1.e-13)
    s.loads[0, 2] = 5.
    np.testing.assert_array_equal(landing.command(s, np.zeros(12)), landing.stand.ravel())
    assert landing.fault == 'unloaded_stand' and landing.hold_ticks == 1


def test_swing_reference_cannot_enter_hold(monkeypatch):
    s, landing = _settling(monkeypatch, 2)
    landing.done.pop()
    landing.leg = 2
    landing.step = 8
    landing.swing_ticks = 12
    landing.lift = s.feet[0, 2].copy()
    landing.command(s, np.zeros(12))
    assert landing.landed_offset is None and not landing.hold
