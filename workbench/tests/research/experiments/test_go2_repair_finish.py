"""Contract tests for the offline load-aware stance transfer."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets
from workbench.research.experiments.go2_compound_finish import LoadedFinish
from workbench.research.experiments.go2_repair_finish import (
    RepairFinish, _reaction_torque, _tripod_margin,
)


def setup_brake(variant='transfer'):
    root = Path(__file__).resolve().parents[4]
    with np.load(root/'payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz') as z:
        ref = dict(z)
    rpy = ref['rpy'][None].copy()
    rot = Rotation.from_euler('xyz', rpy).inv()
    pos = ref['body'][None].copy()
    feet = rot.inv().apply(ref['feet'])+pos
    s = SimpleNamespace(q=ref['joints'][None], dq=np.zeros((1,12)), pos=pos, feet=feet[None],
                        rpy=rpy, rot=rot, world_velocity=np.zeros((1,3)), omega=np.zeros((1,3)),
                        loads=np.array([[60., 60., 35., 35.]]))
    return s, RepairFinish(ref, STAND_Q[LEG_ORDER], variant)


def test_early_braking_keeps_catch_timing_and_original_torque():
    for variant in ('guard', 'landing', 'ramp', 'transfer'):
        s, brake = setup_brake(variant)
        factors = [brake.ramp_factor(k) for k in range(26)]
        assert factors[0] == 1. and factors[23] > 0. and factors[24:] == [0., 0.]
        assert factors[12] == (.125 if variant in ('ramp','transfer') else .5)
        s.loads[0, :2] = 0.
        assert brake.command(s, np.zeros(12)) is None
        s.loads[0, 0] = 24.
        s.dq[0] = np.linspace(-.3, .3, 12)
        s.world_velocity[0, 0] = .3
        tau = np.linspace(-2., 2., 12)
        first = brake.command(s, tau)
        np.testing.assert_allclose(90.*(first-s.q[0, LEG_ORDER])-6.*s.dq[0, LEG_ORDER], tau[LEG_ORDER])
    with pytest.raises(ValueError):
        setup_brake('unknown')


def test_stance_uses_destination_before_landing_but_defers_lift_until_loaded():
    s, brake = setup_brake('landing')
    s.feet[0, 2, 0] += .10
    s.loads[0, 2] = 0.
    for _ in range(6):
        brake.command(s, np.zeros(12))
    assert brake.leg == 2
    assert abs(brake.anchors[2, 0]-brake.targets[2, 0]) > .09
    for _ in range(6):
        brake.command(s, np.zeros(12))
    np.testing.assert_array_equal(brake.anchors[2], brake.targets[2])
    for _ in range(12):
        brake.command(s, np.zeros(12))
    assert brake.leg == 2 and not brake.done
    for force in (17., 0., 10.):
        s.loads[0, 2] = force
        brake.command(s, np.zeros(12))
        assert brake.leg == 2
    brake.command(s, np.zeros(12))
    assert brake.done == [2]


def test_ramp_preserves_baseline_position_servo_commands():
    s, brake = setup_brake('ramp')
    original = LoadedFinish(brake.ref, STAND_Q[LEG_ORDER])
    s.feet[0,:,1] += [.05, .03, -.02, .01]
    for _ in range(90):
        np.testing.assert_array_equal(brake.command(s, np.zeros(12)), original.command(s, np.zeros(12)))
    assert brake.hold


def test_signed_margin_is_invariant_to_permutation_and_rejects_degenerate_support():
    tripod = np.array([[0., 0.], [1., 0.], [0., 1.]])
    for pts in (tripod, tripod[::-1]):
        assert _tripod_margin(pts,[.1, .2]) == pytest.approx(.1)
        assert _tripod_margin(pts,[.5, .5]) == pytest.approx(0.)
        assert _tripod_margin(pts,[.1, -.1]) == pytest.approx(-.1)
    assert _tripod_margin(np.ones((3, 2)), [2., 2.]) == -np.inf


def test_loaded_forefoot_does_not_trigger_immediate_hind_lift():
    s, brake = setup_brake()
    brake.command(s, np.zeros(12))
    brake.age = 25
    brake.done = [2, 1]
    s.world_velocity[0, 0] = .33
    s.loads[:] = [0., 155., 12., 23.]
    assert brake._support(s, 3) == -np.inf
    s.loads[0,0] = 80.
    assert brake._support(s, 3) == -np.inf
    s.world_velocity[0, 0] = .04
    s.loads[:] = [65., 60., 35., 25.]
    assert brake._support(s, 3) > 0.
    brake.command(s, np.zeros(12))
    assert brake.leg == 3


def test_bounded_moving_catch_keeps_support_gate():
    s, brake = setup_brake(dict(mode='transfer',catch_limit=3))
    s.world_velocity[0,0] = .21
    s.feet[0,:2,0] = s.pos[0,0]+.15
    for _ in range(3):
        assert brake.command(s,np.zeros(12)) is None
    assert brake.age == -1 and brake.catch_ticks == 3
    s.loads[0,2:] = 0
    assert brake.command(s,np.zeros(12)) is None
    s.loads[0,2:] = 45
    assert brake.command(s,np.zeros(12)) is not None
    assert brake.age == 0


def test_damping_preserves_unloaded_toe_and_checks_against_numerical_jacobian():
    s, brake = setup_brake()
    q = s.q[0, LEG_ORDER].reshape(4, 3)
    force = np.array([[.7, .2, .3], [-.4, 1., .4], [3., -2., 1.], [.6, .5, -.3]])
    expected = np.zeros_like(q)
    for i in range(3):
        dq = np.zeros_like(q)
        dq[:, i] = 1.e-6
        rate = (foot_offsets(q+dq)-foot_offsets(q-dq))/(2.e-6)
        expected[:, i] = (rate*force).sum(1)
    np.testing.assert_allclose(_reaction_torque(q, force), expected, atol=1.e-9)
    brake.command(s, np.zeros(12))
    brake.age = 10
    s.world_velocity[0,0] = .21
    s.loads[0, 2] = 0.
    baseline = LoadedFinish._place(brake,s)
    damping = brake._place(s)-baseline
    np.testing.assert_array_equal(damping[2], np.zeros(3))
    assert damping[0,1] < 0.
    assert np.max(abs(damping)) <= .06 + 1.e-12


def test_complete_handoff_rechecks_actual_hold_and_rejects_lost_support():
    s, brake = setup_brake()
    for _ in range(96):
        goal = brake.command(s, np.zeros(12))
    assert sorted(brake.done) == [0,1,2,3] and brake.hold
    np.testing.assert_array_equal(goal, STAND_Q[LEG_ORDER])
    s.loads[0, 0] = 5.
    brake.command(s, np.zeros(12))
    assert brake.fault == 'unloaded_stand'


def test_touchdown_lead_is_bounded_and_not_applied_on_stance():
    s, b = setup_brake({'mode':'transfer','landing_gain':.65,'short_swing':True})
    s.loads[0,0] = 0.
    for _ in range(10):
        b.command(s,np.zeros(12))
    assert b.leg == 0 and b.swing_ticks == 8
    s.feet[0,0,0] += .05
    def offset():
        return b._swing(s,b.step,0.) - LoadedFinish._swing(b,s,b.step,0.)
    assert np.isclose(np.linalg.norm(offset()),.012)
    s.loads[0,0] = 6.
    np.testing.assert_array_equal(offset(),np.zeros(3))
    with pytest.raises(ValueError):
        setup_brake({'mode':'transfer','landing_gain':.8})


def test_inward_drift_shortens_extra_swing_time_on_both_sides():
    s, brake = setup_brake(dict(mode='transfer',speed=1.32,roll_guard=True))
    brake.front_ticks=10
    brake.swing_ticks=15
    for leg,sign in ((1,1),(0,-1)):
        brake.leg=leg
        s.rpy[0,0]=np.deg2rad(3.1)*sign
        s.omega[0,0]=np.deg2rad(17.6)*sign
        s.world_velocity[0,1]=.12*sign
        assert brake._roll_window(s)==15
        s.world_velocity[0,1]=-.12*sign
        assert 10 < brake._roll_window(s) < 15
        s.world_velocity[0,1]=-.5*sign
        assert brake._roll_window(s)==10


@pytest.mark.parametrize('fore',[0,1])
def test_short_diagonal_finishes_unloading_inside_original_brake_window(fore):
    s,brake=setup_brake(dict(mode='transfer',power=4.5,swing_window=6))
    f=np.r_[np.cos(s.rpy[0,2]),np.sin(s.rpy[0,2])]
    s.world_velocity[0,:2]=.8*f
    outgoing=[fore,3-fore]
    s.feet[0,:,:2]+=.07*f
    s.feet[0,outgoing,:2]-=.14*f
    brake.prepare_release(s)
    assert brake.departing==outgoing
    curve=[]
    for age in range(25):
        if age==3:
            s.loads[0,outgoing]=0.
        brake.observe_release(age,s)
        curve.append(brake.ramp_factor(age))
    assert brake.release_offset==3 and curve[3]==1. and curve[24]==0.
    assert all(np.diff(curve)<=0.)
    # Flight already started, so keep the old braking curve.
    _,flight=setup_brake(dict(mode='transfer',power=4.5,swing_window=6))
    flight.prepare_release(s)
    assert flight.departing is None
    with pytest.raises(ValueError):
        setup_brake(dict(mode='transfer',swing_window=7))


def test_diagonal_launch_both_unloaded_twice_with_prior_rear_lift():
    s,brake=setup_brake(dict(mode='transfer',power=4.5,swing_window=6,verify_departure=True))
    s.world_velocity[0,0]=.8
    s.feet[0,[0,3],0]+=.06
    s.feet[0,[1,2],0]-=.06
    s.loads[0,2]=0.
    brake.prepare_release(s)
    assert brake.departing==[1,2]
    for k,load in enumerate((23.,0.,14.,0.,0.)):
        assert brake.departing==[1,2]
        s.loads[0,1]=load
        brake.observe_release(k,s)
    assert brake.departing is None and brake.release_offset==4
    assert brake.ramp_factor(24)==0.


def test_damping_only_acts_with_four_toes_and_fades_back_to_stand():
    s, b=setup_brake(dict(mode='transfer',damp=True))
    b.command(s,np.zeros(12))
    b.done=[0,1,2,3]
    b.hold=True
    s.omega[0]=[.03,-.04,.06]
    s.loads[0,1]=4.99
    first=b.command(s,np.zeros(12))
    np.testing.assert_array_equal(first,b.stand.ravel())
    assert b.fault=='unloaded_stand'
    s.loads[0,1]=45.
    b.fault=''
    first=b.command(s,np.zeros(12))
    assert 0 < abs(first-b.stand.ravel()).max() <= .01500001
    s.omega *= -1
    second=b.command(s,np.zeros(12))
    np.testing.assert_allclose(first+second,2*b.stand.ravel())
    for _ in range(34):
        last=b.command(s,np.zeros(12))
    np.testing.assert_array_equal(last,b.stand.ravel())


def test_high_gain_is_bounded_under_credible_angular_speed():
    s,b=setup_brake(dict(mode='transfer',damp=2.25))
    b.command(s,np.zeros(12))
    b.done=[0,1,2,3]
    b.hold=True
    s.omega[0]=[.035,-.07,.05]
    assert 0<abs(b.command(s,np.zeros(12))-b.stand.ravel()).max()<=.01500001
    with pytest.raises(ValueError):
        setup_brake(dict(mode='transfer',damp=2.26))


@pytest.mark.parametrize("short", [0,1])
@pytest.mark.parametrize("support", [True,False])
def test_front_capture_requires_guarded_tripod(short,support):
    s, brake = setup_brake()
    brake.front_capture = True
    s.feet[0,:2,0] -= .025
    s.feet[0,short,0] -= .025
    s.world_velocity[0,0] = .24
    s.loads[0,3] = 12. if support else 0.
    for _ in range(6):
        brake.command(s,np.zeros(12))
    assert brake.leg == (short if support else 3)
    assert brake._support(s,brake.leg) >= 0.
    assert brake.reordered == int(support)


def test_second_hind_waits_for_renewed_support_without_lifting_on_timeout():
    s, brake = setup_brake()
    brake.retry_front = True
    s.world_velocity[0,0] = .24
    s.feet[0,:2,0] -= .05
    brake._begin(s,np.zeros(12))
    brake.age = 19
    brake.done = [3]
    s.loads[0,2] = 0.
    for count in range(1,5):
        brake.command(s,np.zeros(12))
        assert brake.capture_wait == count and brake.leg is None
    s.loads[0,3] = 0.
    brake.command(s,np.zeros(12))
    assert brake.leg is None
    s.loads[0,2:] = 35.
    brake.command(s,np.zeros(12))
    assert brake.leg in (0,1) and brake._support(s, brake.leg) >= 0.
    assert brake.age == 25


def test_second_hind_retry_is_bounded_and_does_not_replace_tripod_check():
    s, brake = setup_brake()
    brake.retry_front = True
    s.world_velocity[0,0] = .24
    s.feet[0,:2,0] -= .05
    brake._begin(s,np.zeros(12))
    brake.age = 19
    brake.done = [3]
    s.loads[0,2] = 0.
    for _ in range(5):
        brake.command(s,np.zeros(12))
    assert brake.capture_wait == 4
    assert brake.leg == 2 and brake._support(s,2) >= 0.


@pytest.mark.parametrize("stance", [0, 1])
@pytest.mark.parametrize("lead,turn,limit", [(.08, 1., 0), (.125, 1., 2), (.125, -1., 6)])
def test_outer_forefoot_reserves_reach_before_extending_release(stance, lead, turn, limit):
    s, brake = setup_brake(dict(mode='transfer', power=4.5, swing_window=6, verify_departure=True))
    brake.reserve_reach = True
    s.world_velocity[0,0] = .8
    s.omega[0,2] = turn*(2*stance-1)
    s.feet[0,[stance,3-stance],0] += lead
    s.feet[0,[1-stance,2+stance],0] -= .07
    brake.prepare_release(s)
    assert brake.launch_limit == limit
    factors = []
    for age in range(25):
        brake.observe_release(age,s)
        factors.append(brake.ramp_factor(age))
    assert brake.release_offset == limit
    assert factors[limit] == 1. and factors[limit+1] < 1.
    assert np.all(np.diff(factors) <= 0.) and factors[24] == 0.
