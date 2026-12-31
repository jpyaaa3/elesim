from types import SimpleNamespace
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_straight_predictive as allocation
from workbench.research.experiments.go2_robust_straight_predictive_trials import predictive
from workbench.research.experiments.go2_robust_straight_rebound_trials import (
    check_authority, early_contact, preload, rebound, shear, transfer)


def sample():
    feet = np.array([[.2,.19,-.28],[.2,-.19,-.28],[-.26,.19,-.28],[-.26,-.19,-.28]])
    ref = dict(body=np.array([0.,0.,.30]), feet=feet, rpy=np.zeros(3),
               kp=np.full(12,90.), kd=np.full(12,6.))
    obs = SimpleNamespace(q=np.array([[.1,-.1,.1,-.1]+[.8]*4+[-1.8]*4]),
                          dq=np.zeros((1,12)), pos=np.array([[0.,0.,.3]]),
                          feet=(feet+[0.,0.,.30])[None], loads=np.array([[65.,0.,0.,88.]]),
                          rot=Rotation.identity(1), rpy=np.zeros((1,3)), omega=np.zeros((1,3)),
                          world_velocity=np.array([[.8,.03,.14]]))
    return obs, SimpleNamespace(ref=ref,policy=SimpleNamespace(
        kp=50.,kd=.79,bounds=np.array([[-3.]*12,[3.]*12])))


def test_damped_matrix_allocation_uses_available_columns_and_correct_wrench_sign():
    jac = np.repeat(np.eye(3)[None],4,axis=0)
    push = allocation.pressure_map(jac)
    kp, margin = np.full(12,90.), np.full(12,.009)
    margin[0] = 0.
    support = np.array([True,False,False,True])
    goal = np.array([[0.,0.,0.],[.012,.005,0.],[0.,0.,0.],[0.,0.,0.]])
    delta, effect = allocation.distribute(jac,push,kp,margin,support,np.array([5.,0.,0.,0.]),
                                          goal,np.zeros((4,2)))
    assert delta[0] == 0.
    assert delta[1] > 0. and delta[5] > 0.
    assert delta[3] < 0. and effect[0] > 0.
    assert not delta[2::4].any()
    assert (abs(delta) <= margin).all()


def test_command_order_and_reflection_including_stop_side_and_pressure():
    s, gait = sample()
    m, _ = sample()
    mirror = np.array([1,0,3,2])
    m.loads = s.loads[:,mirror]
    m.world_velocity = s.world_velocity * [1.,-1.,1.]
    m.feet = s.feet[:,mirror] * [1.,-1.,1.]
    m.rpy[:,2],s.rpy[:,2] = .01,-.01
    m.rot = Rotation.from_euler('xyz',m.rpy).inv()
    s.rot = Rotation.from_euler('xyz',s.rpy).inv()
    a, b = [allocation.Predictive(1,0.,x,gait.ref) for x in (s,m)]
    for t in range(8):
        s.pos[0,0] = m.pos[0,0] = .01*t
        nominal = np.zeros(12)
        u = a.command(t,s,gait,nominal,False)
        v = b.command(t,m,gait,nominal,False)
        np.testing.assert_allclose(u.reshape(4,3)[mirror]*[-1.,1.,1.],
                                   v.reshape(4,3),atol=1.e-12)


@pytest.mark.parametrize('direction', [1, -1])
def test_signed_outputs_contact_change_and_20ms_rate(direction):
    s, gait = sample()
    s.world_velocity[0,0] *= direction
    models = [allocation.Predictive(g,0.,s,gait.ref) for g in (1,-1,0)]
    for t in range(102):
        s.pos[0,0] = direction*min(.34,t*.006)
        if t==5:
            s.loads[0] = [0.,50.,3.,90.]
        position = t>=7
        original = s.q[0,allocation.LEG] if position else np.zeros(12)
        plus, minus, zero = [m.command(t,s,gait,original,position) for m in models]
        assert zero is original
        np.testing.assert_allclose(plus+minus,2.*original,atol=1.e-12)
        if t==5:
            np.testing.assert_array_equal(plus[:9], original[:9])
    trace = models[0].export()
    delta = trace['r_pred_axis'][:,8]
    assert trace['r_pred_tick'].shape == (102,22)
    assert trace['r_pred_leg'].shape == (102,4,15)
    assert 0 < abs(delta).max() <= .04
    assert abs(delta[2:]-delta[:-2]).max() <= .01
    assert not delta[96:].any()
    assert not delta[5:,2::4].any()


def test_only_post_step_audit_observes_forces_and_rejects_out_of_order():
    owner = object.__new__(allocation.PredictiveRegression)
    owner.case, owner.measured, owner.feedback = dict(n=100), [], None
    owner.gait = SimpleNamespace(feet=[SimpleNamespace(idx=i) for i in range(4)], floor=object())
    raw = dict(link_a=np.array([0,1,2,3]), link_b=np.full(4,9), valid_mask=np.ones(4),
               force_a=np.array([[1.,2.,-9.],[3.,1.,10.],[0.,0.,0.],[0.,0.,3.]]))
    owner.robot = SimpleNamespace(get_contacts=lambda **kw: raw)
    owner.capture_contacts(99)
    assert not owner.measured
    owner.feedback = object()
    owner.capture_contacts(100)
    np.testing.assert_array_equal(owner.measured[0][:,6], [9.,10.,0.,3.])
    with pytest.raises(ValueError, match='misaligned'):
        owner.capture_contacts(100)


def test_matrix_profiles_preserve_previous_starts_and_add_only_a_signed_probe():
    before = [dict(key=k,name=f'full-R-RFixed-{k}-{i:03}',path='RFixed',n=200,
                   boot=True, r_home=True, repair_home=True, r_research_arm=False,
                   r_research_samples=False,r_receive_mm=40.)
              for k,count in [('W',160),('S',5)] for i in range(count)]
    plan = predictive(before)
    assert len(plan)==18
    for c in plan:
        original = next(x for x in before if c['name'].endswith(x['name']))
        assert c==dict(original,name=c['name'],r_robust_predictive=c['r_robust_predictive'])
    second = rebound(before)
    assert len(second) == 18 and len({c['name'] for c in second}) == 18
    for c in second:
        name, role, owner = c['name'].split('-', 2)
        assert name == 'rebound' and c['key'] == 'W'
        original = next(x for x in before if x['name'] == owner)
        expected = 0 if role == 'zero' else dict(mode='rebound', gain=1 if role == 'plus' else -1)
        assert c == dict(original, name=c['name'], r_robust_predictive=expected)
    third = shear(before)
    assert len(third) == 18 and len({c['name'] for c in third}) == 18
    for a, b in zip(second, third):
        gain = a['r_robust_predictive']
        assert not gain or gain['mode'] == 'rebound'
        assert b == dict(a, name=a['name'].replace('rebound-', 'shear-'),
                         r_robust_predictive=gain and dict(gain, mode='shear'))
    fourth = preload(before)
    assert len(fourth) == 18
    for a, b in zip(second, fourth):
        gain = a['r_robust_predictive']
        assert b == dict(a, name=a['name'].replace('rebound-', 'preload-'),
                         r_robust_predictive=gain and dict(gain, mode='preload'))


def rebounding(sign=1):
    s, gait = sample()
    s.loads[0] = [220., 0., 0., 0.]
    s.feet[0, 2, 2] += .1
    monitor = allocation.Predictive(dict(mode='rebound', gain=sign), 0., s, gait.ref)
    return s, gait, monitor


def test_unloading_uses_inward_authority_at_saturation_and_does_not_increase_push():
    s, gait, monitor = rebounding()
    # FL knee already at positive torque limit. A negative increment toward
    # the interior is available. A full mirrored command is impossible.
    native = s.q[0, allocation.LEG].copy()
    native[2] += 23.5/90.
    result = monitor.command(0, s, gait, native, True)
    delta = result - native
    assert -.01 < delta[2] < 0. and not delta[3:].any()
    jac = allocation.leg_jacobians(s.q[0])[0]
    toe = np.linalg.solve(jac.T, 90.*delta[:3])
    np.testing.assert_allclose(toe[:2], 0., atol=1.e-11)
    assert 0. < toe[2] <= 18.
    _, _, opposite = rebounding(-1)
    assert opposite.command(0, s, gait, native, True) is native
    # Falling support withdraws the held command on the odd motor tick.
    s.loads[0, 0] = 90.
    assert monitor.command(1, s, gait, native, True) is native


@pytest.mark.parametrize('inactive', ['force', 'level', 'reverse', 'rear', 'fall', 'margin'])
def test_rebound_intervention_never_uses_force_mode_low_support_or_invalid_targets(inactive):
    s, gait, monitor = rebounding()
    native = s.q[0, allocation.LEG].copy()
    if inactive == 'force':
        native.fill(0.)
    elif inactive == 'level':
        s.feet[0, :, 2] = .02
    elif inactive == 'reverse':
        s.world_velocity[0, 0] *= -1.
        monitor = allocation.Predictive(dict(mode='rebound', gain=1), 0., s, gait.ref)
    elif inactive == 'rear':
        s.loads[0] = [50., 0., 170., 0.]
    elif inactive == 'fall':
        s.world_velocity[0, 2] = -.2
    elif inactive == 'margin':
        gait.policy.bounds[1, 2] = native[2]-.01
    assert monitor.command(0, s, gait, native, inactive != 'force') is native


def test_rebound_fades_before_stand_and_rejects_out_of_range_edits():
    s, gait, monitor = rebounding()
    native = s.q[0, allocation.LEG].copy()
    w = np.zeros((101, 19))
    w[:, 1] = 1.
    for t in range(len(w)):
        w[t, 7:] = monitor.command(t, s, gait, native, True)
    rows = np.zeros((len(w)+1, 59))
    rows[:, 10:14], rows[:, 20:32] = s.loads, s.q
    z = dict(monitor.export(), write=w, rows=rows)
    delta = z['r_pred_axis'][:, 8]
    assert 0 < abs(delta).max() <= .01
    assert abs(delta[2:]-delta[:-2]).max() <= .01 and not delta[96:].any()
    check_authority(z, 0, gait.policy.bounds)
    w[0, 9] += 1.
    with pytest.raises(ValueError, match='torque limits'):
        check_authority(z, 0, gait.policy.bounds)


def shearing(sign=1, mirrored=False):
    s, gait = sample()
    gait.policy.kp = 25.
    reaction = np.array([[6., -8., 85.], [0., 0., 0.], [0., 0., 0.], [25., -16., 35.]])
    s.loads[0] = [106., 0., 0., 52.]
    if mirrored:
        s.loads[0] = s.loads[0, [1, 0, 3, 2]]
        reaction = reaction[[1, 0, 3, 2]] * [1., -1., 1.]
    jac = allocation.leg_jacobians(s.q[0])
    push = allocation.pressure_map(jac)
    raw = np.linalg.solve(push, -reaction[..., None])[..., 0].ravel()
    # A pre-existing target violation should block only the calf motors.
    gait.policy.bounds[0, 2::3] = 0.
    fb = allocation.Predictive(dict(mode='shear', gain=sign), 0., s, gait.ref)
    return s, gait, fb, raw


def test_shear_release_is_reflected_yaw_neutral_and_independent_of_blocked_calves():
    results = []
    for mirrored in (False, True):
        s, gait, fb, raw = shearing(mirrored=mirrored)
        out = fb.command(0, s, gait, raw, False)
        d = (out-raw).reshape(4, 3)
        results.append(d)
        assert not d[:, 2].any() and not d[s.loads[0] <= 5.].any()
        assert (np.linalg.norm(d[s.loads[0] > 5.], axis=1) > 0.).all()
        push = allocation.pressure_map(allocation.leg_jacobians(s.q[0]))
        df = -(push @ d[..., None])[..., 0]
        assert abs(np.cross(s.feet[0]-s.pos[0], df).sum(0)[2]) < 1.e-12
        rear = 2 if mirrored else 3
        face = [1., 1. if mirrored else -1., -.7]
        assert face @ df[rear] < 0.
        negative = shearing(-1, mirrored)[2]
        np.testing.assert_allclose(out+negative.command(0, s, gait, raw, False), 2.*raw)
        assert shearing(0, mirrored)[2].command(0, s, gait, raw, False) is raw
    np.testing.assert_allclose(results[1], results[0][[1, 0, 3, 2]]*[-1., 1., 1.], atol=1.e-12)


@pytest.mark.parametrize('event', ['third', 'lost', 'low', 'reverse', 'position', 'quiet',
                                   'braking', 'upward', 'other_diagonal'])
def test_shear_rechecks_both_feet_even_on_a_held_write(event):
    s, gait, fb, raw = shearing()
    assert fb.command(0, s, gait, raw, False) is not raw
    position = False
    if event == 'third':
        s.loads[0, 1] = 2.
    elif event == 'lost':
        s.loads[0, 0] = 0.
    elif event == 'low':
        s.loads[0, 3] = 5.
    elif event == 'reverse':
        s.world_velocity[0, 0] = -.8
        negative = allocation.Predictive(dict(mode='shear', gain=1), 0., s, gait.ref)
        assert negative.command(0, s, gait, raw, False) is raw
        return
    elif event == 'position':
        raw = s.q[0, allocation.LEG]
        position = True
    elif event == 'other_diagonal':
        s, gait, _, raw = shearing(mirrored=True)
    else:
        rear = {'quiet': [4., 2., 35.], 'braking': [-25., 16., 35.],
                'upward': [25., 16., -12.]}[event]
        push = allocation.pressure_map(allocation.leg_jacobians(s.q[0]))
        raw[-3:] = np.linalg.solve(push[-1], -np.asarray(rear))
    assert fb.command(1, s, gait, raw, position) is raw


def test_shear_slew_transition_and_force_mode_authority_check():
    s, gait, fb, raw = shearing()
    w = np.zeros((101, 19))
    for t in range(len(w)):
        if t == 2:
            gait.policy.bounds[0, 2::3] = -3.
        w[t, 7:] = fb.command(t, s, gait, raw, False)
    rows = np.zeros((len(w)+1, 59))
    rows[:, 10:14], rows[:, 20:32] = s.loads, s.q
    z = dict(fb.export(), write=w, rows=rows)
    delta = z['r_pred_axis'][:, 8]
    assert 0 < abs(delta).max() <= .01
    assert abs(delta[2:]-delta[:-2]).max() <= .01 and not delta[96:].any()
    check_authority(z, 0, gait.policy.bounds, 'shear')
    with pytest.raises(ValueError, match='mode'):
        check_authority(z, 0, gait.policy.bounds)
    w[0, 7] = 24.
    with pytest.raises(ValueError, match='torque limits'):
        check_authority(z, 0, gait.policy.bounds, 'shear')


def test_transfer_uses_next_solved_tick_and_release_heading():
    rows = np.zeros((44, 59))
    p = np.zeros((41, 4, 7))
    p[10, 2, 4:] = [6., -10., 20.]
    p[11, 2, 4:] = [7., -20., 40.]
    rows[3:, 10:14] = p[:, :, 6]
    rows[14, 50] = .011
    z = dict(rows=rows, r_pred_contact=p, r_heading=np.pi/2.,
             case=json.dumps(dict(name='synthetic', n=2)))
    out = transfer(z)
    assert out['RL_1_11_Ns'] == pytest.approx(-.1)
    assert out['RL_12_13_Ns'] == pytest.approx(-.2)
    assert out['RL_11_ratio'] == pytest.approx(.8)
    assert out['RL_12_mm'] == pytest.approx(11.)
    assert out['RL_13_ratio'] is None


def preloading(sign=1, mirrored=False):
    s, gait = sample()
    s.dq[0, [5, 6]] = -4.
    s.feet[0, [1, 2], 2] += .05
    reactions = np.array([[-3., 4., 65.], [0., 0., 0.], [0., 0., 0.], [4., -2., 88.]])
    if mirrored:
        mirror = [1, 0, 3, 2]
        s.loads = s.loads[:, mirror]
        s.dq = s.dq.reshape(3, 4)[:, mirror].reshape(1, 12)
        s.feet = s.feet[:, mirror] * [1., -1., 1.]
        reactions = reactions[mirror] * [1., -1., 1.]
    push = allocation.pressure_map(allocation.leg_jacobians(s.q[0]))
    native = np.linalg.solve(push, -reactions[..., None])[..., 0].ravel()
    fb = allocation.Predictive(dict(mode='preload', gain=sign), 0., s, gait.ref)
    assert fb.command(0, s, gait, native, False) is native
    s.feet[0, s.loads[0] == 0., 0] += .016
    assert fb.command(1, s, gait, native, False) is native
    s.feet[0, s.loads[0] == 0., 0] += .025
    return s, gait, fb, native


def test_early_damper_transfers_braking_without_adding_estimated_yaw_or_extending_the_leg():
    results = []
    for mirrored in (False, True):
        s, gait, fb, raw = preloading(mirrored=mirrored)
        out = fb.command(2, s, gait, raw, False)
        d = (out-raw).reshape(4, 3)
        results.append(d)
        free = s.loads[0] == 0.
        assert not d[:, 2].any() and not d[free, 0].any()
        assert (d[free, 1] * s.dq[0, 4:8][free] < 0.).all()
        push = allocation.pressure_map(allocation.leg_jacobians(s.q[0]))
        df = -(push @ d[..., None])[..., 0]
        df[free] = 0.
        assert df[:, 0].sum() < 0.
        assert abs(np.cross(s.feet[0]-s.pos[0], df).sum(0)[2]) < 1.e-12
        opposite = preloading(-1, mirrored)[2]
        np.testing.assert_allclose(out + opposite.command(2, s, gait, raw, False), 2.*raw)
        assert preloading(0, mirrored)[2].command(2, s, gait, raw, False) is raw
    np.testing.assert_allclose(results[1], results[0][[1, 0, 3, 2]]*[-1., 1., 1.], atol=1.e-12)


@pytest.mark.parametrize('event', ('land', 'low', 'contact', 'retract', 'position', 'outside'))
def test_preload_removes_both_sides_on_an_unexpected_odd_write(event):
    s, gait, fb, raw = preloading()
    assert fb.command(2, s, gait, raw, False) is not raw
    s.feet[0, [1, 2], 0] += .024
    if event == 'land':
        s.loads[0, 1] = 65.
    elif event == 'low':
        s.feet[0, 1, 2] -= .047
    elif event == 'contact':
        s.loads[0, 3] = 4.
    elif event == 'retract':
        s.feet[0, 2, 0] -= .03
    elif event == 'position':
        raw = (s.q[0] + gait.ref['kd'] * s.dq[0] / gait.ref['kp'])[allocation.LEG]
    elif event == 'outside':
        gait.policy.bounds[1, 4] = -.1
    assert fb.command(3, s, gait, raw, event == 'position') is raw


def test_damper_is_inactive_when_the_original_reaction_already_brakes_enough():
    s, gait, fb, raw = preloading()
    reaction = np.array([[-11., 4., 65.], [0., 0., 0.], [0., 0., 0.], [-12., -2., 88.]])
    push = allocation.pressure_map(allocation.leg_jacobians(s.q[0]))
    raw = np.linalg.solve(push, -reaction[..., None])[..., 0].ravel()
    assert fb.command(2, s, gait, raw, False) is raw


def test_swing_damping_waits_for_dissipative_thigh_motion_and_permits_inward_correction():
    s, gait, fb, raw = preloading()
    # The toe is moving forward from knee motion. Damping this thigh would
    # still do positive work at +2. Keep the stance allocation active.
    s.dq[0, 5] = 2.
    delta = (fb.command(2, s, gait, raw, False) - raw).reshape(4, 3)
    assert not delta[[1, 2]].any() and delta[[0, 3]].any()
    s.dq[0, 5] = -4.
    s.feet[0, [1, 2], 0] += .024
    raw[4] = 23.5*(-1.-s.dq[0, 5]/30.)
    out = fb.command(3, s, gait, raw, False)
    assert out[4] > raw[4]


@pytest.mark.parametrize('sign', (-1, 1))
def test_preload_arbitrary_contact_clips_and_force_limits_keep_both_slew_clocks(sign):
    s, gait, fb, raw = preloading(sign)
    w = np.zeros((101, 19))
    w[:2, 7:] = raw
    rows = np.zeros((len(w)+1, 59))
    rows[:, 10:14], rows[:, 20:32], rows[:, 32:44] = s.loads, s.q, s.dq
    for i in range(2, len(w)):
        s.feet[0, [1, 2], 0] += .028
        s.loads[0, 3] = 2. if i % 5 == 3 else 88.
        rows[i, 10:14] = s.loads[0]
        u = raw.copy()
        if i % 7 == 5:
            u[4] = 23.5 if sign > 0 else 23.5*(-1.+4./30.)
        w[i, 7:] = fb.command(i, s, gait, u, False)
    z = dict(fb.export(), write=w, rows=rows,
             case=json.dumps(dict(r_robust_predictive=dict(gain=sign))))
    delta = z['r_pred_axis'][:, 8]
    assert 0. < abs(delta).max() <= .01
    for steps in (1, 2):
        assert abs(delta[steps:]-delta[:-steps]).max() <= .01
    assert not delta[96:].any()
    check_authority(z, 0, gait.policy.bounds, 'preload')
    rows[2, 37] *= -1.
    with pytest.raises(ValueError, match='damping work'):
        check_authority(z, 0, gait.policy.bounds, 'preload')


def test_event_aligned_impact_uses_airborne_step_before_first_loaded_sample():
    rows = np.zeros((22, 59))
    p = np.zeros((20, 4, 7))
    p[11, 0, 4:] = [-31., -9., 102.]
    rows[2:, 10:14] = p[:, :, 6]
    rows[8:13, 46] = .04
    rows[12, 44] = .024
    rows[13, 44] = .034
    rows[11, 36] = -7.
    motors = np.zeros((20, 11, 12))
    motors[10, 9, 4] = .2
    z = dict(rows=rows, r_pred_contact=p, r_heading=0., r_pred_axis=motors,
             case=json.dumps(dict(name='event', n=1)))
    out = early_contact(z)
    assert out['FL_landing'] == 12 and out['FL_landing_x_N'] == -31.
    assert out['FL_approach_mps'] == pytest.approx(2.4)
    assert out['swing_work_J'] == pytest.approx(-.014)
    assert out['swing_positive_J'] == 0.
    assert 'RR_landing' not in out
