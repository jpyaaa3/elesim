from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_straight as brake
from workbench.research.experiments import go2_robust_straight_trials as trial


def fixture():
    feet = np.array([[[.2, .12, 0.], [.2, -.12, 0.], [-.2, .12, 0.], [-.2, -.12, 0.]]])
    sample = SimpleNamespace(q=np.array([[0.] * 4 + [.9] * 4 + [-1.8] * 4]),
                             dq=np.zeros((1, 12)), pos=np.array([[1., 2., .3]]), feet=feet,
                             loads=np.array([[52., 0., 3., 64.]]), rot=Rotation.identity(1),
                             rpy=np.array([[0., 0., .02]]), omega=np.array([[0., 0., .1]]),
                             world_velocity=np.array([[.8, .02, .12]]))
    policy = SimpleNamespace(kp=50., kd=.79, bounds=np.array([[-3.] * 12, [3.] * 12]))
    return sample, SimpleNamespace(policy=policy, ref=dict(kp=np.full(12, 90.), kd=np.full(12, 6.)))


def test_sign_support_and_one_20ms_step_across_pd_switch():
    s, gait = fixture()
    plus, minus, zero = [brake.BrakeFeedback(g, 0., s) for g in (1, -1, 0)]
    native = np.linspace(-2., 2., 12)
    assert zero.command(0, s, gait, native, False) is native
    first = plus.command(0, s, gait, native, False)
    other = minus.command(0, s, gait, native, False)
    np.testing.assert_allclose(first + other, native * 2.)
    assert (first != native).any()
    np.testing.assert_array_equal(first[3:9], native[3:9])
    s.loads[0, 0] = 0.
    target = s.q[0, brake.LEG]
    second = plus.command(1, s, gait, target, True)
    np.testing.assert_array_equal(second[:9], target[:9])
    assert (second[9:] != target[9:]).any()
    for k in range(2, 100):
        s.world_velocity *= -1.
        plus.command(k, s, gait, target, True)
    trace = plus.export()
    assert trace['r_robust_tick'].shape == (100, 17)
    command = trace['r_robust_axis'][:, 6, :]
    assert abs(command).max() <= .04
    assert abs(command[2:] - command[:-2]).max() <= .01
    np.testing.assert_array_equal(command[96:], 0.)
    np.testing.assert_array_equal(trace['r_robust_axis'][1, 1], 90.)


def test_symmetric_headroom_respects_torque_and_joint_limits():
    s, gait = fixture()
    q = s.q[0]
    v = np.zeros(12)
    v[3] = 15.
    kp, kd = np.full(12, 50.), np.full(12, .79)
    bounds = gait.policy.bounds.copy()
    bounds[0, 2] = q[2]
    raw = np.zeros(12)
    raw[3] = 11.75
    raw[6] = -23.5
    result = brake.protect(raw, False, q, v, kp, kd, bounds, np.ones(12))
    np.testing.assert_array_equal(result[-1, [2, 3, 6]], raw[[2, 3, 6]])
    assert 0. < result[-1, 1] <= .25
    raw[3] += .01
    with pytest.raises(ValueError, match='envelope'):
        brake.protect(raw, False, q, v, kp, kd, bounds, np.ones(12))


def test_only_measured_contact_can_generate_moment():
    s, _ = fixture()
    xy = s.feet[0, :, :2]
    f = np.array([.5, -.5, -1.])
    result = brake.distribute(xy, s.loads[0], f, .1)
    np.testing.assert_allclose(result.sum(0), f)
    arms = xy - np.average(xy, weights=np.maximum(s.loads[0] - 5., 0.), axis=0)
    torque = (arms[:, 0] * result[:, 1] - arms[:, 1] * result[:, 0]).sum()
    assert torque == pytest.approx(.1)
    np.testing.assert_array_equal(brake.distribute(xy, np.zeros(4), f, 3.), 0.)
    extreme = brake.distribute(xy, s.loads[0], 1000 * f, -3.)
    assert (np.linalg.norm(extreme, axis=1) <= .12 * np.maximum(0., s.loads[0] - 5.) + 1e-12).all()


def test_interception_is_local_and_uses_native_owner(monkeypatch):
    s, gait = fixture()
    owner = object.__new__(brake.RobustStraight)
    owner.gait, owner.case, owner.probe = gait, dict(n=2, r_robust_straight=1), None
    records = []
    robot = SimpleNamespace(control_dofs_force=lambda u, **kw: records.append((u, kw)))
    gait.robot, gait.heading = robot, [0.]
    native = np.zeros(12)

    def step(self, k, obs):
        if k == 3:
            raise ValueError('native protection')
        gait.robot.control_dofs_force(native, dofs_idx_local=list(range(12)))

    monkeypatch.setattr(brake.RepairRegression, 'step', step)
    for i in range(3):
        owner.step(i, s)
        assert gait.robot is robot
    assert len(records) == 3
    assert records[0][0] is records[1][0] is native
    assert records[2][0].any()
    assert records[2][1] == records[1][1]
    with pytest.raises(ValueError, match='native protection'):
        owner.step(3, s)
    assert gait.robot is robot
    assert len(records) == 3


def test_probe_plan_changes_only_signed_flag_and_name():
    source = [dict(key=k, name=f'full-R-RFixed-{k}-{i:03d}', path='RFixed', n=200, boot=True,
                   r_home=True, repair_home=True, r_research_arm=False, r_research_samples=False,
                   r_receive_mm=40., wait=i, source=i%2 + 1)
              for k, count in [('W', 160), ('S', 5)] for i in range(count)]
    plan = trial.probes(source)
    assert len(plan) == len({c['name'] for c in plan}) == 15
    for sign, gain in trial.PROBES:
        for suffix in trial.STARTS:
            original = next(c for c in source if c['name'] == 'full-R-RFixed-' + suffix)
            assert dict(original, name='straight-' + sign + '-' + original['name'],
                        r_robust_straight=gain) in plan
    source[138]['r_research_arm'] = True
    with pytest.raises(ValueError, match='mismatched'):
        trial.probes(source)
