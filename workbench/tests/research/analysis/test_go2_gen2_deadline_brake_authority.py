import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, leg_angles
from workbench.research.analysis import go2_gen2_deadline_brake_authority as brake
from workbench.research.analysis import go2_gen2_deadline_sensor_gap as sensors
from workbench.research.experiments.go2_gen2_actor import Actor


@pytest.mark.parametrize("center", [True, False])
def test_foot_order_and_derivative(center):
    rng = np.random.default_rng(122930)
    q = np.repeat([0., .75, -1.65], 4)[None] + rng.uniform(-.2, .2, (12, 12))
    dq = rng.normal(size=q.shape)
    pos, rate = sensors.leg_motion(q, dq, center=center)
    origin = sensors.leg_motion(q, dq, center=False)[0]
    np.testing.assert_allclose(leg_angles(origin).reshape(-1, 12), q[:, LEG_ORDER], atol=1.e-12)
    np.testing.assert_allclose(np.linalg.norm(pos-origin, axis=2), .002 if center else 0., atol=1.e-12)
    plus = sensors.leg_motion(q+dq*1.e-6, dq, center=center)[0]
    minus = sensors.leg_motion(q-dq*1.e-6, dq, center=center)[0]
    np.testing.assert_allclose(rate, (plus-minus)/2.e-6, atol=1.e-9)


def test_estimate_rotating_single_support_and_missing():
    q = np.tile(np.repeat([0., .78, -1.53], 4), (2, 1))
    rpy = np.array([[.1, -.25, .43], [0., 0., 0.]])
    gyro = np.array([[.1, .2, -.8], [0., 0., 0.]])
    loads = np.array([[1., 55., 5., 0.], [0., 7., 0., 1.]])
    velocity, valid = sensors.estimate(rpy, gyro, loads, q, q*0.)
    foot = sensors.leg_motion(q, q*0.)[0][0, 1]
    expected = Rotation.from_euler("xyz", rpy[0]).apply(-np.cross(gyro[0], foot))
    np.testing.assert_allclose(velocity[0], expected, atol=1.e-12)
    assert valid.tolist() == [True, False] and np.isnan(velocity[1]).all()


def test_vertical_velocity_does_not_change_features_or_brake_direction():
    actor = Actor.__new__(Actor)
    actor.reset()
    actor.stamp = 0
    obs = np.zeros(52)
    obs[6:9] = [.6, -.23, .45]
    obs[12:16] = [80., 90., 0., 0.]
    obs[16:28] = np.repeat([-.1, .8, -1.6], 4)
    neg = obs.copy()
    neg[8] *= -1
    for f in (brake._basis, lambda x: actor.features(18, brake._support(x), 1.)):
        np.testing.assert_array_equal(f(obs), f(neg))
    assert np.any(brake._basis(obs))
    assert not brake._basis(obs)[LEG_ORDER][6:].any()
    obs[12] = 7.
    assert not brake._basis(obs).any()


def test_proposal_must_reference_an_existing_post_release_choice():
    obs = np.zeros(52)
    obs[6], obs[12:16] = .35, 75.
    ids = np.full(7, -1)
    ids[3] = 0
    opts = np.zeros((1, 37))
    opts[0, :4], opts[0, 7] = [10, 3, .2, .2], 1.
    weights = opts[0, 7:]*.2
    raw = np.tanh(.2)*brake._basis(obs)
    assert brake._verify_choice(14, 9, obs, ids, opts, weights, raw) == 10
    with pytest.raises(ValueError, match="unverified"):
        brake._verify_choice(14, 11, obs, ids, opts, weights, raw)
    ids[3] = -1
    with pytest.raises(ValueError, match="basis mismatch"):
        brake._verify_choice(14, 9, obs, ids, opts, weights, raw)


def test_odd_release_holds_prior_walking_offset_without_brake_credit():
    n = 25
    targets, frames, writer, trace = (np.zeros(shape) for shape in
                                      [(n, 50), (n+1, 59), (n, 19), (n, 39)])
    targets[:, 0] = np.arange(n)
    frames[:, 0] = np.arange(n+1)
    writer[:, 0] = 1
    obs = np.zeros((n, 52))
    obs[0, 0] = .8
    targets[:2, 14] = targets[:2, 38] = .01
    writer[:2, 7] = trace[:2, 15] = .2
    z = dict(robust_targets=targets, rows=frames, write=writer, trace=trace,
             rl_index=np.full((13, 7), -1), rl_options=np.zeros((0, 37)), robust_feedback=obs,
             robust_policy_raw=np.zeros((n, 12)), robust_phase=np.array(["walk"]+["decel"]*24))
    result = brake.window(z, 1, np.zeros(30))
    assert result["peak_nm"] == 0. and result["servo_peak_nm"] == .2
    assert result["choices"][0]["tick"] == 1 and len(result["choices"]) == 12
    assert not brake.window(z, 2, np.zeros(30))["complete"]
    writer[5, 7] = trace[5, 15] = .1
    with pytest.raises(AssertionError):
        brake.window(z, 1, np.zeros(30))
