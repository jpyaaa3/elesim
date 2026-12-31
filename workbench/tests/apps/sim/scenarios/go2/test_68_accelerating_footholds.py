"""Footholds must anticipate the shaped command and the rising ready body."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.locomotion.command import Go2CommandShaper
from elesim_sim.robot.go2.locomotion.types import Go2Command
from elesim_sim.robot.go2.pympc_controller import (
    PyMpcGenesisController, accelerating_touchdown_candidates,
    stance_end_foothold, touchdown_candidates_world, touchdown_offsets_body,
)
from elesim_sim.robot.go2.foot_workspace import reachable
from workbench.tests.apps.sim.scenarios.go2.test_55_foot_workspace import LO, HI


@pytest.mark.parametrize('current,target,dt,expected_v,expected_x', [
    (Go2Command(), Go2Command(vx=.8), .2, [.24, 0., 0.], [.024, 0.]),
    (Go2Command(vx=.8), Go2Command(), .2, [.56, 0., 0.], [.136, 0.]),
    (Go2Command(vx=.2), Go2Command(vx=-.8), .3, [-.16, 0., 0.], [.006, 0.]),
    (Go2Command(), Go2Command(vx=.8), 1., [.8, 0., 0.], [.8- .8**2/2.4, 0.]),
    (Go2Command(), Go2Command(vx=.6, vy=.8), .25, [.18, .24, 0.], [.0225, .03]),
    (Go2Command(vx=.3, vy=-.2, yaw_rate=.1),
     Go2Command(vx=.3, vy=-.2, yaw_rate=.7), .5, [.3, -.2, .7], [.15, -.1]),
])
def test_preview_integrates_acceleration_braking_reversal_and_saturation(
        current, target, dt, expected_v, expected_x):
    s = Go2CommandShaper(current=current, target=target)
    s._zero_since_s = 3.
    v = s.preview(dt)
    np.testing.assert_allclose([v.vx, v.vy, v.yaw_rate], expected_v, atol=1e-12)
    np.testing.assert_allclose(s.preview_planar_displacement(dt), expected_x, atol=1e-12)
    assert (s.current, s.target, s._zero_since_s) == (current, target, 3.)
    assert s.update(dt) == v


@pytest.mark.parametrize('dt', [-.1, float('nan'), float('inf')])
def test_invalid_preview_time_is_rejected(dt):
    s = Go2CommandShaper()
    with pytest.raises(ValueError, match="command-shaper dt must be finite and non-negative"):
        s.preview(dt)
    with pytest.raises(ValueError, match="command preview dt must be finite and non-negative"):
        s.preview_planar_displacement(dt)


FEET = np.array([[.1934, .178, -.27], [.1934, -.178, -.27],
                 [-.1934, .178, -.27], [-.1934, -.178, -.27]])


def prediction(*, sign=1., yaw=0., current=.168, target=.8, speed=.05, height=.273,
               remaining=None):
    rotation = Rotation.from_euler('z', yaw).as_matrix()
    shaper = Go2CommandShaper(current=Go2Command(vx=sign*current),
                              target=Go2Command(vx=sign*target))
    times = np.full(4, .18) if remaining is None else np.asarray(remaining)
    return accelerating_touchdown_candidates(
        np.array([0., 0., height]), FEET, yaw_rotation=rotation,
        velocity_world=rotation @ np.array([sign*speed, 0., 0.]),
        command_shaper=shaper, yaw_rate=0., remaining_swing_s=times,
        stance_duration_s=.6/2.2, placement_scale=1.35, body_height_m=.30,
    )


def test_next_foot_anticipates_acceleration_and_restored_body_height():
    candidates, landing, end = prediction()
    s = Go2CommandShaper(current=Go2Command(vx=.168), target=Go2Command(vx=.8))
    np.testing.assert_allclose(landing[:, 0], s.preview_planar_displacement(.18)[0])
    np.testing.assert_allclose(end[:, 0], s.preview_planar_displacement(.18+.6/2.2+.06)[0])
    np.testing.assert_allclose(landing[:, 2], .30)
    np.testing.assert_allclose(end[:, 2], .30)
    old = touchdown_candidates_world(
        [0., 0., .273], touchdown_offsets_body(FEET, command_body=[.168, 0., 0.],
        yaw_rate=0., half_stance_s=.3/2.2, placement_scale=1.35),
        yaw_rotation=np.eye(3), velocity_world=[.05, 0., 0.],
        desired_velocity_world=[.168, 0., 0.], remaining_swing_s=.18,
    )
    assert np.all(candidates[:, 0] > old[:, 0]+.05)


@pytest.mark.parametrize('sign,leg', [(1., 2), (-1., 0)])
def test_accelerating_trailing_leg_is_reachable_at_landing_and_support_end(sign, leg):
    candidates, landing, end = prediction(sign=sign)
    result, feasible = stance_end_foothold(
        leg, candidates[leg], [0., 0., .273], np.eye(3), [sign*.05, 0., 0.],
        [sign*.168, 0., 0.], .18, .6/2.2, LO+.04, HI-.04,
        predicted_base_positions=(landing[leg], end[leg]),
    )
    assert feasible
    assert reachable(leg, result, landing[leg], np.eye(3), LO+.04, HI-.04)
    assert reachable(leg, result, end[leg], np.eye(3), LO+.04, HI-.04)
    assert result[2] == pytest.approx(.025)


def test_zero_height_forecast_does_not_lower_an_already_higher_body():
    _, landing, end = prediction(height=.33)
    np.testing.assert_allclose(landing[:, 2], .33)
    np.testing.assert_allclose(end[:, 2], .33)


def test_prediction_rotates_with_heading_and_does_not_modify_nominal_width():
    plain, landing, end = prediction()
    yaw = .7
    rot = Rotation.from_euler('z', yaw).as_matrix()
    turned, turned_landing, turned_end = prediction(yaw=yaw)
    np.testing.assert_allclose(turned, plain @ rot.T, atol=1e-12)
    np.testing.assert_allclose(turned_landing, landing @ rot.T, atol=1e-12)
    np.testing.assert_allclose(turned_end, end @ rot.T, atol=1e-12)
    np.testing.assert_allclose(plain[:, 1], FEET[:, 1])


def test_acceleration_forecast_preserves_the_established_cruise_stride():
    # GPU2 bf2b36a: expanding the steady lead by another 60 ms raised
    # backward pitch to 14 deg and cycle3 fell. Preserve the previously
    # stable cruise placement; extra load time belongs to the reach check.
    candidates, _, _ = prediction(current=.8, target=.8, speed=.8)
    expected = FEET[:, 0] + .8*.18 + .8*.5*(.6/2.2)*1.35
    np.testing.assert_allclose(candidates[:, 0], expected)


def test_each_future_recontact_uses_its_own_acceleration_interval():
    times = np.array([0., .1, .2, .3])
    candidates, landing, end = prediction(remaining=times)
    assert np.all(np.diff(landing[:, 0]) > 0.)
    assert np.all(np.diff(end[:, 0]) > 0.)
    assert candidates[3, 0]-FEET[3, 0] > candidates[0, 0]-FEET[0, 0]+.1


def test_combined_velocity_and_acceleration_travel_remains_bounded():
    s = Go2CommandShaper(current=Go2Command(vx=.3, vy=.4),
                          target=Go2Command(vx=.6, vy=.8))
    kwargs = dict(yaw_rotation=np.eye(3), velocity_world=[3., 4., 0.],
                  command_shaper=s, yaw_rate=0., stance_duration_s=.6/2.2,
                  placement_scale=1.35, body_height_m=.3)
    a, *_ = accelerating_touchdown_candidates([0.,0.,.3], FEET,
                         remaining_swing_s=np.ones(4), **kwargs)
    half = .5*(.6/2.2)
    lead = np.subtract(s.preview_planar_displacement(1.+half),
                       s.preview_planar_displacement(1.))*1.35
    correction = np.clip(.1*(np.array([3.,4.])-np.array([.3,.4])), -.04,.04)
    np.testing.assert_allclose(np.linalg.norm(a[:,:2]-FEET[:,:2]-lead-correction, axis=1), .15)


@pytest.mark.parametrize('backend', ['jax_mppi', 'acados'])
def test_controller_routes_both_liftoff_and_future_preview_through_one_prediction(backend):
    c = PyMpcGenesisController.__new__(PyMpcGenesisController)
    c._solver = SimpleNamespace(backend=backend)
    c._config = SimpleNamespace(foot_placement_scale=1.35, z_pos_des_m=.3)
    c._nominal_foot_offsets_body = FEET.copy()
    c._command_shaper = Go2CommandShaper(current=Go2Command(vx=.168),
                                       target=Go2Command(vx=.8))
    times = np.array([.18, .27, 0., .09])
    candidates, bases, rotations = c._predict_touchdowns(
        [0.,0.,.273], np.eye(3), [.05,0.,0.], [.168,0.,0.],
        [ .168,0.,0.], 0., times, .6/2.2)
    if backend == 'jax_mppi':
        expected, landing, end = prediction(remaining=times)
        np.testing.assert_allclose(candidates, expected)
        np.testing.assert_allclose(bases[:,0], landing)
        np.testing.assert_allclose(bases[:,1], end)
        np.testing.assert_array_equal(rotations, np.broadcast_to(np.eye(3), (4, 2, 3, 3)))
    else:
        assert bases is None
        assert rotations is None
        expected = touchdown_candidates_world([0.,0.,.273],
            touchdown_offsets_body(FEET, command_body=[.168,0.,0.], yaw_rate=0.,
                half_stance_s=.3/2.2, placement_scale=1.35),
            yaw_rotation=np.eye(3), velocity_world=[.05,0.,0.],
            desired_velocity_world=[.168,0.,0.], remaining_swing_s=times)
        expected[:, 2] = .025  # The CPU controller's existing flat floor.
        np.testing.assert_array_equal(candidates, expected)


@pytest.mark.parametrize("target_rate", [0., .4, -.4])
def test_held_heading_skips_only_the_redundant_yaw_preview(monkeypatch, target_rate):
    from unittest.mock import Mock

    c = PyMpcGenesisController.__new__(PyMpcGenesisController)
    c._solver = SimpleNamespace(backend='jax_mppi')
    c._config = SimpleNamespace(foot_placement_scale=1.35, z_pos_des_m=.3)
    c._nominal_foot_offsets_body = FEET.copy()
    shaper = Go2CommandShaper(current=Go2Command(vx=.1, yaw_rate=-0.),
                              target=Go2Command(vx=.6, yaw_rate=target_rate))
    c._command_shaper = shaper
    preview = Mock(wraps=shaper.preview_yaw_displacement)
    monkeypatch.setattr(shaper, "preview_yaw_displacement", preview)
    times = np.arange(8, dtype=float)[::2] / 30.
    rotation = Rotation.from_euler("xyz", [.2, -.1, .3]).as_matrix()
    rotation.setflags(write=False)
    duration = .6 / 2.2

    def predict(t):
        return c._predict_touchdowns([0., 0., .3], np.eye(3), [.1, 0., 0.],
            np.zeros(3), [.1, 0., 0.], 0., t, duration, base_rotation=rotation)

    _, bases, rotations = predict(times)
    assert bases.flags.owndata and rotations.flags.owndata
    if target_rate == 0.:
        preview.assert_not_called()
        np.testing.assert_array_equal(rotations, np.broadcast_to(rotation, rotations.shape))
    else:
        preview.assert_called_once()
        np.testing.assert_array_equal(preview.call_args.args[0],
                                      np.concatenate((times, times + duration + .06)))
        assert not np.array_equal(rotations[0, 1], rotation)
    rotations[0, 0] = 0.
    assert rotations[1, 0].any()
    with pytest.raises(ValueError, match="swing time"):
        predict([0., 0., np.nan, .1])


def sample_controller():
    from pathlib import Path
    from unittest.mock import Mock
    import pinocchio as pin
    from elesim_sim.robot.go2.mpc.config import Go2MpcConfig
    from elesim_sim.robot.go2.pympc_controller import contact_schedule
    root = next(p for p in Path(__file__).resolve().parents if (p/'payload').is_dir())
    model = pin.buildModelFromUrdf(
        str(root/'payload/data/models/assemblies/zed-mini/assets/go2/go2.urdf'),
        pin.JointModelFreeFlyer())
    q = pin.neutral(model)
    q[:3] = [0., 0., .273]
    q[7:] = np.tile([0., .9, -1.8], 4)
    dq = np.r_[.05, np.zeros(model.nv-1)]
    c = PyMpcGenesisController.__new__(PyMpcGenesisController)
    c._pin, c._model, c._data = pin, model, model.createData()
    c._frames = [model.getFrameId(leg+'_foot') for leg in ('FL','FR','RL','RR')]
    c._bridge = SimpleNamespace(read_pin_q_dq=lambda **kw: (q, dq))
    c._config, c._payload = Go2MpcConfig(), None
    c._solver = SimpleNamespace(backend='jax_mppi', horizon=30, dt=.02)
    c._command_scale = lambda: 1.
    c._normal_contact_forces = lambda: np.full(4, 40.)
    schedule = contact_schedule(.07, gait_hz=c._config.gait_hz,
                                duty=c._config.gait_duty, dt=.02, horizon=30)
    c._contact_gait = SimpleNamespace(update=lambda *args, need_horizon, **kw: (
        schedule.copy() if need_horizon(schedule[:, 0]) else schedule[:, :1].copy()),
        blocked=False, load=schedule[:,0].copy(), search=np.zeros(4,dtype=bool),
        swing_remaining=np.where(schedule[:,0] == 0., .15, 0.), time=.07)
    c._cmd = Go2Command(vx=.168)
    c._command_shaper = Go2CommandShaper(current=c._cmd, target=Go2Command(vx=.8))
    c._dt, c._sim_time, c._walk_started_s, c._settling = .01, 1., 0., False
    c._step_i, c._solve_stride = 0, 2
    c._last_contacts = np.ones(4)
    c._touchdowns = FEET.copy()
    c._was_searching = np.zeros(4,dtype=bool)
    c._nominal_foot_offsets_body = FEET.copy()
    c._foot_lower, c._foot_upper = np.tile(LO+.04,(4,1)), np.tile(HI-.04,(4,1))
    c._predict_touchdowns = Mock(wraps=c._predict_touchdowns)
    return c, q, schedule


def test_actual_sample_predicts_liftoff_and_next_stance_but_keeps_a_latched_swing():
    c, q, schedule = sample_controller()
    first, *_ = c._sample()
    assert c._predict_touchdowns.call_count == 2
    assert np.any(first.preview_footholds_world != first.footholds_world)
    swinging = schedule[:,0] == 0.
    assert swinging.any()
    c._last_contacts = schedule[:,0].copy()
    c._touchdowns = first.footholds_world.copy()
    q[0] += .05
    c._cmd = c._command_shaper.update(.1)
    second, *_ = c._sample()
    np.testing.assert_array_equal(second.footholds_world[swinging], first.footholds_world[swinging])
    assert c._predict_touchdowns.call_count == 3


def test_between_solves_sample_retains_actuation_state_without_unused_foothold_predictions(monkeypatch):
    c, q, schedule = sample_controller()
    first, *_ = c._sample()
    c._last_contacts = schedule[:,0].copy()
    c._touchdowns = first.footholds_world.copy()
    c._step_i = 1
    c._predict_touchdowns.reset_mock()
    actual = c._sample()
    assert c._predict_touchdowns.call_count == 0
    with monkeypatch.context() as patch:
        patch.setattr(c,'_force_solve_due',lambda contacts:True)
        reference = c._sample()
    np.testing.assert_array_equal(actual[0].contacts, reference[0].contacts[:, :1])
    assert actual[0].com_velocity is None
    for name in ('rpy', 'angular_velocity_body', 'footholds_world'):
        np.testing.assert_array_equal(getattr(actual[0], name), getattr(reference[0], name))
    assert len(actual) == len(reference) == 5
    for measured, expected in zip(actual[1:],reference[1:]):
        np.testing.assert_array_equal(measured,expected)
    assert np.any(reference[0].preview_footholds_world!=reference[0].footholds_world)
    # A support change must prepare a new force solve even on an odd tick.
    c._last_contacts[np.flatnonzero(schedule[:,0])[0]] = 0.
    c._predict_touchdowns.reset_mock()
    support_changed, *_ = c._sample()
    assert c._predict_touchdowns.call_count == 1
    np.testing.assert_array_equal(support_changed.preview_footholds_world,
                                  reference[0].preview_footholds_world)


def test_reverse_landing_shifts_toward_loaded_com_without_moving_base_prediction():
    c = PyMpcGenesisController.__new__(PyMpcGenesisController)
    c._solver = SimpleNamespace(backend='jax_mppi')
    c._config = SimpleNamespace(foot_placement_scale=1.35, z_pos_des_m=.3)
    c._nominal_foot_offsets_body = FEET.copy()
    c._reverse_start = True
    cmd = Go2Command(vx=-.08)
    c._command_shaper = Go2CommandShaper(current=cmd, target=cmd)
    yaw = Rotation.from_euler('z', 90, degrees=True).as_matrix()
    args = ([0., 0., .3], yaw, [0., -.08, 0.], [0., -.08, 0.],
            [-.08, 0., 0.], 0., np.full(4, .1), .6/2.2)
    unloaded, bases, _ = c._predict_touchdowns(*args)
    loaded, forecast, _ = c._predict_touchdowns(*args, com_forward=.10)
    np.testing.assert_allclose(loaded-unloaded, np.tile([0., .04, 0.], (4, 1)), atol=1e-12)
    np.testing.assert_array_equal(bases, forecast)
    np.testing.assert_array_equal(c._nominal_foot_offsets_body, FEET)
    c._reverse_start = False
    turning_into_reverse, _, _ = c._predict_touchdowns(*args, com_forward=.10)
    np.testing.assert_array_equal(turning_into_reverse, unloaded)


@pytest.mark.parametrize("times", [0.125, [0.125], np.full(8, 0.125)[::2]])
def test_touchdown_preview_broadcast_and_strides(times):
    shaper = Go2CommandShaper(current=Go2Command(.11, -.15, .2),
                             target=Go2Command(.31, .13, -.4))

    def forecast(t):
        return accelerating_touchdown_candidates(
            [0., 0., .3], FEET, yaw_rotation=Rotation.from_euler('z', .4).as_matrix(),
            velocity_world=[-.15, .27, .1], command_shaper=shaper, yaw_rate=.2,
            remaining_swing_s=t, stance_duration_s=.22, placement_scale=1., body_height_m=.3)

    expected = forecast(np.full(4, .125))
    for value, reference in zip(forecast(times), expected, strict=True):
        np.testing.assert_array_equal(value, reference)
    with pytest.raises(ValueError, match="remaining swing time"):
        forecast([0., np.nan, .1, .2])
