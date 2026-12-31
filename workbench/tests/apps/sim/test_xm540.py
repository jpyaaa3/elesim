from pathlib import Path

import numpy as np
import pytest
import yaml

from elesim_sim.config import load_app_config
from elesim_sim.robot.arm.rates import command_rates
from elesim_sim.robot.arm.xm540 import AMP, MotorBank, MotorSettings, COMPLIANT, NORMAL

ROOT = Path(__file__).resolve().parents[4]


def bank(profile='normal'):
    cfg = load_app_config(str(ROOT/'payload/config/sim/config.yaml'))
    params, mapping = cfg.sim_param, cfg.mapping_config
    return MotorBank(params,mapping,command_rates(params,mapping),MotorSettings(profile))


def test_deployment_parity():
    robot = yaml.safe_load((ROOT/'payload/config/robot/default.yaml').read_text())['arm']
    native = (ROOT/'payload/runtime/native/robot/native_arm/control.cpp').read_text()
    cfg = load_app_config(str(ROOT/'payload/config/sim/config.yaml'))
    settings = MotorSettings.from_config(cfg.sim_config)
    assert settings.gains == NORMAL
    for index,axis in enumerate(('linear','roll','seg1','seg2')):
        record=robot['motor_gains'][str(index+1)]
        assert settings.gains[index] == tuple(record['position'][k] for k in 'pid')
        assert settings.goal_current_ma[index] == record.get('goal_current_ma',robot['current_limit_ma'])
        assert cfg.sim_param.arm_velocity[index] == robot['profile_vel_'+axis]
        assert cfg.sim_param.arm_acceleration[index] == robot['profile_acc_'+axis]
    assert ', '.join('{%d, %d}'%(p,d) for p,i,d in COMPLIANT) in native
    assert 'current_raw(4000)' in native


@pytest.mark.parametrize("profile,cap",[('normal',4400),('compliant',4000)])
def test_motor_envelopes(profile,cap):
    m=bank(profile)
    np.testing.assert_allclose(m.ratio,[np.deg2rad(2000),2,5,5])
    assert m.settings.current_raw == (cap*100//269,)*4
    np.testing.assert_allclose(m.limit/m.effort_per_amp, AMP*(cap*100//269))
    lo,hi=m.force_bounds(m.free)
    np.testing.assert_allclose(hi,0.)
    np.testing.assert_allclose(lo,-m.limit)
    lo,hi=m.force_bounds(-m.free)
    np.testing.assert_allclose(lo,0.)
    np.testing.assert_allclose(hi,m.limit)
    assert all(m.kp>0) and all(m.ki==0)
    assert all(m.kv[2:]>0)


def test_reversal_carries_speed_and_stops_at_encoder_goal():
    m=bank()
    q=np.array([-.09,-.2,-.2,-.1])
    goal=np.array([-.12,-1.,-.45,-.52])
    for i in range(400):
        before=m.velocity.copy()
        q=m.step(q,m.high if i<35 else goal)
        assert np.all(abs(m.velocity)<=m.speed+1e-9)
        assert np.all(abs(m.velocity-before)<=m.accel*m.dt+1e-9)
        if i==35:
            assert np.all(m.velocity>0)
    np.testing.assert_allclose(m.velocity,0.,atol=1e-8)
    assert np.all(np.abs(q-goal)<=.5/np.abs(m.scale))
    m.reset()
    assert not m.velocity.any()


def test_automatic_handoff_matches_registers_and_restores_manual_profile():
    m = bank()
    home = np.array([-.12, 0., -np.deg2rad(34.), np.deg2rad(34.)])

    def ticks(q):
        oriented = np.rint((q - m.origin)*m.scale + m.base_ticks).astype(int)
        oriented[3] = 4095 - oriented[3]
        return oriented

    # Roll at zero maps to 2047.5 ticks. Both modes must round to even.
    q = home.copy()
    for _ in range(20):
        q = m.step(q, home)
    np.testing.assert_array_equal(ticks(q), [2730, 2048, 114, 114])
    q = m.step(q, home, automatic=True)
    np.testing.assert_array_equal(ticks(q), [2730, 2048, 114, 114])
    following = home + [.0004, .009, .0028, -.0028]
    q = m.step(q, following, automatic=True)
    np.testing.assert_array_equal(ticks(q), [2721, 2059, 123, 123])
    assert not m.velocity.any()
    manual = m.step(q, home)
    assert m.automatic_reference is None
    assert m.velocity.any() and np.all(abs(m.velocity) <= m.accel*m.dt + 1e-9)
    assert not np.array_equal(ticks(manual), ticks(home))


def test_automatic_large_jump_keeps_software_slew_and_compliance_keeps_profile():
    m = bank()
    start = np.array([-.11, -.2, -.1, -.1])
    direct = m.step(start, m.high, automatic=True)
    assert np.all(abs(direct-start) <= m.speed*m.dt + .5/abs(m.scale))
    assert not m.velocity.any()
    m.reset()
    assert m.automatic_reference is None
    soft = bank('compliant')
    profiled = soft.step(start, m.high, automatic=True)
    np.testing.assert_allclose(profiled, bank('compliant').step(start, m.high))
    assert np.all(profiled < direct)
    assert soft.automatic_reference is None


def test_installation_limits_do_not_teleport_an_outside_reference():
    from dataclasses import replace

    cfg = load_app_config(str(ROOT/'payload/config/sim/config.yaml'))
    params = replace(cfg.sim_param, roll_rate=.001)
    mapping = replace(cfg.mapping_config, linear_u_limit=199.)
    m = MotorBank(params, mapping, command_rates(params, mapping), MotorSettings())
    q = np.array([-.12, .1, 0., 0.])
    for _ in range(300):
        q = m.step(q, m.low)
        assert np.all(np.abs(m.velocity) <= m.speed+1e-9)
    assert q[0] == pytest.approx(-.0995, abs=.5/abs(m.scale[0]))


def test_profile_overrides_and_identity(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from elesim_sim.simulation.physics_profile import make_profile

    source = ROOT/'payload/config/sim/config.yaml'
    data = yaml.safe_load(source.read_text())
    arm = data['simulation']['arm']
    arm['position_pid'][2] = [812, 4, 12]
    arm['goal_current_ma'][2] = 1900
    path = tmp_path/'custom.yaml'
    path.write_text(yaml.safe_dump(data))
    cfg = load_app_config(str(path))
    params, mapping = cfg.sim_param, cfg.mapping_config
    rates = command_rates(params, mapping)
    model = MotorBank(params, mapping, rates, MotorSettings.from_config(cfg.sim_config))
    assert model.ki[2] > 0 and np.count_nonzero(model.ki) == 1
    def describe(profile):
        return make_profile(replace(cfg.sim_config, arm_motor_profile=profile),
                            params, SimpleNamespace(mpc_physical_friction=.8), source,
                            command_rates=rates)
    normal, compliant = describe('normal'), describe('compliant')
    assert normal['sha256'] != compliant['sha256']
    assert normal['gains']['automatic_goal'] == 'step_ticks_v1'
    assert compliant['gains']['automatic_goal'] == 'profile'
    assert normal['gains']['position_pid'][2] == [812, 4, 12]
    assert compliant['gains']['position_pid'][2] == list(COMPLIANT[2])
    assert compliant['gains']['current_raw'][2] == 190000//269


def test_driving_at_free_speed_blocks_integrator_but_allows_braking():
    from unittest.mock import Mock
    from elesim_sim.robot.arm.actuation import PositionActuator
    from elesim_sim.robot.arm.gear_chain import bend_groups

    cfg = load_app_config(str(ROOT/'payload/config/sim/config.yaml'))
    params, mapping = cfg.sim_param, cfg.mapping_config
    settings = MotorSettings(position_pid=((100, 4, 0),)*4)
    m = MotorBank(params, mapping, command_rates(params, mapping), settings)
    entity = Mock(_solver=None)
    entity.get_dofs_position.return_value = np.zeros(12)
    velocity = np.zeros(12)
    velocity[0] = m.free[0]
    entity.get_dofs_velocity.side_effect = lambda dofs_idx_local: velocity[list(dofs_idx_local)]
    servo = PositionActuator(entity, range(12), 0, roll_dof=1, dt=m.dt,
                             groups=bend_groups(range(2, 12)), motors=m)
    q = np.zeros(12)
    q[0] = .0001
    servo.command(q)
    assert servo.integral[0] == 0
    servo.command(-q)
    assert servo.integral[0] < 0
    m.step(np.zeros(4), m.high)
    assert m.velocity.any()
    servo.disable()
    assert not m.velocity.any() and not servo.integral.any()


def test_roll_can_cross_single_turn_in_both_directions():
    motors = bank()
    for roll in (-np.pi, -.75*np.pi, 0., .75*np.pi, np.pi):
        pose = np.array([-.1, roll, 0., 0.])
        motors.reset()
        result = motors.step(pose, pose, automatic=True)
        assert abs(result[1]-roll) <= np.pi/4095
