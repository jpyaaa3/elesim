"""A lost foot may reposition without acquiring a fictitious contact."""
from types import SimpleNamespace

import numpy as np

from elesim_sim.robot.go2.brake_recovery import choose_brake_step, wrench_fraction


def bounds(limit):
    maps = np.tile(np.eye(3), (4, 1, 1))
    return maps, np.zeros((4, 3)), np.full((4, 3), limit)


def test_available_pitch_depends_on_foot_geometry_and_motor_limit():
    arms = np.array([[.2,.1,-.3],[.2,-.1,-.3],[-.2,.1,-.3],[-.2,-.1,-.3]])
    def capacity(load, pitch, limit):
        return wrench_fraction(arms, np.array(load), [0,0,180,pitch], [0,1,0],
                               bounds(limit), .5, 160)
    assert capacity([1,1,1,0], 0, 100) == 1.
    assert capacity([1,1,0,0], 20, 100) < .01
    assert capacity([1,1,1,0], 0, 40) < .6


def test_recovery_selects_only_free_reachable_foot_with_time_to_confirm():
    base = np.array([0.,0.,.30])
    feet = np.array([[.03,.13,.025],[.03,-.13,.025],[-.20,.13,.025],[-.20,-.13,.025]])
    zero = np.zeros(3)
    sample = SimpleNamespace(com_position=base, com_velocity=zero, desired_com_position=base,
                             desired_com_velocity=zero, desired_rpy=zero, rpy=zero,
                             desired_angular_velocity_body=zero, angular_velocity_body=zero,
                             mass_kg=18., inertia_body=np.eye(3))
    def choose(load, remaining=.29):
        return choose_brake_step(sample, feet, np.array([False,False,True,False]), np.array(load),
                                 bounds(200), 1., SimpleNamespace(optimization_friction=.5, fz_max_n=160),
                                 base, np.eye(3), feet-base, np.full((4,3),-3.), np.full((4,3),3.),
                                 .025, 11.48, np.full(4, remaining))
    assert choose([1,1,0,1]) is None
    step = choose([1,1,0,0])
    assert step is not None
    assert step.leg == 2 and step.started == 11.48
    assert choose([1,1,0,0], .04) is None
    # Same fully loaded endpoint is viable, but the chassis cannot bridge
    # the interval on the distant front pair with this inertia.
    feet[:2, 0] = .20
    assert choose([1,1,0,0]) is None


def test_braking_torque_dispatch_moves_one_search_foot_and_preserves_timeout():
    from dataclasses import replace
    from workbench.tests.apps.sim.scenarios.go2.torque_support import controller

    c, sample = controller()
    base = np.array([0.,0.,.30])
    c._bridge.last_q[:3] = base
    c._bridge.last_q[6] = 1.
    c._foot_lower = np.full((4, 3), -3.)
    c._foot_upper = -c._foot_lower
    c._settling = False
    c._walking_recovery = True
    sample.feet_world[:2, 0] = .03
    c._nominal_foot_offsets_body = sample.feet_world-base
    sample = replace(sample, com_position=base, desired_com_position=base,
                     angular_velocity_body=np.zeros(3), desired_rpy=np.zeros(3),
                     desired_angular_velocity_body=np.zeros(3))
    sample.contacts[2:] = 0
    gait = c._contact_gait
    gait.search[2:] = True
    gait.load[2:] = 0.
    gait.observed_normal[:] = [70., 70., 0., 0.]
    gait.confirmed[2:] = False
    gait.missing_age[2:] = .08
    jac = np.tile(.2*np.eye(3), (4,1,1))
    def tick():
        c._torques(sample, sample.feet_world, np.zeros((4,3)), jac, np.zeros(12))
    tick()
    step = c._brake_step
    assert step is not None
    assert step.leg in (2,3)
    c._sim_time += .03
    tick()
    assert c._brake_step is step
    assert not np.allclose(c._search_targets[step.leg], step.start)
    np.testing.assert_array_equal(gait.missing_age[2:], [.08,.08])
    np.testing.assert_array_equal(c._forces[2:], 0.)
    gait.observed_normal[step.leg] = 8.
    gait.observed_heights[step.leg] = .025
    tick()
    assert c._brake_step is None or c._brake_step.leg != step.leg
    assert not gait.confirmed[step.leg]


def test_wq_outward_roll_with_held_command_activates_recovery_before_release():
    from elesim_sim.robot.go2.brake_recovery import walking_recovery_required

    # GPU2 WQ, sim time 16.65. The operator did not release until 17.00.
    angles = np.deg2rad([16.98, -11.35])
    normal = np.array([0., 0., 0., 76.48])
    assert walking_recovery_required(angles, np.zeros(2), np.any(normal <= 5.), .10)
    assert walking_recovery_required([.20, 0.], [.70, 0.], True, .10)
    assert not walking_recovery_required([.20, 0.], [-.70, 0.], True, .10)


def test_right_pair_cannot_bridge_to_left_rear_even_if_endpoint_balances():
    from elesim_sim.robot.go2.brake_recovery import survives_transfer

    feet = np.array([[.2,.13,0.],[.2,-.13,0.],[-.2,.13,0.],[-.2,-.13,0.]])
    com = np.array([0.,0.,.3])
    axes = np.eye(3)[:2]
    force = np.array([0.,0.,180.])
    motors = bounds(200)
    assert wrench_fraction(feet-com, np.array([0,1,1,1]), np.r_[force, 0., 0.],
                           axes, motors, .5, 180.) == 1.
    sample = SimpleNamespace(rpy=np.array([.31,0.,0.]), angular_velocity_body=np.array([-0.1,0.,0.]),
                             inertia_body=np.eye(3)*.25, com_position=com)
    assert not survives_transfer(sample, feet, np.array([0,1,0,1]), 2, feet[2], .10, 1.,
                                 force, np.eye(3), motors,
                                 SimpleNamespace(optimization_friction=.5, fz_max_n=180))


def test_recovery_keeps_existing_highs_pool_when_single_thread_option_conflicts(monkeypatch):
    from elesim_sim.robot.go2 import brake_recovery as recovery

    calls = []
    def solve(*args, **kwargs):
        calls.append(kwargs.get("options"))
        return SimpleNamespace(status=4 if "options" in kwargs else 0)

    monkeypatch.setattr(recovery, "_use_existing_pool", False)
    monkeypatch.setattr(recovery, "linprog", solve)
    for _ in range(2):
        assert recovery._solve_recovery_lp([1.], method="highs").status == 0
    assert calls == [{"threads": 1}, None, None]


def test_infeasible_recovery_does_not_retry_or_change_thread_policy(monkeypatch):
    from elesim_sim.robot.go2 import brake_recovery as recovery

    calls = []
    def solve(*args, **kwargs):
        calls.append(kwargs["options"])
        return SimpleNamespace(status=2)

    monkeypatch.setattr(recovery, "_use_existing_pool", False)
    monkeypatch.setattr(recovery, "linprog", solve)
    assert recovery._solve_recovery_lp([1.], method="highs").status == 2
    assert calls == [{"threads": 1}]
    assert not recovery._use_existing_pool


def test_expired_confirmation_window_never_starts_force_solve():
    assert choose_brake_step(None, None, np.array([True, False, False, False]),
                             None, None, None, None, None, None, None, None, None,
                             .025, 0., np.array([.06 + .04, .2, .2, .2])) is None


def test_force_blocks_keep_foot_order_and_actuator_offsets():
    from scipy.linalg import block_diag
    from elesim_sim.robot.go2.brake_recovery import force_system

    arms = np.arange(12).reshape(4, 3) * .01
    axes = np.eye(3)[:2]
    maps = np.arange(36).reshape(4, 3, 3) * .02
    bias = arms * 5.
    limits = 20. + arms
    friction = [[1,0,-.5], [-1,0,-.5], [0,1,-.5], [0,-1,-.5]]
    for mask in range(1, 16):
        load = np.array([.5 if mask & (1 << i) else 0. for i in range(4)])
        active = np.flatnonzero(load)
        force, moment, rows, rhs, variables = force_system(
            arms, load, axes, (maps, bias, limits), .5, 160.)
        np.testing.assert_array_equal(force, np.tile(np.eye(3), len(active)))
        np.testing.assert_array_equal(moment, np.hstack([np.cross(axes, arms[i]) for i in active]))
        np.testing.assert_array_equal(rows, block_diag(*[
            np.vstack((maps[i], -maps[i], friction)) for i in active]))
        np.testing.assert_array_equal(rhs, np.concatenate([
            np.r_[limits[i]-bias[i], limits[i]+bias[i], np.zeros(4)] for i in active]))
        assert variables == [(None, None), (None, None), (0., 80.)] * len(active)


def test_missing_or_incompatible_binding_uses_public_solver(monkeypatch):
    from elesim_sim.robot.go2 import brake_recovery as recovery

    calls = []
    def solve(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status=0, success=True, x=[.75])

    monkeypatch.setattr(recovery, "_use_existing_pool", False)
    monkeypatch.setattr(recovery, "linprog", solve)
    for binding in (None, object()):
        monkeypatch.setattr(recovery, "_highs", binding)
        assert wrench_fraction(np.zeros((4, 3)), np.ones(4), [0,0,100,0],
                               [0,1,0], bounds(100), .5, 160) == .75
    assert len(calls) == 2
    assert all(call["method"] == "highs" for call in calls)
