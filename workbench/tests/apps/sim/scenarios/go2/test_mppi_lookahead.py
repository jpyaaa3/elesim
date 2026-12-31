"""The optional predicted solve must not replace measured-contact braking."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from elesim_sim.robot.go2.locomotion.types import Go2Command
from elesim_sim.robot.go2.pympc_solver import NoFiniteTrajectory
from workbench.tests.apps.sim.scenarios.go2.torque_support import controller


@pytest.mark.parametrize("event", ["steady", "near", "xy", "yaw", "stop", "search", "blocked",
                                    "contact", "brake", "settling", "recovery", "command", "late", "infeasible"])
def test_prediction_commits_only_on_its_intended_tick_and_support(event):
    c, state = controller()
    c._step_i = 1
    c._lookahead = True
    c._brake_force_pending = False
    c._command_shaper = SimpleNamespace(target=Go2Command(vx=.2))
    c.lookahead_counts = dict(submitted=0, applied=0, discarded=0, synchronous=0)
    state = replace(state, simulation_time_s=.32)
    receive = Mock(return_value=np.tile([0., 0., 45.], (4, 1)))
    c._solver.prepare_prediction = Mock(return_value=(receive, Mock()))
    c._solver.solve = Mock(wraps=c._solver.solve)
    args = (state.feet_world, np.zeros((4, 3)), np.tile(np.eye(3), (4, 1, 1)), np.zeros(12))
    c._torques(state, *args)
    future = c._solver.prepare_prediction.call_args.args[0]
    assert future.simulation_time_s == pytest.approx(.33)
    assert not np.array_equal(future.com_position, state.com_position)
    receive.assert_not_called()
    c._step_i = 2
    if event == "contact":
        state.contacts[0] = 0.
    elif event == "brake":
        c._brake_force_pending = True
    elif event == "settling":
        c._settling = True
    elif event == "recovery":
        c._walking_recovery = True
    elif event == "near":
        c._command_shaper.target = Go2Command(vx=.203, vy=.003, yaw_rate=np.deg2rad(.49))
    elif event == "xy":
        c._command_shaper.target = Go2Command(vx=.204, vy=.004)
    elif event == "yaw":
        c._command_shaper.target = Go2Command(vx=.2, yaw_rate=np.deg2rad(.51))
    elif event == "stop":
        c._command_shaper.target = Go2Command()
    elif event == "search":
        c._contact_gait.search[0] = True
    elif event == "blocked":
        c._contact_gait.blocked = not c._contact_gait.blocked
    elif event == "command":
        c._command_shaper.target = Go2Command(vy=.2)
    elif event == "late":
        c._step_i += 2
    elif event == "infeasible":
        receive.side_effect = NoFiniteTrajectory("infeasible")
    use_prediction = event in ("steady", "near")
    assert c._needs_force_horizon(state.contacts[:, 0]) == (not use_prediction)
    c._torques(replace(state, simulation_time_s=.33), *args)
    assert receive.call_count == int(event in ("steady", "near", "infeasible"))
    assert c._solver.solve.call_count == int(not use_prediction)
    # Distinguish consuming a result from applying it to the measured support.
    expected_z = np.where(state.contacts[:, 0], 45. if use_prediction else 50., 0.)
    np.testing.assert_allclose(c._forces[:, 2], expected_z)
    assert c._prediction is None
    if event == "contact":
        np.testing.assert_array_equal(c._forces[0], 0.)


def test_waiting_for_speculative_gpu_work_does_not_commit_solver_state():
    from elesim_sim.robot.go2.pympc_solver import PyMpcForceSolver

    _, sample = controller()
    sample = replace(sample, simulation_time_s=.1)
    committed = []

    def dispatch(state, reference, contacts, **params):
        def receive():
            committed.append(params["elapsed_s"])
            return np.zeros(12), None, None, 0
        return receive, lambda: None

    backend = SimpleNamespace(dispatch_control=dispatch,
                              compute_control=lambda *a, **kw: dispatch(*a, **kw)[0]())
    adapter = PyMpcForceSolver(horizon=3, backend="jax_mppi", solver_factory=lambda: backend)
    adapter.solve(sample)
    _, wait = adapter.prepare_prediction(replace(sample, simulation_time_s=.12))
    wait()
    # Interrupted by braking before .12: the measured solve must start at .1.
    adapter.solve(replace(sample, simulation_time_s=.11))
    np.testing.assert_allclose(committed, [0., .01])


@pytest.mark.parametrize("fail", [False, True])
def test_measured_force_is_consumed_after_airborne_work_even_on_fault(fail):
    c, state = controller()
    state.contacts[1] = 0.
    events = []
    airborne = c._airborne_torques

    def cpu(*args):
        events.append("airborne")
        if fail:
            raise ValueError("failed swing")
        return airborne(*args)

    def submit(sample):
        events.append("submit")
        def receive():
            events.append("receive")
            return np.tile([0., 0., 45.], (4, 1))
        return receive

    c._solver.dispatch_measured = submit
    c._airborne_torques = cpu
    args = state, state.feet_world, np.zeros((4, 3)), np.tile(np.eye(3), (4, 1, 1)), np.zeros(12)
    if fail:
        with pytest.raises(ValueError, match="failed swing"):
            c._torques(*args)
    else:
        c._torques(*args)
    assert events == ["submit", "airborne", "receive"]


@pytest.mark.parametrize("fail", [False, True])
def test_previous_force_projection_overlaps_measured_solve_and_drains_on_fault(monkeypatch, fail):
    from elesim_sim.robot.go2 import pympc_controller as module

    c, state = controller()
    c._step_i = c._solve_stride
    events = []
    project = module.project_support_motor_limits

    def submit(sample):
        events.append("submit")

        def receive():
            events.append("receive")
            return np.tile([0., 0., 50.], (4, 1))

        return receive

    def track(*args):
        events.append("project")
        if fail:
            raise ValueError("projection failed")
        return project(*args)

    c._solver.dispatch_measured = submit
    monkeypatch.setattr(module, "project_support_motor_limits", track)
    args = state, state.feet_world, np.zeros((4, 3)), np.tile(np.eye(3), (4, 1, 1)), np.zeros(12)
    if fail:
        with pytest.raises(ValueError, match="projection failed"):
            c._torques(*args)
        np.testing.assert_array_equal(c._forces, np.zeros((4, 3)))
    else:
        c._torques(*args)
    assert events == ["submit", "project", "receive"]


@pytest.mark.parametrize("fail", [False, True])
def test_torque_history_is_prepared_before_receive_without_early_commit(monkeypatch, fail):
    from elesim_sim.robot.go2 import pympc_controller as module

    c, state = controller()
    c._step_i = c._solve_stride
    c._tau_filt[:] = np.linspace(-1., 1., 12)
    c._forces[:] = np.arange(12).reshape(4, 3)
    original = c._tau_filt.copy(), c._forces.copy()
    weight = module._filter_weight
    events = []

    def prepare(value):
        events.append("weight")
        if len(events) == 3 and fail:
            raise ValueError("bad filter")
        return weight(value)

    def receive():
        events.append("receive")
        np.testing.assert_array_equal(c._tau_filt, original[0])
        np.testing.assert_array_equal(c._forces, original[1])
        return np.tile([0., 0., 50.], (4, 1))

    def submit(sample):
        events.append("submit")
        return receive

    monkeypatch.setattr(module, "_filter_weight", prepare)
    c._solver.dispatch_measured = submit
    args = state, state.feet_world, np.zeros((4, 3)), np.tile(np.eye(3), (4, 1, 1)), np.zeros(12)
    if fail:
        with pytest.raises(ValueError, match="bad filter"):
            c._torques(*args)
    else:
        c._torques(*args)
    assert events == ["submit", "weight", "weight", "receive"]


@pytest.mark.parametrize("value", [-np.inf, -.2, .05, .4, 1., np.inf, np.nan])
def test_filter_weight_keeps_clipping_and_nan(value):
    from elesim_sim.robot.go2.pympc_controller import _filter_weight

    np.testing.assert_equal(_filter_weight(value), float(np.clip(value, .05, 1.)))
