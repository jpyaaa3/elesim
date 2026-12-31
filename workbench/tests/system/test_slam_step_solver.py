"""Exercise the deployed torque/MPPI handshake on the host without a GPU."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from elesim_sim.robot.go2 import pympc_controller as controller
from elesim_sim.robot.go2.pympc_jax import JaxMppiSolver, _MppiInputLayout
from elesim_sim.robot.go2.pympc_solver import NoFiniteTrajectory, PyMpcForceSolver, PyMpcInput
from workbench.tests.system import slam_step_solver as probe


class _Clock:
    def __init__(self):
        self.wall = self.cpu = 0.
        self.calls = []

    def advance(self, name, ms, cpu=None):
        self.calls.append(name)
        self.wall += ms / 1000.
        self.cpu += (ms if cpu is None else cpu) / 1000.

    def perf_counter(self):
        return self.wall

    def thread_time(self):
        return self.cpu


def _trial(monkeypatch, *, cost=9., swing_error=False):
    clock = _Clock()
    monkeypatch.setattr(probe, "time", clock)

    class Feedback:
        def copy_to_host_async(self):
            clock.advance("async", .1)

        def block_until_ready(self):
            pytest.fail("unexpected synchronization")

        def __array__(self, dtype=None, copy=None):
            clock.advance("materialize", 3., cpu=.2)
            return np.array([0., 0., 2.] * 4 + [cost], dtype=dtype)

    def optimize(packet, mean, key):
        assert packet.dtype == np.float32
        clock.advance("submit", .4, cpu=.3)
        return "solution", key + 1, Feedback()

    # Replace the GPU and physical I/O only. Exercise real packing, dispatch,
    # receipt, validation, motor constraints and support projection.
    backend = JaxMppiSolver.__new__(JaxMppiSolver)
    backend.horizon, backend.dt = 2, .02
    backend._mean, backend._zero_mean, backend._key = None, "zero", 0
    backend._input_layout = _MppiInputLayout(2)
    backend._jax = SimpleNamespace(device_put=lambda packet, device: packet)
    backend.device, backend._optimize = object(), optimize
    walk = controller.PyMpcGenesisController.__new__(controller.PyMpcGenesisController)
    walk._solver = PyMpcForceSolver(horizon=2, backend="jax_mppi", solver_factory=lambda: backend)
    walk._pin = Mock()
    walk._pin.ccrba.side_effect = lambda: clock.advance("pin", .2)
    walk._pin.getFrameJacobian.side_effect = lambda: clock.advance("jac", .1)
    walk._bridge = SimpleNamespace(read_pin_q_dq=lambda: clock.advance("bridge", .3))
    walk._payload = SimpleNamespace(measure=lambda: clock.advance("payload", .4),
                                    observe_without_dynamics=lambda: None)
    walk._payload.apply = lambda: walk._payload.measure()
    walk._state_reader = SimpleNamespace(read=lambda: clock.advance("read", .5, cpu=.25))
    walk._entity = SimpleNamespace(control_dofs_force=lambda value: clock.advance("write", .6))
    monkeypatch.setattr(controller, "stance_end_foothold", lambda: clock.advance("foot", .7))
    walk._aux_pd_torque = lambda vel: np.zeros(12)
    walk._stance_damping_reference = lambda *args: np.zeros(12)
    walk._gravity_candidate = lambda *args: False
    walk._swing_previous_contacts = lambda contacts: contacts
    walk._can_predict = lambda contacts: False
    walk._force_solve_due = lambda contacts: True
    walk._set_swing_damping = lambda swing: None
    walk._torque_scale = lambda: 1.
    walk._contact_gait = controller.ContactGatedGait()
    walk._contact_gait.load[:] = 1.
    monkeypatch.setattr(controller.ContactGatedGait, "update", lambda self: clock.advance("gait", .4, cpu=.3))
    walk._config = SimpleNamespace(force_filter_alpha=1., tau_filter_alpha=1.,
                                   optimization_friction=.55, fz_max_n=180.)
    walk._last_contacts, walk._step_i = np.ones(4), 2
    walk._forces, walk._tau_filt, walk._tau_lim = np.zeros((4, 3)), np.zeros(12), np.full(12, 20.)
    walk._timing_sink = None
    zero, feet = np.zeros(3), np.zeros((4, 3))
    state = PyMpcInput(zero, zero, zero, zero, feet, zero, zero, zero, zero, feet,
                       np.ones((4, 2)), 12., np.eye(3), simulation_time_s=.02)

    def sample():
        walk._contact_gait.update()
        walk._bridge.read_pin_q_dq()
        walk._pin.ccrba()
        for _ in range(4):
            walk._pin.getFrameJacobian()
        walk._payload.apply()
        controller.stance_end_foothold()
        return state, feet, feet, np.tile(np.eye(3), (4, 1, 1)), np.zeros(12)

    def swing(*args):
        clock.advance("swing", 1., cpu=.8)
        if swing_error:
            raise RuntimeError("swing fault")
        return np.zeros(12), None

    def step():
        tau = walk._torques(*walk._sample())
        walk._entity.control_dofs_force(tau)
        return tau

    walk._step, walk._sample, walk._airborne_torques = step, sample, swing
    timing = SimpleNamespace(scene=SimpleNamespace(go2=SimpleNamespace(_controller=walk)), current={})
    return timing, walk, backend, clock, state


def test_measured_solve_separates_swing_and_implicit_wait(monkeypatch):
    timing, walk, backend, clock, _ = _trial(monkeypatch)
    original = walk._solver.dispatch_measured, backend.dispatch_control, controller.stance_end_foothold
    with probe.profile_solver(timing):
        walk._entity.control_dofs_force(None)  # A separate command on the same entity.
        walk._state_reader.read()             # Telemetry may prefetch the snapshot.
        np.testing.assert_allclose(walk._step(), [0., 0., -2.] * 4)
        assert clock.calls[-5:] == ["submit", "async", "swing", "materialize", "write"]
        assert backend._key == 1 and backend._mean == "solution"
        assert walk._solver._last_simulation_time == .02
        row = timing.current
        assert set(row) == set(probe.SOLVER_FIELDS) - {"walk_sample_read", "walk_sample_read_cpu"}
        assert all(isinstance(value, float) for value in row.values())
        expected = dict(walk_step=7.5, walk_state_read=.5, walk_sample=2.4, walk_bridge=.3,
                        walk_sample_cpu=2.3, walk_state_read_cpu=.25, walk_gait=.4, walk_gait_cpu=.3,
                        walk_pin=.6, walk_payload=.4, walk_foothold=.7, walk_torques=4.5,
                        walk_swing=1., walk_force_write=.6, solver_dispatch=.5, solver_dispatch_cpu=.4,
                        solver_overlap=1., solver_overlap_cpu=.8, solver_receive=3., solver_receive_cpu=.2,
                        jax_dispatch=.5, jax_dispatch_cpu=.4, jax_submit=.4, jax_submit_cpu=.3,
                        jax_pack_cpu=0., jax_result=3., jax_result_cpu=.2)
        assert {key: row[key] for key in expected} == pytest.approx(expected)
        timing.current = {}
        walk._force_solve_due = lambda contacts: False
        walk._step()
        assert "walk_swing" in timing.current
        assert not any(name.startswith(("solver_", "jax_")) for name in timing.current)
        assert "walk_constraints" not in timing.current and "walk_projection" not in timing.current
    assert (walk._solver.dispatch_measured, backend.dispatch_control, controller.stance_end_foothold) == original
    assert "_torques" not in vars(walk)


@pytest.mark.parametrize("swing_error", [False, True])
def test_faults_preserve_order_and_restore_probes(monkeypatch, swing_error):
    timing, walk, backend, clock, _ = _trial(monkeypatch, cost=1. if swing_error else np.inf,
                                             swing_error=swing_error)
    expected = RuntimeError if swing_error else NoFiniteTrajectory
    with pytest.raises(expected, match="swing fault" if swing_error else "no finite"):
        with probe.profile_solver(timing):
            walk._step()
    assert clock.calls[-3:] == ["async", "swing", "materialize"]
    assert clock.calls.count("materialize") == 1
    assert backend._key == int(swing_error)
    assert ("solver_validate" in timing.current) == swing_error
    assert timing.current["jax_result"] == pytest.approx(3.)
    assert "walk_force_write" not in timing.current
    assert "dispatch_control" not in vars(backend)


def test_probe_excludes_prediction_other_threads_and_late_callbacks(monkeypatch):
    timing, walk, _, _, state = _trial(monkeypatch)
    with probe.profile_solver(timing):
        with ThreadPoolExecutor(1) as pool:
            pool.submit(walk._step).result()
        receive, wait = walk._solver.prepare_prediction(state)
        assert wait.__name__ == "block_until_ready"
        receive()
        assert not timing.current
        deferred = walk._solver.dispatch_measured(state)
    timing.current = {}
    deferred()
    assert not timing.current


def test_rejects_unrelated_controller(monkeypatch):
    timing, walk, _, _, _ = _trial(monkeypatch)
    walk._solver.backend = "acados"
    with pytest.raises(ValueError, match="jax_mppi"), probe.profile_solver(timing):
        pytest.fail("should not enter")

def test_read_inside_sample_is_distinct_from_feedback_prefetch(monkeypatch):
    timing, walk, _, clock, _ = _trial(monkeypatch)
    reader = walk._state_reader
    original = reader.read
    walk._sample = lambda: reader.read()
    with probe.profile_solver(timing):
        reader.read()
        assert "walk_sample_read" not in timing.current
        walk._sample()
        assert clock.calls == ["read", "read"]
        assert timing.current == pytest.approx(dict(
            walk_state_read=1., walk_state_read_cpu=.5, walk_sample=.5,
            walk_sample_cpu=.25, walk_sample_read=.5, walk_sample_read_cpu=.25))
    assert reader.read is original

def test_replaced_gait_is_measured_only_inside_sample(monkeypatch):
    timing, walk, _, _, _ = _trial(monkeypatch)
    with probe.profile_solver(timing):
        walk._contact_gait = controller.ContactGatedGait()
        walk._contact_gait.update()
        assert not timing.current
        walk._sample()
        assert timing.current["walk_gait"] == pytest.approx(.4)
        assert timing.current["walk_gait_cpu"] == pytest.approx(.3)
