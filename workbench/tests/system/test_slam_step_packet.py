"""Real PyMPC packet packing and commit logic, with host stand-ins for JAX."""
from concurrent.futures import ThreadPoolExecutor
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

from elesim_sim.robot.go2.pympc_jax import JaxMppiSolver, _MppiInputLayout
from elesim_sim.robot.go2.pympc_solver import LEGS, MotorBounds, NoFiniteTrajectory
from workbench.tests.system.slam_step_packet import direct_packet
from workbench.tests.system.slam_step_readback import readback_trial


class _Uploaded(np.ndarray):
    """Distinguish explicit device_put from a direct ndarray argument."""


class _Feedback:
    def __init__(self, values, events):
        self.values, self.events = values, events

    def __array__(self, dtype=None, copy=None):
        self.events.append("read")
        return np.asarray(self.values, dtype=dtype)

    def copy_to_host_async(self):
        self.events.append("async")

    def block_until_ready(self):
        self.events.append("wait")


def _fixture():
    backend = JaxMppiSolver.__new__(JaxMppiSolver)
    backend.horizon, backend.dt, backend.seed = 12, .02, 42
    backend._input_layout = _MppiInputLayout(backend.horizon)
    backend.device = object()
    log = NS(calls=[], events=[], corrupt=None, cost=1.)

    def upload(packet, device):
        assert device is backend.device
        log.events.append("put")
        return packet.copy().view(_Uploaded)

    def optimize(packet, mean, key):
        explicit = isinstance(packet, _Uploaded)
        log.calls.append((packet, mean, key))
        log.events.append("original" if explicit else "direct")
        assert packet.dtype == np.float32 and packet.flags.c_contiguous
        solution = np.array(mean) + np.float32(1.)
        solution[0, 0, 0] = 0.
        next_key = np.asarray(key) + np.array([1, 2], np.uint32)
        feedback = np.array([1., 2., 20.]*4 + [log.cost], np.float32)
        if not explicit:
            if log.corrupt == "solution":
                solution[0, 0, 0] = -0.  # Numeric equality alone would miss this.
            if log.corrupt == "key":
                next_key[1] += 1
            if log.corrupt == "feedback":
                feedback[0] += 1.
            if log.corrupt == "dtype":
                next_key = next_key.astype(np.int32)
            if log.corrupt == "shape":
                solution = solution.reshape(-1)
        return solution, next_key, _Feedback(feedback, log.events)

    backend._jax, backend._optimize = NS(device_put=upload, marker=object()), optimize
    backend.reset()
    backend.last_cost = 3.
    log.events.clear()
    wrapper = NS(backend="jax_mppi", _solver=backend)
    return NS(scene=NS(go2=NS(_controller=NS(_solver=wrapper)))), backend, log


def _dispatch(backend, rows=0):
    state = dict(position=np.array([.8, -.35, .31]), linear_velocity=np.zeros(3),
                 orientation=np.zeros(3), angular_velocity=np.zeros(3))
    reference = {"ref_"+name: value for name, value in state.items()}
    for leg in LEGS:
        state["foot_"+leg] = np.array([.7, -.26, 0.])
        reference["ref_foot_"+leg] = state["foot_"+leg][None]
    if rows:
        reference["motor_bounds"] = MotorBounds(
            np.zeros((rows, 4, 3, 3)), np.zeros((4, 3, 3)), np.zeros((4, 3)),
            np.zeros((rows, 4, 3)), np.full((4, 3), 1.5))
    return backend.dispatch_control(state, reference, np.ones((4, backend.horizon)),
                                    mass=18., inertia=np.diag([.2, .5, .5]), elapsed_s=.02)


@pytest.mark.parametrize("verify", [True, False])
def test_direct_and_original_use_identical_inputs_and_defer_commit(verify):
    timing, backend, log = _fixture()
    original = backend._jax, backend._optimize
    key, zero = backend._key, backend._zero_mean
    with direct_packet(timing, verify) as trial:
        assert backend._jax.marker is original[0].marker
        assert log.events == ["direct", "put", "original", "read", "read"]
        assert backend._key is key and backend._mean is None and backend.last_cost == 3.
        assert backend._zero_mean is zero and not np.any(zero)
        np.testing.assert_array_equal(key, [0, 42])
        # An outer timing wrapper must still see one submit per dispatch.
        with patch.object(backend, "_optimize", wraps=backend._optimize) as outer:
            for rows in (0, 1, 12):
                log.events.clear()
                prior_key, prior_mean = backend._key, backend._mean
                finish, wait = _dispatch(backend, rows)
                assert backend._key is prior_key and backend._mean is prior_mean
                expected = ["direct", "put", "original", "read", "read"] if verify else ["direct"]
                assert log.events == expected + ["async"]
                assert callable(wait)
                finish()
                assert log.events[-1] == "read" and "wait" not in log.events
                assert backend._key is not prior_key and backend._mean is not prior_mean
            assert outer.call_count == 3
        assert len(log.calls) == (8 if verify else 5)
        for i in range(0, 8 if verify else 2, 2):
            direct, reference = log.calls[i:i+2]
            assert direct[1] is reference[1] and direct[2] is reference[2]
            assert direct[0].tobytes() == reference[0].tobytes()
        assert len({id(p) for p, _, _ in log.calls if type(p) is np.ndarray}) == 4
    assert (backend._jax, backend._optimize) == original
    report = trial.report()
    assert report["calls"] == 3 and report["verified"] == (3 if verify else 0)
    assert report["preflight_verified"] == 1 and report["packet_bytes"] == log.calls[0][0].nbytes
    np.testing.assert_array_equal(backend._key, [3, 48])


@pytest.mark.parametrize("fault", ["solution", "key", "feedback", "dtype", "shape"])
def test_byte_and_layout_drift_stop_before_commit(fault):
    timing, backend, log = _fixture()
    jax, optimize, key = backend._jax, backend._optimize, backend._key
    with pytest.raises(AssertionError, match="bytes differ|layout"):
        with direct_packet(timing, True) as trial:
            log.corrupt = fault
            _dispatch(backend)
    assert backend._jax is jax and backend._optimize is optimize
    assert backend._mean is None and backend._key is key and backend.last_cost == 3.
    with pytest.raises(AssertionError, match="incomplete"):
        trial.report()


def test_failed_preflight_never_patches_and_nonfinite_result_still_fails():
    timing, backend, log = _fixture()
    jax, key, optimize = backend._jax, backend._key, backend._optimize
    log.corrupt = "key"
    with pytest.raises(AssertionError, match="key bytes"):
        with direct_packet(timing, False):
            pytest.fail("unexpected entry")
    assert backend._jax is jax and backend._optimize is optimize
    log.corrupt = None
    with direct_packet(timing, True):
        log.cost = np.inf
        finish, _ = _dispatch(backend)
        with pytest.raises(NoFiniteTrajectory):
            finish()
    assert backend._key is key and backend._mean is None and backend.last_cost == 3.


def test_reset_other_threads_and_shared_jax_are_unmodified():
    timing, backend, log = _fixture()
    shared = backend._jax
    with direct_packet(timing, False) as trial:
        log.events.clear()
        backend.reset()
        assert log.events == ["put", "put"]
        assert isinstance(backend._zero_mean, _Uploaded) and isinstance(backend._key, _Uploaded)
        packet = log.calls[0][0]
        assert isinstance(shared.device_put(packet, backend.device), _Uploaded)
        with ThreadPoolExecutor(max_workers=1) as other:
            other.submit(_dispatch, backend).result()
        assert log.events[-2:] == ["direct", "async"]
        assert backend._jax is shared
        assert trial.report()["calls"] == 0
        for bad in (packet.astype(float), packet[:]):
            with patch.object(type(trial.layout), "pack", return_value=bad):
                with pytest.raises(AssertionError, match="host packet"):
                    backend._input_layout.pack(())
        with pytest.raises(AssertionError, match="fresh"):
            backend._optimize(packet, backend._zero_mean, backend._key)


def _mock_bridge(monkeypatch, timing, log, *, corrupt=False):
    timing.args = NS(warmup=0, steps=2, quiet=False)
    timing.current = {}

    def transfer(source):
        def cpu():
            if isinstance(source, _Feedback):
                log.events.append("bridge_cpu")
                values = source.values.copy()
                if corrupt:
                    values[0] += 1
                return NS(numpy=lambda: values)
        log.events.append("import")
        return NS(cpu=cpu)

    monkeypatch.setitem(sys.modules, "torch", NS(utils=NS(dlpack=NS(from_dlpack=transfer))))


@pytest.mark.parametrize("mode", ["alternate", "dlpack"])
def test_readback_preserves_deferred_commit_and_verifies_after_steps(monkeypatch, mode):
    timing, backend, log = _fixture()
    _mock_bridge(monkeypatch, timing, log)
    original = backend._optimize
    with readback_trial(timing, mode) as report:
        for index in range(4):
            timing.current = {}
            log.events.clear()
            key = backend._key
            finish, wait = _dispatch(backend)
            selected = mode == "dlpack" or index in (1, 2)
            assert timing.current["readback_dlpack"] is selected
            assert log.events == ["direct", "import" if selected else "async"]
            wait()
            assert backend._key is key and log.events[-1] == "wait"
            finish()
            assert backend._key is not key
            assert log.events[-1] == ("bridge_cpu" if selected else "read")
    assert backend._optimize is original
    assert len(log.calls) == 4
    assert report() == dict(mode=mode, solves=4, verified=4 if mode == "dlpack" else 2)


def test_readback_rejects_changed_values_and_duplicate_submission(monkeypatch):
    timing, backend, log = _fixture()
    _mock_bridge(monkeypatch, timing, log, corrupt=True)
    with readback_trial(timing, "dlpack") as report:
        _dispatch(backend)[0]()
        with pytest.raises(AssertionError, match="one MPPI solve"):
            _dispatch(backend)
    with pytest.raises(AssertionError, match="bytes differ"):
        report()


def test_readback_does_not_mask_control_fault(monkeypatch):
    timing, backend, log = _fixture()
    _mock_bridge(monkeypatch, timing, log)
    original = backend._optimize
    log.cost = np.inf
    key = backend._key
    with pytest.raises(NoFiniteTrajectory):
        with readback_trial(timing, "dlpack"):
            _dispatch(backend)[0]()
    assert backend._optimize is original and backend._key is key
