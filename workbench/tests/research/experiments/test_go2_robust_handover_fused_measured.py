"""Compare every packed scalar and recurrent commit with native JAX host preparation."""
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.tests.research.experiments.test_go2_robust_handover_entry import Capture, solver, synthetic
from workbench.research.experiments.go2_compound_trial import Audit
from workbench.research.experiments.go2_robust_handover_fused_measured import MeasuredHost, bind, dispatch
from elesim_sim.robot.go2.pympc_solver import NoFiniteTrajectory


def capture(trial):
    native = trial._solver._optimize
    def step(packet, mean, key):
        trial.input_mean, trial.input_key = mean, key
        return native(packet, mean, key)
    trial._solver._optimize = step


@pytest.mark.parametrize('compiled', [False, True])
def test_native_packet_sequence(compiled):
    if compiled:
        pytest.importorskip('numba')
    baseline, candidate = solver(), solver()
    capture(baseline)
    capture(candidate)
    host = MeasuredHost(candidate._solver._input_layout, cpu_reference=not compiled)
    rng = np.random.default_rng(4453)
    with ExitStack() as stack:
        # Only install on candidate, leaving the actual native path intact.
        bind(stack, candidate._solver, 'dispatch_control',
             lambda original: lambda *a, **kw: dispatch(lambda _, *args, **kwargs: original(*args, **kwargs))(
                 candidate._solver, *a, **kw))
        host.attach(stack, candidate, lambda: i)
        now = 0.
        for i in range(128):
            step = [0., .01, .02, .24, .25, .04, .06, .13][i%8]
            now += step
            sample = replace(synthetic(rng, ramp=i%2), simulation_time_s=now)
            if i == 65:
                for t in (baseline, candidate):
                    t._solver._mean = None
                    t._last_simulation_time = None
            key, last = candidate._solver._key, candidate._last_simulation_time
            a, b = baseline.dispatch_measured(sample), candidate.dispatch_measured(sample)
            assert candidate._solver._key == key and candidate._last_simulation_time == last
            assert (baseline.input_key, baseline.input_mean) == (candidate.input_key, candidate.input_mean)
            lp, rp = baseline._solver.packet, candidate._solver.packet
            assert rp.shape == lp.shape == (1743,) and rp.dtype == lp.dtype == np.float32
            assert lp.tobytes() == rp.tobytes()
            assert a().tobytes() == b().tobytes()
            assert candidate._last_simulation_time == baseline._last_simulation_time == now
            assert candidate._solver._key == baseline._solver._key == key+1
            assert candidate._solver.last_cost == baseline._solver.last_cost
        assert len(host.records) == 128 and {t[1] for t in host.records} == {0,1}


def test_timings_and_prediction_bypass():
    t = solver()
    host = MeasuredHost(t._solver._input_layout, cpu_reference=True)
    sample = synthetic(np.random.default_rng(1))
    with ExitStack() as scope:
        bind(scope, Capture, 'dispatch_control', dispatch)
        robot = SimpleNamespace(control_dofs_force=None, control_dofs_position=None)
        audit = Audit(robot, [], SimpleNamespace(_solver=t, step=lambda: None))
        host.attach(scope, t, lambda: audit.tick)
        audit.begin(0)
        t.prepare_prediction(sample)
        assert not host.records
        for tick in (1, 2):
            audit.begin(tick)
            finish = t.dispatch_measured(replace(sample, simulation_time_s=tick*.01))
            assert audit.submitted == tick and audit.source != tick
            finish()
            assert audit.source == tick
        with pytest.raises(ValueError):
            t.dispatch_measured(replace(sample, simulation_time_s=.01))
        assert not host.active
        key = t._solver._key
        t._solver.feedback[-1] = np.inf
        with pytest.raises(NoFiniteTrajectory):
            t.dispatch_measured(sample)()
        assert t._last_simulation_time == .02 and t._solver._key == key
        assert [row[0] for row in host.records] == [1, 2, 2]


def test_invalid_and_unknown_shapes():
    t = solver()
    host = MeasuredHost(t._solver._input_layout, cpu_reference=True)
    sample = synthetic(np.random.default_rng(61))
    for bad in (dict(support_loads=np.full(4, 1.2)), dict(contacts=np.full((4,12), .1)),
                dict(mass_kg=-1.), dict(inertia_body=np.zeros((3,3))),
                dict(footholds_world=np.full((4,3), np.nan)),
                dict(actuation_scales=np.full(12, 1.1))):
        with pytest.raises(ValueError):
            host.build(t, replace(sample, **bad))
    assert host.build(t, replace(sample, landing_search=None)) is None
    assert host.build(t, replace(sample, motor_bounds=None)) is None


def test_preflight_and_coverage():
    from workbench.research.experiments.go2_robust_handover_fused_measured import prove_packets
    from workbench.research.analysis.go2_robust_handover_fused_measured import coverage

    assert len(prove_packets(MeasuredHost(None, cpu_reference=True))) == 64
    write = np.zeros((7, 6))
    write[:, 5] = [0, 1, 1, 2, 2, 3, 4]
    source = np.zeros((7, 7))
    source[:, 4] = np.arange(7)
    record = np.array([[1,0,0], [3,1,.02], [5,0,0], [6,1,.01]])
    trial = dict(write=write, source=source, measured_packet=record, handover_received=[5])
    assert coverage(trial) == dict(solves=4, warm=2, returns=1)
    for field, value in ((0,4), (1,-1), (2,.01)):
        invalid = record.copy()
        invalid[1,field] = value
        with pytest.raises(AssertionError):
            coverage(dict(trial, measured_packet=invalid))
