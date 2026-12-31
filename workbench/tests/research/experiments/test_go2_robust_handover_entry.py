"""Host parity with the production solver packet and Go2 liftoff gates."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2 import foot_workspace as ws
from elesim_sim.robot.go2 import pympc_controller as c
from elesim_sim.robot.go2.pympc_jax import JaxMppiSolver, _MppiInputLayout
from elesim_sim.robot.go2.pympc_solver import NoFiniteTrajectory, PyMpcForceSolver, PyMpcInput
from workbench.research.experiments.go2_compound_trial import Audit
from workbench.research.experiments.go2_repair_transfer_fast import bind
from workbench.research.experiments import go2_robust_handover_entry as entry
from workbench.research.experiments import go2_robust_handover_fused as fused
from workbench.research.experiments.go2_repair_transfer_packet import Motion


@pytest.fixture(scope='module')
def kernels():
    pytest.importorskip('numba')
    controller = SimpleNamespace(_config=SimpleNamespace(gait_hz=2.2, gait_duty=.6),
                                 _step_i=0, _entry_effort=np.zeros(12))
    return (entry.Landing(ws), entry.EntryPacket(_MppiInputLayout(12)),
            entry.EntrySupport(c, controller))


def synthetic(rng, ramp=False):
    def xyz():
        return rng.standard_normal(3)
    origin = 1.e5*xyz()
    scales = np.linspace(.35, 1., 12) if ramp else np.ones(12)
    b = c.support_actuator_constraints(
        rng.standard_normal((4, 3, 3)), rng.standard_normal(12), rng.standard_normal(12),
        rng.uniform(.1, 25., 12), scales, compact=True)
    inertia = rng.standard_normal((3, 3))
    return PyMpcInput(
        origin, xyz(), xyz(), xyz(), origin+rng.standard_normal((4, 3)),
        origin+xyz(), xyz(), xyz(), xyz(), origin+rng.standard_normal((4, 3)),
        rng.integers(0, 2, (12, 4)).astype(float).T, 17.3, inertia.T @ inertia + np.eye(3),
        simulation_time_s=.123, preview_footholds_world=origin+rng.standard_normal((4, 3)),
        support_loads=rng.random(4), hip_offsets_com_body=rng.standard_normal((4, 3)),
        support_force_floor_n=10., landing_search=rng.random(4)>.5,
        actuation_scales=scales, motor_bounds=b)


class Capture(JaxMppiSolver):
    """Only replace device I/O, so the reference runs both real packers."""
    def __init__(self):
        self.horizon, self.dt = 12, .02
        self._input_layout = _MppiInputLayout(12)
        self._jax = SimpleNamespace(device_put=lambda x, _: x)
        self.device, self._mean, self._key, self._zero_mean = None, None, 73, 0.
        self.feedback = np.arange(13.)*11

    def _optimize(self, packet, mean, key):
        self.packet = packet
        return 'new', key+1, self.feedback.copy()


def solver():
    return PyMpcForceSolver(backend='jax_mppi', solver_factory=Capture)


def test_original_solver_packet_bytes(kernels):
    _, pack, _ = kernels
    trial = solver()
    rng = np.random.default_rng(44112)
    for n in range(100):
        s = synthetic(rng, ramp=n%2)
        trial.dispatch_measured(s)
        expected = trial._solver.packet
        request = pack.build(trial, s)
        assert request.packet.tobytes() == expected.tobytes()
        assert not np.shares_memory(request.targets, s.footholds_world)


def test_invalid_samples_or_nonfresh_use(kernels):
    _, pack, _ = kernels
    trial = solver()
    sample = synthetic(np.random.default_rng(31))
    for invalid in (
            dict(contacts=np.full((4, 12), .5)), dict(support_loads=np.full(4, -.1)),
            dict(actuation_scales=np.full(12, 2.)), dict(feet_world=np.full((4, 3), np.nan)),
            dict(mass_kg=-1.), dict(simulation_time_s=-.1), dict(support_force_floor_n=181.),
            dict(desired_rpy=np.full(3, np.inf)), dict(inertia_body=np.zeros((3, 3))),
            dict(inertia_body=np.eye(3)+np.tril(np.ones((3, 3)))),
            dict(motor_bounds=replace(sample.motor_bounds, limits=np.zeros((4, 3))))):
        with pytest.raises(ValueError):
            pack.build(trial, replace(sample, **invalid))
    assert pack.build(trial, replace(sample, landing_search=np.zeros(4))) is None
    assert pack.build(trial, replace(sample, motor_bounds=None)) is None
    trial._solver._mean = 0.
    assert pack.build(trial, sample) is None
    trial._solver._mean = None
    trial._last_simulation_time = 2.
    assert pack.build(trial, sample) is None


def test_real_audit_and_finite_receipt(kernels):
    _, pack, _ = kernels
    robot = SimpleNamespace(control_dofs_force=None, control_dofs_position=None)
    s = synthetic(np.random.default_rng(331))
    before = solver()
    expected = before.dispatch_measured(s)()
    with ExitStack() as stack:
        bind(stack, Capture, 'dispatch_control', entry.dispatch)
        for invalid in (True, False):
            t = solver()
            if invalid:
                t._solver.feedback[-1] = np.inf
            controller = SimpleNamespace(_solver=t, step=lambda: None)
            audit = Audit(robot, [], controller)
            bind(stack, t, '_prepare', pack.prepare(t, lambda: True))
            audit.begin(35)
            receive = t.dispatch_measured(s)
            assert audit.submitted == 35 and audit.accepted == -1
            assert t._solver._mean is None and t._solver._key == 73
            if invalid:
                with pytest.raises(NoFiniteTrajectory):
                    receive()
                assert audit.accepted == -1 and t._last_simulation_time is None
                assert t._solver._mean is None and t._solver._key == 73
            else:
                np.testing.assert_array_equal(receive(), expected)
                assert audit.source == 35 and audit.accepted == 1
                assert t._solver._mean == 'new' and t._solver._key == 74
                assert t._last_simulation_time == s.simulation_time_s


def landings(rng, count):
    low = np.array([-.95, -1.45, -2.68])
    high = np.array([.95, 2.57, -.87776])
    for n in range(count):
        leg = n%4
        pos = rng.uniform([-10., -10., .25], [10., 10., .37], (2, 3))
        pos[1, :2] = pos[0, :2] + rng.uniform(-.14, .14, 2)
        rot = Rotation.from_euler('xyz', rng.uniform(-.15, .15, (2, 3))).as_matrix()
        tgt = pos[0] + ws.foot_position_body(leg, rng.uniform(low, high))
        tgt[2] = .025
        yield ((leg, tgt, pos[0], rot[0], np.zeros(3), np.zeros(3), .18, .27, low, high),
               dict(predicted_base_positions=pos, predicted_base_rotations=rot))


def test_two_pose_projection_equivalence(kernels):
    search, _, _ = kernels
    project = search.wrap(c.stance_end_foothold, lambda: True)
    outcomes = set()
    for args, kw in landings(np.random.default_rng(131), 640):
        a, ok = project(*args, **kw)
        b, ref = c.stance_end_foothold(*args, **kw)
        np.testing.assert_array_equal(a, b)
        assert ok == ref
        outcomes.add((ok, np.array_equal(a, args[1])))
    assert outcomes == {(True, True), (True, False), (False, True)}
    n = search.fallbacks
    for eps in (0., 1.e-12, -1.e-12):
        args = list(args)
        args[1] = (kw['predicted_base_positions'][1] + kw['predicted_base_rotations'][1] @
                   ws.foot_position_body(args[0], [.1, .85, args[-1][-1]+eps]))
        a, ok = project(*args, **kw)
        b, ref = c.stance_end_foothold(*args, **kw)
        np.testing.assert_array_equal(a, b)
        assert ok == ref
    assert search.fallbacks == n+3


def compare_gait(a, b):
    assert vars(a).keys() == vars(b).keys()
    for name, value in vars(a).items():
        other = getattr(b, name)
        if name == '_transfer_window':
            assert len(value) == len(other)
            for (t, force), (t1, force1) in zip(value, other):
                assert t == t1
                np.testing.assert_array_equal(force, force1)
        else:
            np.testing.assert_array_equal(value, other, err_msg=name)


def test_gate_and_subsequent_history(kernels):
    _, _, gate = kernels
    check = gate.pair(lambda: True)(c.ContactGatedGait._pair_carrying)
    advance = gate.update(lambda: True)(c.ContactGatedGait.update)
    rng = np.random.default_rng(221)
    for n in range(128):
        a = c.ContactGatedGait()
        a.time = (.6-.5+(n%2)*.5)/2.2 - .5*.01
        history = rng.uniform(0. if n%3 == 0 else 16., 110., (4, 4))
        for f in history:
            a.prime(f, dt=.01)
        if n%5 == 0:
            history[-1, n%4] = 0.
        for p in (c._PHASE_OFFSETS == 0., c._PHASE_OFFSETS == .5):
            assert check(a, p) == a._pair_carrying(p)
        b = deepcopy(a)
        gate.c._contact_gait = b
        h = np.full(4, .025)
        if n%7 == 0:
            h[n%4] = .031
        kwargs = dict(dt=.01, gait_hz=2.2, duty=.6, horizon_dt=.02, horizon=12,
                      settling=n%23 == 0, foot_heights=h, support_handover=True,
                      liftoff_ready=n%13 != 0, need_horizon=lambda _: n%17 != 0)
        result = advance(b, history[-1], **kwargs)
        np.testing.assert_array_equal(result, a.update(history[-1], **kwargs))
        compare_gait(a, b)
        np.testing.assert_array_equal(a.update(history[-2], **kwargs), b.update(history[-2], **kwargs))
        compare_gait(a, b)
    assert gate.hits and gate.fallbacks


def test_warmup_upload_requires_matching_results():
    solver = Capture()
    solver._optimize = lambda packet, mean, key: (packet[:5], key, packet[-1:])
    pair = entry.Upload()
    pair.sample = np.arange(1743, dtype=np.float32)
    pair.check(solver)
    assert solver._mean is None and solver._key == 73
    pair.sample = None
    with pytest.raises(RuntimeError):
        pair.check(solver)
    pair.sample = np.arange(1743, dtype=np.float32)
    solver._jax.device_put = lambda packet, _: packet + 1.
    with pytest.raises(RuntimeError):
        pair.check(solver)


def motion_inputs(rng, vx, turn):
    from elesim_sim.robot.go2.mpc.config import Go2MpcConfig
    shaper = c.Go2CommandShaper(current=c.Go2Command(vx=vx), target=c.Go2Command(vx, 0., turn))
    shaper.update(.01)
    template = Motion(shaper, rng.standard_normal((4, 3)),
                      np.array([0., .4/2.2, .4/2.2, 0.]), .6/2.2, 1.35)
    ctl = SimpleNamespace(
        _command_shaper=shaper, _cmd=shaper.current, _solver=SimpleNamespace(backend='jax_mppi'),
        _config=Go2MpcConfig(), _step_i=0, _entry_effort=np.zeros(12), _trim_needs_step=False,
        _walking_recovery=False, _settling=False, _torque_scale=lambda: 1.,
        _bridge=SimpleNamespace(last_q=np.zeros(19)), _swing_velocity_limits=np.full(12, 30.),
        _contact_gait=SimpleNamespace(blocked=False, posture_hold=False))
    return template, ctl


def test_entry_motion_and_stance():
    pytest.importorskip('numba')
    rng = np.random.default_rng(781)
    motion = entry.EntryMotion(c)
    for vx, turn in ((.8, .8), (-.8, .8), (.8, -.8), (-.8, -.8)):
        template, ctl = motion_inputs(rng, vx, turn)
        forecast = motion.predict(template, lambda: True)(template.apply)
        baseline = c.PyMpcGenesisController._stance_damping_reference.__get__(ctl)
        stance = motion.stance(ctl, lambda: True)(baseline)
        for i in range(80):
            base = rng.standard_normal(3)
            rpy = rng.uniform([-.18, -.18, -3.14], [.18, .18, 3.14])
            yaw = Rotation.from_euler('z', rpy[2]).as_matrix()
            rot = Rotation.from_euler('xyz', rpy).as_matrix()
            vel = yaw @ np.array([vx, 0., 0.]) + rng.normal(0., .4, 3)
            args = base, yaw, vel, rot, .3
            expected = template.apply(*args)
            for result, ref in zip(forecast(*args), expected, strict=True):
                np.testing.assert_array_equal(result, ref)
            ctl._base_velocity_world = vel
            ctl._bridge.last_q[:3] = base
            support = (c._PHASE_OFFSETS == (i%2)*.5).astype(float)[:, None]
            sample = SimpleNamespace(desired_com_velocity=yaw @ np.array([vx, 0., 0.]),
                                     contacts=support, rpy=rpy, angular_velocity_body=rng.normal(size=3),
                                     footholds_world=expected[0])
            jacobians = rng.normal(size=(4, 3, 3))
            if i%7 == 0:
                jacobians[:] = np.diag([1., .1, 1.e-3])
            np.testing.assert_array_equal(stance(sample, jacobians), baseline(sample, jacobians))
    assert motion.hits == 320 and not motion.fallbacks


def test_trial_pairs_have_identical_command_parameters():
    plan = [dict(profile='four', edges=[210, 260, 310, 360], n=410, tail=220, key=k, seed=1214001,
                 name='study-'+k+'-'+p, path=p, go2_overlay='reader', mu=1.)
            for k, p in [('WQ', 'project'), ('WQ', 'fused'), ('SE', 'fused'), ('SE', 'project')]]
    assert fused.paired(plan)[0] == 'reader'
    expanded = [*plan[:2], dict(plan[1], path='static', name='study-WQ-static'),
                dict(plan[2], path='static', name='study-SE-static'), *plan[2:]]
    assert fused.paired(expanded)[0] == 'reader'
    for changed in (dict(mu=.94), dict(seed=2), dict(profile='two'), dict(path='project')):
        with pytest.raises(ValueError):
            fused.paired([plan[0], dict(plan[1], **changed), *plan[2:]])


def test_expanded_warmup_failure_is_a_distinct_rejection(monkeypatch):
    bench = object.__new__(fused.FusedBench)
    bench.impl = Capture()
    bench.impl._optimize = lambda x, mean, key: (x[:5], key, x[-1:])
    bench.c = SimpleNamespace(_solver=None)
    bench.upload = entry.Upload()
    bench.upload.sample = np.ones(1743, dtype=np.float32)
    bench.parity = {name: bench.upload.check(bench.impl, packet=packet)
                    for name, packet in bench.upload.probes(bench.impl)}
    assert len(bench.parity) == 3 and len(set(bench.parity.values())) == 3
    monkeypatch.setattr(entry.StaticRounds, 'build', lambda _: bench.impl._optimize)
    assert bench.check_static()['result'] == 'PASS' and bench.expanded is not None
    monkeypatch.setattr(entry.StaticRounds, 'build',
                        lambda _: lambda x, mean, key: (x[:5], key+1, x[-1:]))
    status = bench.check_static()
    assert status['result'] == 'FAIL' and 'key' in status['reason']
    assert bench.expanded is None


def test_expand_real_jax_optimizer_shapes_without_device_execution():
    jax = pytest.importorskip('jax')
    jp = pytest.importorskip('jax.numpy')
    impl = Capture()
    impl._jax, impl._jnp = jax, jp
    impl.samples, impl.iterations = 4096, 4
    batches = []

    def check_width(*inputs):
        batches.append(inputs[-1].shape)
        return jp.zeros((inputs[-1].shape[0],), dtype=jp.float32)

    impl._batch_score = check_width
    specs = (jax.ShapeDtypeStruct((1743,), jp.float32),
             jax.ShapeDtypeStruct((12, 4, 3), jp.float32),
             jax.ShapeDtypeStruct((2,), jp.uint32))
    baseline = jax.eval_shape(impl._make_packed_optimizer(.55, 180.), *specs)
    assert batches == [(4096, 12, 4, 3), (4095, 12, 4, 3)]
    batches.clear()
    fn = entry.StaticRounds.trace(impl, .55, 180.)
    assert jax.eval_shape(fn, *specs) == baseline
    assert batches == [(4096, 12, 4, 3), (4095, 12, 4, 3)]
    assert impl._jax is jax
    loops = entry.StaticRounds(jax.lax)
    with pytest.raises(ValueError):
        loops.fori_loop(1, 3, None, None)
