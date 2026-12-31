"""One host packet for fresh and warm measured MPPI steps on the GH19 schedule.

The fixed-shape loop is shared with GH16. Unlike its reset-only upload, this
path supplies the native device, elapsed time, distribution and key on every
measured solve. Neither predictions nor synchronous solves use the shortcut.
"""
from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

if __package__:
    from . import go2_robust_handover_entry as entry
    from .go2_robust_handover_submit import SubmitBench, activate, bind, jobs
else:
    import go2_robust_handover_entry as entry
    from go2_robust_handover_submit import SubmitBench, activate, bind, jobs


@dataclass(frozen=True)
class Packet:
    host: np.ndarray
    targets: np.ndarray


def dispatch(native):
    """Bind before constructing the audit so the original ticket lifecycle remains intact."""
    def submit(impl, state, *args, **kwargs):
        if not isinstance(state, Packet):
            return native(impl, state, *args, **kwargs)
        if args or kwargs:
            raise ValueError('unexpected compact submission arguments')
        from elesim_sim.robot.go2.pympc_solver import NoFiniteTrajectory

        packet = impl._jax.device_put(state.host, impl.device)
        mean = impl._zero_mean if impl._mean is None else impl._mean
        solution, key, feedback = impl._optimize(packet, mean, impl._key)
        if hasattr(feedback, 'copy_to_host_async'):
            feedback.copy_to_host_async()

        def finish():
            result = np.asarray(feedback)
            cost = float(result[12])
            if not np.isfinite(cost):
                raise NoFiniteTrajectory('GPU MPC produced no finite force trajectory')
            impl._mean, impl._key, impl.last_cost = solution, key, cost
            return result[:12], state.targets, np.zeros(24), 0
        return finish, getattr(feedback, 'block_until_ready', None)
    return submit


class MeasuredHost:
    def __init__(self, layout, *, cpu_reference=False):
        # The study worker always instantiates the precompiled kernel before reset.
        self.fill = entry._fill if cpu_reference else entry.EntryPacket(layout).fill
        self.active = False
        self.records = []

    def build(self, solver, s):
        if (solver.backend != 'jax_mppi' or solver.horizon != 12 or solver.dt != .02
                or solver._solver.horizon != 12 or solver._solver.dt != .02
                or s.motor_bounds is None or s.support_torque_maps is not None
                or s.support_torque_offsets is not None or s.support_torque_limits is not None
                or s.simulation_time_s is None or s.landing_search is None
                or s.landing_search.dtype != np.bool_ or s.landing_search.shape != (4,)):
            return None
        values = (s.com_position, s.com_velocity, s.rpy, s.angular_velocity_body,
                  s.desired_com_position, s.desired_com_velocity, s.desired_rpy,
                  s.desired_angular_velocity_body, s.feet_world, s.footholds_world,
                  s.preview_footholds_world, s.contacts, s.support_loads,
                  s.actuation_scales, s.hip_offsets_com_body)
        fields = s.motor_bounds.fields()
        stages = len(fields[0])
        shapes = ((3,),)*8 + ((4,3),)*3 + ((4,12), (4,), (12,), (4,3), (3,3),
                 (stages,4,3,3), (4,3,3), (4,3), (stages,4,3), (4,3))
        if stages not in (1, 12) or any(
                not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != np.float64
                for a, shape in zip((*values, s.inertia_body, *fields), shapes, strict=True)):
            return None

        mass, floor = float(s.mass_kg), float(s.support_force_floor_n)
        now, last = float(s.simulation_time_s), solver._last_simulation_time
        if not np.isfinite(now) or now < 0 or (last is not None and now < last):
            raise ValueError('invalid measured simulation time')
        if not np.isfinite(mass) or mass <= 0 or not 0 <= floor <= solver.max_normal_force_n:
            raise ValueError('invalid payload or force floor')
        inertia = s.inertia_body
        if (not np.isfinite(inertia).all() or not np.allclose(inertia, inertia.T, rtol=1e-6, atol=1e-9)
                or np.linalg.eigvalsh(inertia).min() <= 0.):
            raise ValueError('invalid body inertia')
        matrix = inertia.astype(np.float32)
        host = self.fill(*values, s.landing_search, mass, floor, solver.dt,
                         matrix, np.linalg.inv(matrix), *fields)
        # Native freshness uses the unrounded time. A stale mean still goes
        # to the solver but use_mean masks it, exactly as in dispatch_control.
        elapsed = now-last if last is not None else 0.
        host[283] = solver._solver._mean is not None and elapsed < solver.horizon*solver.dt
        host[284] = elapsed
        return Packet(host, s.footholds_world.copy())

    def measured(self, original):
        def request(sample):
            if self.active:
                raise RuntimeError('nested measured request')
            self.active = True
            try:
                return original(sample)
            finally:
                self.active = False
        return request

    def attach(self, scope, solver, tick):
        def wrap(native):
            def prepare(sample, *, dispatch):
                if not dispatch or not self.active:
                    return native(sample, dispatch=dispatch)
                packet = self.build(solver, sample)
                if packet is None:
                    self.records.append((tick(), -1, -1.))
                    return native(sample, dispatch=dispatch)
                contacts = sample.contacts.copy()
                self.records.append((tick(), int(packet.host[283]), float(packet.host[284])))
                receive, wait = solver._solver.dispatch_control(packet)

                def finish():
                    force, _, _, status = receive()
                    grf = solver._validate_force(force, status, contacts)
                    solver._last_simulation_time = sample.simulation_time_s
                    return grf
                return finish, wait
            return prepare
        self.records.clear()
        bind(scope, solver, 'dispatch_measured', self.measured)
        bind(scope, solver, '_prepare', wrap)



def prove_packets(host):
    """Run both native packers, intercept only device I/O in a private CPU probe."""
    from elesim_sim.robot.go2.pympc_controller import support_actuator_constraints
    from elesim_sim.robot.go2.pympc_jax import JaxMppiSolver, _MppiInputLayout
    from elesim_sim.robot.go2.pympc_solver import PyMpcForceSolver, PyMpcInput

    class Capture(JaxMppiSolver):
        def __init__(self):
            self.horizon, self.dt = 12, .02
            self._input_layout = _MppiInputLayout(12)
            self._jax = SimpleNamespace(device_put=lambda x, _: x)
            self.device, self._mean, self._key, self._zero_mean = None, None, 73, 0.

        def _optimize(self, packet, mean, key):
            self.packet = packet
            return mean, key+1, np.zeros(13)

    probe = PyMpcForceSolver(backend='jax_mppi', solver_factory=Capture)
    rng = np.random.default_rng(54865)
    digest = sha256()
    for i, dt in enumerate((0., .01, .02, .04, .2399999, .24, .240001, .41)):
        probe._last_simulation_time = 0. if i else None
        probe._solver._mean = 1. if i else None
        scale = np.linspace(.35, 1., 12) if i%2 else np.ones(12)
        bounds = support_actuator_constraints(rng.normal(size=(4,3,3)), rng.normal(size=12),
                rng.normal(size=12), rng.uniform(.1,25.,12), scale, compact=True)
        origin = rng.normal(size=3)*1.e5
        inertia = rng.normal(size=(3,3))
        sample = PyMpcInput(origin, *rng.normal(size=(3,3)), origin+rng.normal(size=(4,3)),
                origin+rng.normal(size=3), *rng.normal(size=(3,3)), origin+rng.normal(size=(4,3)),
                rng.integers(0,2,size=(12,4)).astype(float).T, 19.8, inertia.T@inertia+np.eye(3),
                simulation_time_s=dt, preview_footholds_world=origin+rng.normal(size=(4,3)),
                support_loads=rng.random(4), hip_offsets_com_body=rng.normal(size=(4,3)),
                support_force_floor_n=10., landing_search=rng.random(4)>.5,
                actuation_scales=scale, motor_bounds=bounds)
        probe.dispatch_measured(sample)
        candidate = host.build(probe, sample)
        if candidate is None or candidate.host.tobytes() != probe._solver.packet.tobytes():
            raise ValueError('compiled input differs from native packet')
        digest.update(candidate.host.tobytes())
    return digest.hexdigest()


class MeasuredBench(SubmitBench):
    def __init__(self, readers):
        super().__init__(readers)
        t = perf_counter()
        self.host = MeasuredHost(self.impl._input_layout)
        self.parity = prove_packets(self.host)
        self.compile_ms = 1000.*(perf_counter()-t)
        path = Path(__file__).resolve()
        self.pins[str(path)] = sha256(path.read_bytes()).hexdigest()

    def reset(self, case):
        super().reset(case)
        t = perf_counter()
        self.host.attach(self.scope, self.c._solver, lambda: self.audit.tick)
        self.precompute_ms += 1000.*(perf_counter()-t)

    def extra(self, case, source):
        result = super().extra(case, source)
        result.update(measured_parity=self.parity, measured_compile_ms=self.compile_ms,
                      measured_packet=np.array(self.host.records, dtype=float).reshape(-1, 3))
        return result


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--plan', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    raw = args.plan.read_bytes()
    profile, cases = jobs(json.loads(raw))
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        readers = activate(scope, profile)
        from elesim_sim.robot.go2.pympc_jax import JaxMppiSolver
        bind(scope, JaxMppiSolver, 'dispatch_control', dispatch)
        bench = MeasuredBench(readers)
        for case, tags in cases:
            bench.run(case, args.out/(case['name']+'.npz'), tags, sha256(raw).hexdigest())
