"""Fixed-shape host kernels for the first measured Go2 MPPI solution.

No imports of a staged Go2 package until the experiment selects its overlay.
All compilation is explicit before a trial, with strict floating point and
read-only inputs. Unknown layouts use the ordinary calculation.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from hashlib import sha256
import math
from types import SimpleNamespace

import numpy as np


def compile_kernel(fn, *dimensions):
    """Compile strided and contiguous array inputs with one signature."""
    import numba as nb
    kinds = {'b': nb.boolean, 'd': nb.float64, 'f': nb.float32}
    args = [nb.types.Array(kinds[d[0]], int(d[1]), 'A', readonly=True)
            if isinstance(d, str) else d for d in dimensions]
    kernel = nb.njit(fn, cache=False, fastmath=False, boundscheck=True)
    kernel.compile(tuple(args))
    kernel.disable_compile()
    return kernel


def _landing(target, positions, rotations, lower, upper, hip, neutral, grid, lateral, length_sq):
    """Search at stance end and check at touchdown. -1 delegates ambiguous decisions."""
    for t in range(2):
        for i in range(3):
            if not math.isfinite(positions[t, i]):
                return -1, 0.
            for j in range(3):
                if not math.isfinite(rotations[t, i, j]):
                    return -1, 0.
    for i in range(3):
        if not (math.isfinite(target[i]) and math.isfinite(lower[i]) and math.isfinite(upper[i])):
            return -1, 0.
    # Compute a fractional index only. Materialize the coordinates afterwards
    # with the original NumPy expressions, including its exact world anchor.
    step = np.zeros(3)
    for i in range(2):
        step[i] = positions[1, i] + (rotations[1, i, 0]*neutral[0] +
                    rotations[1, i, 1]*neutral[1] + rotations[1, i, 2]*neutral[2]) - target[i]
    delta = np.empty(3)
    high = 0.
    for t in (1, 0):
        fraction = 0. if t == 1 else high
        low, high = 0., fraction
        scanning = True
        iterations = 0
        while True:
            for i in range(3):
                delta[i] = target[i] + fraction*step[i] - positions[t, i]
            x = (rotations[t, 0, 0]*delta[0] + rotations[t, 1, 0]*delta[1] +
                 rotations[t, 2, 0]*delta[2]) - hip[0]
            y = (rotations[t, 0, 1]*delta[0] + rotations[t, 1, 1]*delta[1] +
                 rotations[t, 2, 1]*delta[2]) - hip[1]
            z = (rotations[t, 0, 2]*delta[0] + rotations[t, 1, 2]*delta[1] +
                 rotations[t, 2, 2]*delta[2]) - hip[2]
            radial = y*y + z*z - lateral*lateral
            if abs(radial) < 1.e-10:
                return -1, 0.
            ok = False
            if radial > 0.:
                down = -math.sqrt(radial)
                cosine = (x*x + down*down - length_sq) / length_sq
                if abs(abs(cosine)-1.) < 1.e-8:
                    return -1, 0.
                if abs(cosine) < 1.:
                    calf = -math.acos(cosine)
                    abduction = ((math.atan2(z, y) - math.atan2(down, lateral) + math.pi)
                                 % (2.*math.pi)) - math.pi
                    thigh = math.atan2(-x, -down) - math.atan2(math.sin(calf), 1.+math.cos(calf))
                    ok = True
                    for j, angle in enumerate((abduction, thigh, calf)):
                        if min(abs(angle-lower[j]), abs(angle-upper[j])) < 1.e-9:
                            return -1, 0.
                        ok = ok and lower[j] <= angle <= upper[j]
            if t == 0:
                return int(ok), fraction
            if scanning:
                if not ok:
                    if iterations == len(grid):
                        return 0, 0.
                    low = fraction
                    fraction = grid[iterations]
                    iterations += 1
                    continue
                high = fraction
                if high == 0.:
                    break
                scanning = False
                iterations = 0
            else:
                if ok:
                    high = fraction
                else:
                    low = fraction
                iterations += 1
                if iterations == 16:
                    break
            fraction = (low+high)/2.
    return -1, 0.


class Landing:
    def __init__(self, workspace):
        import numba as nb
        self.grid = np.linspace(1/24, 1., 24)
        self.hip = tuple(workspace.HIP_OFFSET_BODY[k] for k in workspace.ALL_LEGS)
        self.neutral = tuple(workspace.foot_position_body(i, [.1 if i%2 == 0 else -.1, .9, -1.8])
                             for i in range(4))
        self.lateral = workspace._LATERAL
        self.length_sq = 2*workspace._LENGTH**2
        self.search = compile_kernel(_landing, 'd1', 'd2', 'd3', 'd1', 'd1',
                                     'd1', 'd1', 'd1', nb.float64, nb.float64)
        self.hits = self.fallbacks = 0

    def wrap(self, native, active):
        def project(leg, target, *args, predicted_base_positions=None, predicted_base_rotations=None):
            pos, rot = predicted_base_positions, predicted_base_rotations
            if active() and pos is not None and rot is not None:
                lower, upper = args[-2:]
                if (0 <= leg < 4 and pos.shape == (2, 3) and rot.shape == (2, 3, 3)
                        and target.shape == lower.shape == upper.shape == (3,)
                        and all(v.dtype == np.float64 for v in (target, pos, rot, lower, upper))
                        and np.max(np.abs(pos)) < 1.e3 and np.max(np.abs(target)) < 1.e3):
                    neutral = self.neutral[leg]
                    code, fraction = self.search(
                        target, pos, rot, lower, upper, self.hip[leg], neutral, self.grid,
                        self.lateral if leg%2 == 0 else -self.lateral, self.length_sq)
                    if code >= 0:
                        self.hits += 1
                        if not code or fraction == 0.:
                            return target.copy(), bool(code)
                        anchor = pos[1] + rot[1] @ neutral
                        anchor[2] = target[2]
                        return target + fraction*(anchor-target), True
                self.fallbacks += 1
            return native(leg, target, *args, predicted_base_positions=pos, predicted_base_rotations=rot)
        return project


def _fill(com, vel, rpy, omega, goal, speed, orientation, angular, feet, latched,
          preview, contacts, loads, scales, hips, search, mass, floor, dt,
          inertia, inverse, raw, final, bias, adjusted, limits):
    # This is the 12-stage layout asserted by EntryPacket. The native device
    # function unpacks this single newly allocated array, unmodified.
    packet = np.empty(1743, dtype=np.float32)
    for i in range(3):
        packet[i] = com[i]-com[i]
        packet[3+i] = vel[i]
        packet[6+i] = rpy[i]
        packet[9+i] = omega[i]
        packet[12+i] = goal[i]-com[i]
        packet[15+i] = speed[i]
        packet[18+i] = orientation[i]
        packet[21+i] = angular[i]
        for j in range(3):
            packet[265+3*i+j] = inertia[i, j]
            packet[274+3*i+j] = inverse[i, j]
    packet[264] = mass
    packet[283], packet[284] = 0., 0.    # Fresh distribution, elapsed time zero.
    packet[297], packet[298] = 1., floor
    for leg in range(4):
        if not 0. <= loads[leg] <= 1.:
            raise ValueError('invalid measured support load')
        packet[299+leg] = search[leg]
        for axis in range(3):
            packet[285+3*leg+axis] = hips[leg, axis]
            if not (math.isfinite(feet[leg, axis]) and math.isfinite(latched[leg, axis])
                    and math.isfinite(preview[leg, axis])):
                raise ValueError('invalid measured or target foothold')
        swung = False
        load = loads[leg]
        for k in range(12):
            support = contacts[leg, k]
            if support != 0. and support != 1.:
                raise ValueError('invalid contact schedule')
            if not 0. <= scales[k] <= 1.:
                raise ValueError('invalid actuation scale')
            if support == 0.:
                swung = True
                load = 0.
            elif k:
                load = min(1., load + dt/.06)
            n = k*4 + leg
            packet[168+n], packet[216+n] = support, load*scales[k]
            for i in range(3):
                packet[24+n*3+i] = (preview[leg, i] if swung else feet[leg, i]) - com[i]
                # One identical raw-map row for a fully enabled entry, or
                # stage-specific affine boxes during a nonuniform ramp.
                row = 0 if len(raw) == 1 else k
                for j in range(3):
                    packet[303+18*n+3*i+j] = raw[row, leg, i, j]
                    packet[312+18*n+3*i+j] = final[leg, i, j]
                packet[1167+6*n+i] = bias[leg, i]
                packet[1170+6*n+i] = adjusted[row, leg, i]
                packet[1455+6*n+i] = limits[leg, i]
                packet[1458+6*n+i] = limits[leg, i]
                if packet[1455+6*n+i] <= 0.:
                    raise ValueError('invalid support motor limit')
    for v in packet:
        if not math.isfinite(v):
            raise ValueError('nonfinite MPPI packet')
    return packet


@dataclass(frozen=True)
class Measured:
    packet: np.ndarray
    targets: np.ndarray


class StaticRounds:
    """Trace the same first round followed by all three improvement rounds.

    Only the JAX loop lowering changes. The exact rollout scorer, stochastic
    keys, projection, incumbent, weighted and safety checks remain the ones
    closed over by JaxMppiSolver._make_optimizer.
    """
    def __init__(self, lax):
        self.lax = lax

    def fori_loop(self, start, stop, body, initial):
        if (start, stop) != (1, 4):
            raise ValueError('expected three improvement rounds after the first solve')
        return self.lax.fori_loop(start, stop, body, initial, unroll=3)

    def scan(self, step, initial, values, *, unroll):
        if unroll != 6 or any(x.shape[0] != 12 for x in values):
            raise ValueError('expected the original 12-stage weighted path')
        return self.lax.scan(step, initial, values, unroll=12)

    @classmethod
    def build(cls, solver):
        impl = solver._solver
        if ((impl.horizon, impl.dt, impl.samples, impl.iterations) != (12, .02, 4096, 4)
                or not impl._batch_score or impl.device.platform != 'gpu'):
            raise RuntimeError('missing CUDA 4096x4 MPPI optimizer')
        fn = cls.trace(impl, solver.friction, solver.max_normal_force_n)
        return impl._jax.jit(fn, device=impl.device)

    @classmethod
    def trace(cls, impl, friction, cap):
        # No modification of the JAX namespace or live solver. Only this
        # builder sees the static iteration hints during the tracing step.
        jax = impl._jax
        builder = copy(impl)
        builder._jax = SimpleNamespace(lax=cls(jax.lax), random=jax.random, vmap=jax.vmap)
        return builder._make_packed_optimizer(friction, cap)


class Upload:
    """Audit one synthetic layout from the solver's own startup before live calls."""
    def __init__(self):
        self.sample = None

    def observe(self, pack):
        def track(layout, common, bounds, horizon):
            packet = pack(layout, common, bounds, horizon)
            self.sample = packet.copy()
            return packet
        return track

    def check(self, impl, candidate=None, packet=None):
        if self.sample is None or impl._mean is not None:
            raise RuntimeError('missing independent warm-up packet')
        packet = self.sample if packet is None else packet
        # The unmodified optimizer is jitted with the selected GPU as its
        # explicit device. A NumPy argument can be uploaded directly by
        # that call. Check both routes without committing either result.
        baseline = impl._optimize(impl._jax.device_put(packet, impl.device),
                                  impl._zero_mean, impl._key)
        original = [np.asarray(x) for x in baseline]
        fn = impl._optimize if candidate is None else candidate
        direct = fn(packet.copy(), impl._zero_mean, impl._key)
        digest = sha256(packet.tobytes())
        for name, expected, value in zip(('trajectory', 'key', 'feedback'), original, direct, strict=True):
            result = np.asarray(value)
            if (result.shape != expected.shape or result.dtype != expected.dtype
                    or result.tobytes() != expected.tobytes() or not np.isfinite(result).all()):
                raise RuntimeError('different or nonfinite MPPI '+name+' at startup')
            digest.update(result.tobytes())
        return digest.hexdigest()

    def probes(self, impl):
        from elesim_sim.robot.go2.pympc_solver import support_load_horizon
        yield 'startup', self.sample
        for sign in (1., -1.):
            # Two synthetic partial-support packets, independent of any
            # result, seed history, physical sample or requested switch time.
            packet = self.sample.copy()
            x, ref, _, contact, loads, *_ = impl._input_layout.unpack(packet)
            x[3], ref[3], ref[11] = sign*.45, sign*.8, sign*.03
            contact[:9] = [1., 0., 0., 1.] if sign > 0 else [0., 1., 1., 0.]
            loads[:] = support_load_horizon(contact.T, contact[0], impl.dt)
            yield 'first_diagonal' if sign > 0 else 'second_diagonal', packet


def dispatch(native):
    """Install inside the original submit/receive audit, before creating the bench."""
    def issue(impl, state, *args, **kwargs):
        if not isinstance(state, Measured):
            return native(impl, state, *args, **kwargs)
        if args or kwargs or impl._mean is not None:
            raise ValueError('a packed entry requires a fresh measured solve')
        from elesim_sim.robot.go2.pympc_solver import NoFiniteTrajectory
        solution, key, feedback = impl._optimize(state.packet, impl._zero_mean, impl._key)
        if hasattr(feedback, 'copy_to_host_async'):
            feedback.copy_to_host_async()

        def finish():
            result = np.asarray(feedback)
            value = float(result[12])
            if not np.isfinite(value):
                raise NoFiniteTrajectory('GPU MPC produced no finite force trajectory')
            impl._mean, impl._key, impl.last_cost = solution, key, value
            return result[:12], state.targets, np.zeros(24), 0
        return finish, getattr(feedback, 'block_until_ready', None)
    return issue


class EntryPacket:
    def __init__(self, layout):
        import numba as nb
        expected = (0, 12, 24, 168, 216, 264, 265, 274, 283, 284, 285, 297, 298,
                    299, 303, 1167, 1455, 1743)
        if tuple(span.start for span, _ in layout.parts)+(layout.parts[-1][0].stop,) != expected:
            raise ValueError('unexpected MPPI input layout')
        self.fill = compile_kernel(_fill, *(['d1']*8), *(['d2']*4), 'd1', 'd1', 'd2', 'b1',
                                   nb.float64, nb.float64, nb.float64, 'f2', 'f2', 'd4', 'd3',
                                   'd2', 'd3', 'd2')
        self.hits = self.fallbacks = 0

    def build(self, solver, s):
        if (solver.backend != 'jax_mppi' or solver.horizon != 12 or solver.dt != .02 or
                solver._last_simulation_time is not None or solver._solver._mean is not None
                or s.motor_bounds is None or s.support_torque_maps is not None
                or s.support_torque_offsets is not None or s.support_torque_limits is not None):
            return None
        vectors = (s.com_position, s.com_velocity, s.rpy, s.angular_velocity_body,
                   s.desired_com_position, s.desired_com_velocity, s.desired_rpy,
                   s.desired_angular_velocity_body)
        feet = (s.feet_world, s.footholds_world, s.preview_footholds_world)
        args = (*vectors, *feet, s.contacts, s.support_loads, s.actuation_scales, s.hip_offsets_com_body)
        bounds = s.motor_bounds.fields()
        if (s.landing_search is None or s.landing_search.dtype != np.bool_
                or s.landing_search.shape != (4,) or s.simulation_time_s is None):
            return None
        rows = len(bounds[0])
        shapes = ([(3,)]*8 + [(4, 3)]*3 + [(4, 12), (4,), (12,), (4, 3), (3, 3),
                  (rows, 4, 3, 3), (4, 3, 3), (4, 3), (rows, 4, 3), (4, 3)])
        if rows not in (1, 12) or any(
                value is None or value.shape != shape or value.dtype != np.float64
                for value, shape in zip((*args, s.inertia_body, *bounds), shapes, strict=True)):
            return None
        mass, floor, now = float(s.mass_kg), float(s.support_force_floor_n), float(s.simulation_time_s)
        if (not math.isfinite(mass) or mass <= 0 or not math.isfinite(now) or now < 0.
                or not math.isfinite(floor) or not 0. <= floor <= solver.max_normal_force_n):
            raise ValueError('invalid measured mass, support force floor or time')
        inertia = s.inertia_body
        if (not np.isfinite(inertia).all()
                or not (abs(inertia-inertia.T) <= 1.e-9 + 1.e-6*abs(inertia.T)).all()
                or np.linalg.eigvalsh(inertia).min() <= 0.):
            raise ValueError('invalid measured body inertia')
        device_inertia = inertia.astype(np.float32)
        inverse = np.linalg.inv(device_inertia)
        packet = self.fill(*args, s.landing_search, mass, floor, solver.dt, device_inertia,
                           inverse, *bounds)
        return Measured(packet, s.footholds_world.copy())

    def prepare(self, solver, active):
        def wrap(native):
            def run(sample, *, dispatch):
                if not dispatch or not active():
                    return native(sample, dispatch=dispatch)
                request = self.build(solver, sample)
                if request is None:
                    self.fallbacks += 1
                    return native(sample, dispatch=dispatch)
                self.hits += 1
                contacts = sample.contacts.copy()
                receive, wait = solver._solver.dispatch_control(request)

                def finish():
                    force, _, _, status = receive()
                    grf = solver._validate_force(force, status, contacts)
                    solver._last_simulation_time = sample.simulation_time_s
                    return grf
                return finish, wait
            return run
        return wrap


def _bearing(mask, minimum, a, b, c, d):
    """The controller's exact trailing 40 ms impulse calculation at 100 Hz."""
    current = total = impulse = full = 0.
    for i in range(4):
        current += d[i] if mask[i] else 0.
        total += d[i]
        span = .04
        force = duration = 0.
        for sample in (d, c, b, a):
            dt = min(.01, span)
            force += dt*sample[i]
            duration += dt*(sample[i] > 5.)
            span -= dt
        full += force
        if mask[i]:
            if not (duration >= .02-1.e-9 and force >= .04*minimum):
                return False
            impulse += force
    return current >= total/3. and impulse >= .4*full


class EntrySupport:
    """Only specialize the first transition from four planned feet to two.

    A new gait's measured history is primed by take_running_gait. The ordinary
    update handles delayed, unloaded, missing and recovering support. No
    measured values from a prior episode are reused.
    """

    def __init__(self, module, controller):
        import numba as nb
        self.module = module
        self.c = controller
        self.carrying = compile_kernel(_bearing, 'b1', nb.float64, 'd1', 'd1', 'd1', 'd1')
        hz = controller._config.gait_hz
        duty = controller._config.gait_duty
        self.starts = {}
        for offset in (0., .5):
            start = (duty-.5+offset)/hz - .5*.01
            before = module._planned_support(start*hz, duty)
            pair = module._planned_support((start+.01)*hz, duty)
            if not before.all() or pair.sum() != 2:
                continue
            schedule = module.contact_schedule(start+.01, gait_hz=hz, duty=duty, dt=.02, horizon=12)
            self.starts[start, hz, duty] = (pair, ~pair, schedule, (~pair)*((1.-duty)/hz))
        self.hits = self.fallbacks = 0

    def pair(self, entering):
        def wrap(original):
            def check(gait, pair):
                if entering() and len(gait._transfer_window) == 4:
                    (ta, a), (tb, b), (tc, c), (td, d) = gait._transfer_window
                    if ta == tb == tc == td == .01:
                        return self.carrying(pair, self.module._MIN_SUPPORT_FORCE_N, a, b, c, d)
                return original(gait, pair)
            return check
        return wrap

    def update(self, active):
        def wrap(original):
            def first(gait, normal_forces, **kw):
                if active() and self.c._contact_gait is gait:
                    plan = self.starts.get((gait.time, kw['gait_hz'], kw['duty']))
                    if (plan is not None and kw['dt'] == .01 and kw['horizon_dt'] == .02
                            and kw['horizon'] == 12 and not kw['settling'] and kw['support_handover']
                            and kw['liftoff_ready'] and not gait._contact_window
                            and not gait.recovering_support and len(gait._transfer_window) == 4
                            and self.c._step_i == 0 and self.c._entry_effort is not None):
                        normal = np.asarray(normal_forces, dtype=float)
                        heights = np.asarray(kw['foot_heights'], dtype=float)
                        if (normal.shape == heights.shape == (4,) and np.isfinite(normal).all()
                                and np.isfinite(heights).all()):
                            result = self.advance(gait, plan, normal, heights, kw.get('need_horizon'))
                            if result is not None:
                                self.hits += 1
                                return result
                    self.fallbacks += 1
                return original(gait, normal_forces, **kw)
            return first
        return wrap

    def advance(self, g, plan, normal, heights, need_horizon):
        pair, swinging, horizon, remaining = plan
        airborne = heights > self.module._MAX_GROUND_FOOT_HEIGHT_M
        if not (g.confirmed & (g.load >= 1.-1.e-9) & ~airborne & (normal > 5.))[pair].all():
            return None
        _, (tb, b), (tc, c), (td, d) = g._transfer_window
        current = np.maximum(np.where(airborne, 0., normal), 0.)
        if not (tb == tc == td == .01 and self.carrying(
                pair, self.module._MIN_SUPPORT_FORCE_N, b, c, d, current)):
            return None
        # All rejection branches above leave even the evidence buffers intact.
        g._transfer_window.pop(0)
        g._transfer_window.append((.01, current))
        g.observed_normal, g.observed_heights = normal.copy(), heights.copy()
        g.time += .01
        g.phase_rate = 1.
        g.blocked = g.posture_hold = False
        g._previous_planned, g._swinging = pair.copy(), swinging.copy()
        g.swing_remaining = remaining.copy()
        g.confirmed = pair.copy()
        g.load = pair.astype(float)
        g.contact_age = .01*g.load
        g._contact_window.append(g.contact_age.copy())
        support = g.load.copy()
        if need_horizon is not None and not need_horizon(support):
            return support[:, None]
        return horizon.copy(order='K')


def _forecast(base, velocity, desired, rotation, forecast, times, end, placement,
              travel, finish, sine, cosine, height, ground):
    candidates = np.empty((4, 3))
    positions = np.empty((4, 2, 3))
    rotations = np.empty((4, 2, 3, 3))
    for leg in range(4):
        x = times[leg]*velocity[0] + travel[leg, 0]
        y = times[leg]*velocity[1] + travel[leg, 1]
        if not (math.isfinite(travel[leg, 0]) and math.isfinite(travel[leg, 1])
                and math.isfinite(times[leg]) and times[leg] >= 0.):
            raise ValueError('invalid touchdown correction')
        scale = min(1., .15/max(math.sqrt(x*x+y*y), 1.e-12))
        for i, displacement in enumerate((x, y)):
            diff = .1*(velocity[i]-desired[i])
            correction = min(.04, max(-.04, diff))
            candidates[leg, i] = base[i] + placement[leg, i] + displacement*scale + correction
            positions[leg, 0, i] = base[i] + times[leg]*forecast[i] + travel[leg, i]
            positions[leg, 1, i] = base[i] + end[leg]*forecast[i] + finish[leg, i]
        candidates[leg, 2] = ground
        for k in range(2):
            positions[leg, k, 2] = max(base[2], height)
            c, s = cosine[leg, k, 0], sine[leg, k, 0]
            for j in range(3):
                rotations[leg, k, 0, j] = c*rotation[0, j] - s*rotation[1, j]
                rotations[leg, k, 1, j] = s*rotation[0, j] + c*rotation[1, j]
                rotations[leg, k, 2, j] = rotation[2, j]
    return candidates, positions, rotations


class EntryMotion:
    """Use the already matched Preview command, with the measured live pose."""
    def __init__(self, module):
        import numba as nb
        self.module = module
        self.forecast = compile_kernel(_forecast, 'd1', 'd1', 'd1', 'd2', 'd1', 'd1', 'd1',
                                       'd2', 'd2', 'd2', 'd3', 'd3', nb.float64, nb.float64)
        self.hits = self.fallbacks = 0

    def predict(self, motion, active):
        def wrap(native):
            def apply(base, yaw, velocity, rotation, height):
                if not active():
                    return native(base, yaw, velocity, rotation, height)
                if not (np.isfinite(velocity).all() and np.isfinite(yaw).all()):
                    self.fallbacks += 1
                    return native(base, yaw, velocity, rotation, height)
                # Keep BLAS matrix products outside the kernel. The original
                # near-equality comparison selects the commanded component.
                measured = yaw.T @ velocity
                cmd = motion.command
                forecast = yaw @ np.where(np.abs(cmd) > np.abs(measured), cmd, measured)
                self.hits += 1
                return self.forecast(base, velocity, yaw @ cmd, rotation, forecast,
                                     motion.times, motion.end, motion.placements @ yaw.T,
                                     motion.travel @ yaw.T, motion.finish @ yaw.T,
                                     motion.s, motion.c, float(height), self.module._GROUND_FOOT_HEIGHT_M)
            return apply
        return wrap

    def stance(self, c, active):
        def wrap(native):
            def resolve(sample, jacobians, *, reference_solver=None):
                if not (active() and reference_solver is None and c._solver.backend == 'jax_mppi'
                        and not c._settling and not c._walking_recovery and not c._contact_gait.blocked
                        and not c._contact_gait.posture_hold and not c._trim_needs_step
                        and c._cmd.vx != 0. and c._cmd.vy == 0.):
                    return native(sample, jacobians, reference_solver=reference_solver)
                # A fresh, unblocked longitudinal sample already carries the
                # exact world velocity of this command. No second yaw transform.
                progress = self.module.commanded_progress_velocity(
                    c._base_velocity_world, sample.desired_com_velocity)
                out = np.zeros(12)
                if not progress.any():
                    return out
                coeff = (.5*c._torque_scale() + float(c._config.joint_damping)
                         + float(c._config.leg_kv_damping) + float(c._config.aux_kv))
                turn = 0.
                cmd = c._cmd
                if cmd.vx > 0. and abs(cmd.yaw_rate) > 1.e-9 and c._command_shaper.target.vx > 0.:
                    r, p, _ = sample.rpy
                    omega = sample.angular_velocity_body
                    rate = (np.sin(r)*omega[1] + np.cos(r)*omega[2])/np.cos(p)
                    sign = np.sign(cmd.yaw_rate)
                    attained = sign*np.clip(sign*rate, 0., abs(cmd.yaw_rate))
                    turn = min(1., cmd.vx/c._command_shaper.target.vx)*attained
                if not math.isfinite(coeff) or coeff < 0.:
                    raise ValueError('invalid stance damping')
                for i in range(4):
                    if sample.contacts[i, 0] != 1.:
                        continue
                    sl = slice(3*i, 3*i+3)
                    target = progress.copy()
                    if turn:
                        x, y, _ = sample.footholds_world[i]-c._bridge.last_q[:3]
                        target[0] -= turn*y
                        target[1] += turn*x
                    mat = np.asarray(jacobians[i], dtype=float)
                    cap = np.asarray(c._swing_velocity_limits[sl], dtype=float)
                    if (mat.shape != (3, 3) or cap.shape != (3,) or not np.isfinite(mat).all()
                            or not np.isfinite(cap).all() or not (cap > 0.).all()
                            or not np.isfinite(target).all()):
                        raise ValueError('invalid stance velocity or Jacobian')
                    # Keep NumPy's per-leg LAPACK and singular-value cutoff.
                    speed = np.linalg.lstsq(mat, -target, rcond=1.e-3)[0]
                    speed /= max(1., (abs(speed)/cap).max())
                    out[sl] = coeff*speed
                return out
            return resolve
        return wrap
