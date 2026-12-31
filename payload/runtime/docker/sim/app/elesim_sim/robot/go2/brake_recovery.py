"""Grounded wrench feasibility and single-foot recovery during Go2 braking."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import scipy
from scipy.linalg import block_diag
from scipy.optimize import OptimizeWarning, linprog
from scipy.spatial.transform import Rotation

from .foot_workspace import project_ground_target


@dataclass
class BrakeStep:
    leg: int
    start: np.ndarray
    target: np.ndarray
    started: float
    duration: float
    existing_fraction: float
    recovered_fraction: float


TILT_LIMIT = .25  # Existing liftoff attitude limit, radians.


def walking_recovery_required(tilt, rates, contact_limited, until_loaded):
    """Detect an outward tilt excursion before the next foot can bear load."""
    tilt, rates = np.asarray(tilt), np.asarray(rates)
    forecast = tilt + rates * until_loaded
    return bool(contact_limited and (np.max(np.abs(tilt)) > TILT_LIMIT
                or np.max(np.abs(forecast)) > TILT_LIMIT))


def force_system(arms, load, axes, motor_bounds, mu, fz_max):
    maps, offsets, limits = motor_bounds
    friction = np.array([[1,0,-mu], [-1,0,-mu], [0,1,-mu], [0,-1,-mu]])
    legs = np.flatnonzero(load > 0)
    count = len(legs)
    # Each foot owns three adjacent force columns. Keep the original
    # per-foot row order for the motor bounds and friction pyramid.
    active_maps = maps[legs]
    blocks = np.concatenate((active_maps, -active_maps,
                             np.broadcast_to(friction, (count, 4, 3))), axis=1)
    inequalities = np.zeros((count, blocks.shape[1], count, 3))
    indices = np.arange(count)
    inequalities[indices, :, indices, :] = blocks
    cap, bias = limits[legs], offsets[legs]
    bounds = np.concatenate((cap-bias, cap+bias, np.zeros((count, 4))), axis=1)
    moments = np.cross(axes[:, None, :], arms[legs])
    variables = []
    for i in legs:
        variables.extend([(None, None), (None, None), (0., load[i]*fz_max)])
    return (np.tile(np.eye(3), count), moments.reshape(len(axes), 3*count),
            inequalities.reshape(count*blocks.shape[1], 3*count), bounds.ravel(), variables)


# HiGHS shares its scheduler across solves in this process.
_use_existing_pool = False


_highs = None
if scipy.__version__ == "1.15.3":
    try:
        from scipy.optimize._highspy import _core as _highs
    except ImportError:
        pass


def _solve_recovery_lp(c, **kw):
    if not _use_existing_pool and _highs is not None and 'A_eq' in kw:
        try:
            result = _direct_highs(c, kw['A_ub'], kw['b_ub'], kw['A_eq'], kw['b_eq'], kw['bounds'])
        except (AttributeError, TypeError, ValueError, RuntimeError):
            # A vendor build may expose a different private binding.
            result = None
        if result is not None:
            return result
    return _public_solve(c, **kw)


def _direct_highs(c, inequalities, upper, equalities, targets, bounds):
    # Use the same solver and column order as linprog, without constructing
    # marginals, basis reports or other unused diagnostics on every trial.
    matrix = np.vstack((inequalities, equalities))
    rhs = np.concatenate((upper, targets))
    if (rhs.ndim != 1 or c.ndim != 1 or matrix.shape != (len(rhs), len(c)) or len(bounds) != len(c)
            or not np.isfinite(matrix).all() or not np.isfinite(rhs).all()
            or not np.isfinite(c).all()):
        return None
    lb = np.array([-np.inf if lo is None else lo for lo, _ in bounds])
    ub = np.array([np.inf if hi is None else hi for _, hi in bounds])
    if lb.shape != c.shape or ub.shape != c.shape or not (lb <= ub).all():
        return None
    lhs = rhs.copy()
    lhs[:len(upper)] = -np.inf
    # Dense to column-major sparse storage. nonzero on the transpose
    # visits each column in row order, including empty columns in starts.
    columns, indices = np.nonzero(matrix.T)
    starts = np.empty(len(c) + 1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(np.bincount(columns, minlength=len(c)), out=starts[1:])
    h = _highs
    lp = h.HighsLp()
    lp.num_row_, lp.num_col_ = matrix.shape
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = c, lb, ub
    lp.row_lower_, lp.row_upper_ = lhs, rhs
    sparse = lp.a_matrix_
    sparse.num_row_, sparse.num_col_ = matrix.shape
    sparse.format_ = h.MatrixFormat.kColwise
    sparse.start_, sparse.index_, sparse.value_ = starts, indices.astype(np.int32), matrix[indices, columns]
    solver = h._Highs()
    opts = h.HighsOptions()
    opts.output_flag = opts.log_to_console = False
    opts.threads = 1
    opts.presolve = 'on'
    if (solver.passOptions(opts) != h.HighsStatus.kOk
            or solver.passModel(lp) == h.HighsStatus.kError
            or solver.run() == h.HighsStatus.kError):
        return None
    status = solver.getModelStatus()
    if status == h.HighsModelStatus.kInfeasible:
        return SimpleNamespace(success=False)
    if status == h.HighsModelStatus.kOptimal:
        values = solver.getSolution().col_value
        if len(values) == len(c) and np.isfinite(values).all():
            return SimpleNamespace(success=True, x=values)
    return None


def _public_solve(*args, **kwargs):
    global _use_existing_pool
    if _use_existing_pool:
        return linprog(*args, **kwargs)
    # These small LPs run on the physics thread. The default HiGHS pool can
    # otherwise spawn dozens of workers on one pinned core at first contact loss.
    try:
        result = linprog(*args, **kwargs, options={"threads": 1})
    except OptimizeWarning:
        # SciPy reports forwarded HiGHS options even when supported. A caller
        # treating warnings as errors must still get the original solve.
        _use_existing_pool = True
        return linprog(*args, **kwargs)
    if result.status == 4:
        # An existing process-wide HiGHS scheduler may reject a different
        # thread count. Retry without overriding or resetting that scheduler.
        result = linprog(*args, **kwargs)
        if result.status != 4:
            _use_existing_pool = True
    return result


def wrench_fraction(arms, load, demand, axes, motor_bounds, mu, fz_max):
    if not np.any(load > 0):
        return 0.
    force, moment, inequalities, bounds, variables = force_system(
        arms, load, np.atleast_2d(axes), motor_bounds, mu, fz_max)
    lhs = np.vstack((force, moment))
    result = _solve_recovery_lp(np.r_[np.zeros(lhs.shape[1]), -1.],
                     A_ub=np.pad(inequalities, ((0,0),(0,1))), b_ub=bounds,
                     A_eq=np.column_stack((lhs, -np.asarray(demand))), b_eq=np.zeros(len(demand)),
                     bounds=variables + [(0., 1.)], method="highs")
    return float(result.x[-1]) if result.success else 0.


def survives_transfer(sample, feet, load, leg, target, duration, gain, force,
                      rotation, motor_bounds, config):
    """Frozen-geometry centroidal preview until the new foot has full load."""
    if not np.any(load > 0):
        return False
    roll, pitch = sample.rpy[:2]
    sr, cr = np.sin(roll), np.cos(roll)
    euler = np.array([[1., sr*np.tan(pitch), cr*np.tan(pitch)], [0., cr, -sr]])
    omega = sample.angular_velocity_body
    rate = euler @ omega
    tilt = sample.rpy[:2]
    angular_map = euler @ np.linalg.solve(sample.inertia_body, rotation.T)
    gyro = -euler @ np.linalg.solve(sample.inertia_body, np.cross(omega, sample.inertia_body @ omega))
    # Each slice uses the load available at its start, including the existing
    # 40 ms confirmation and 60 ms load ramp. No support is borrowed early.
    times = np.array([duration+.04, .03, .03, .06])
    systems = []
    for fraction in (0., .5, 1.):
        stage_feet, stage_load = feet.copy(), load.copy()
        stage_feet[leg], stage_load[leg] = target, gain*fraction
        systems.append(force_system(stage_feet-sample.com_position, stage_load, angular_map,
                                    motor_bounds, config.optimization_friction, config.fz_max_n))
    # Both initial slices have zero load on the landing foot. Reuse the
    # geometry while retaining independent LP variables for each slice.
    systems.insert(1, systems[0])
    matrices, accelerations, inequalities, bounds, variables = zip(*systems)
    ends = np.cumsum(times)
    starts = ends-times
    terminal_limit = np.maximum(np.abs(tilt), TILT_LIMIT)
    # Outside the liftoff envelope an outward velocity cannot reverse instantly.
    # Allow at most one confirmation window of coasting, then pay that tilt back.
    limit = np.maximum(terminal_limit, np.abs(tilt+.04*rate))
    rows = [block_diag(*inequalities)]
    rhs = [np.concatenate(bounds)]
    # Quadratic Bezier control points bound the entire constant-acceleration
    # arc, including extrema between phase boundaries.
    # Alternate each midpoint tangent and endpoint in chronological order.
    t = np.column_stack((starts, ends)).ravel()
    tangent = np.zeros_like(t)
    tangent[::2] = (ends-starts)/2
    elapsed = t[:, None] - starts
    dt = np.clip(elapsed, 0., times)
    weights = dt*(elapsed-.5*dt+tangent[:, None])
    matrices_at_t = np.concatenate([w[:, None, None]*m
                                    for w, m in zip(weights.T, accelerations)], axis=2)
    drift = (tilt + (t+tangent)[:, None]*rate
             + (.5*t*t+tangent*t)[:, None]*gyro)
    allowed = np.where((t == ends[-1])[:, None], terminal_limit, limit)
    rows.append(np.concatenate((matrices_at_t, -matrices_at_t), axis=1).reshape(
        -1, matrices_at_t.shape[2]))
    rhs.append(np.concatenate((allowed-drift, allowed+drift), axis=1).ravel())
    # Full support must also arrest the transverse body rate before resuming gait.
    velocity_map = np.hstack([dt*m for dt,m in zip(times,accelerations)])
    final_drift = rate + ends[-1]*gyro
    rows.extend((velocity_map, -velocity_map))
    rhs.extend((1.-final_drift, 1.+final_drift))
    result = _solve_recovery_lp(np.zeros(sum(len(v) for v in variables)), A_ub=np.vstack(rows),
                     b_ub=np.concatenate(rhs), A_eq=block_diag(*matrices), b_eq=np.tile(force,len(times)),
                     bounds=sum((list(v) for v in variables), []), method="highs")
    return result.success


def choose_brake_step(sample, feet, search, load, motor_bounds, gain, config,
                      base, rotation, nominal, lower, upper, ground_z, now, remaining):
    # Match the gravity, vertical feedback and angular PD in the MPPI seed.
    # Pitch is about the horizontal lateral axis of the current heading.
    # Even a zero-distance transfer needs 60 ms plus 40 ms confirmation.
    eligible = np.asarray(search, dtype=bool) & (np.asarray(remaining) > .06 + .04)
    if not np.any(eligible):
        return None
    yaw = Rotation.from_euler("z", sample.rpy[2]).as_matrix()
    axes = yaw[:, :2].T
    # Test the ability to stand and level first. Tracking a simultaneous XY
    # deceleration is optional; its shortfall alone must not lift a foot.
    vertical = (9.81 + 60.*(sample.desired_com_position[2]-sample.com_position[2])
                + 8.*(sample.desired_com_velocity[2]-sample.com_velocity[2]))
    force = np.array([0., 0., sample.mass_kg*vertical])
    angular = (sample.desired_rpy-sample.rpy)*[40.,40.,10.]
    angular += 8.*(sample.desired_angular_velocity_body-sample.angular_velocity_body)
    inertia = sample.inertia_body
    omega = sample.angular_velocity_body
    moment = rotation @ (inertia @ angular + np.cross(omega, inertia @ omega))
    demand = np.r_[force, axes @ moment]
    arms = feet-sample.com_position
    def capacity(arms, load):
        return wrench_fraction(arms, load, demand, axes, motor_bounds,
                               config.optimization_friction, config.fz_max_n)
    current = capacity(arms, load)
    if current >= 1.-1e-6:
        return None
    candidates = []
    for leg in np.flatnonzero(eligible):
        neutral = base + yaw @ nominal[leg]
        direction = yaw @ np.array([-demand[-1], demand[-2], 0.])
        direction /= max(np.linalg.norm(direction), 1e-9)
        previous_target = None
        for target in (neutral, neutral + .04*direction):
            target = target.copy()
            target[2] = ground_z
            target, reachable = project_ground_target(leg, target, base, rotation, lower[leg], upper[leg])
            distance = np.linalg.norm(target-feet[leg])
            # Reserve the existing 40 ms contact confirmation window.
            duration = max(.06, distance)
            if not reachable or duration+.04 >= remaining[leg]:
                continue
            if previous_target is not None and np.array_equal(target, previous_target):
                continue
            previous_target = target
            trial_arms, trial_load = arms.copy(), load.copy()
            trial_arms[leg], trial_load[leg] = target-sample.com_position, gain
            score = (capacity(trial_arms, trial_load), -distance)
            if score[0] >= 1.-1e-6 and score > (current+1e-6, -np.inf):
                candidates.append((score, leg, target, duration))
    # Stable ordering preserves the original first-wins tie break. Once
    # the highest viable score is found, lower scores cannot replace it.
    for score, leg, target, duration in sorted(candidates, key=lambda item: item[0], reverse=True):
        if survives_transfer(sample, feet, load, leg, target, duration, gain,
                             force, rotation, motor_bounds, config):
            return BrakeStep(int(leg), feet[leg].copy(), target, now, duration, current, score[0])
    return None
