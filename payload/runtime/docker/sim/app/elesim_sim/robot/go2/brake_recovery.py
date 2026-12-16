"""Grounded wrench feasibility and single-foot recovery during Go2 braking."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import linprog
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
    blocks, bounds, moments, variables = [], [], [], []
    for i in np.flatnonzero(load > 0):
        blocks.append(np.vstack((maps[i], -maps[i], friction)))
        bounds.extend(np.r_[limits[i]-offsets[i], limits[i]+offsets[i], np.zeros(4)])
        moments.append(np.cross(axes, arms[i]))
        variables.extend([(None, None), (None, None), (0., load[i]*fz_max)])
    force = np.tile(np.eye(3), len(blocks))
    return force, np.hstack(moments), block_diag(*blocks), bounds, variables


def wrench_fraction(arms, load, demand, axes, motor_bounds, mu, fz_max):
    if not np.any(load > 0):
        return 0.
    force, moment, inequalities, bounds, variables = force_system(
        arms, load, np.atleast_2d(axes), motor_bounds, mu, fz_max)
    lhs = np.vstack((force, moment))
    result = linprog(np.r_[np.zeros(lhs.shape[1]), -1.],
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
    for fraction in (0., 0., .5, 1.):
        stage_feet, stage_load = feet.copy(), load.copy()
        stage_feet[leg], stage_load[leg] = target, gain*fraction
        systems.append(force_system(stage_feet-sample.com_position, stage_load, angular_map,
                                    motor_bounds, config.optimization_friction, config.fz_max_n))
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
    for begin,end in zip(starts,ends):
        for t, tangent in ((begin, (end-begin)/2), (end, 0.)):
            dt = np.clip(t-starts, 0., times)
            weights = dt*(t-starts-.5*dt+tangent)
            matrix = np.hstack([w*m for w,m in zip(weights,accelerations)])
            drift = tilt+(t+tangent)*rate+(.5*t*t+tangent*t)*gyro
            rows.extend((matrix,-matrix))
            allowed = terminal_limit if t == ends[-1] else limit
            rhs.extend((allowed-drift,allowed+drift))
    # Full support must also arrest the transverse body rate before resuming gait.
    velocity_map = np.hstack([dt*m for dt,m in zip(times,accelerations)])
    final_drift = rate + ends[-1]*gyro
    rows.extend((velocity_map, -velocity_map))
    rhs.extend((1.-final_drift, 1.+final_drift))
    result = linprog(np.zeros(sum(len(v) for v in variables)), A_ub=np.vstack(rows),
                     b_ub=np.concatenate(rhs), A_eq=block_diag(*matrices), b_eq=np.tile(force,len(times)),
                     bounds=sum((list(v) for v in variables), []), method="highs")
    return result.success


def choose_brake_step(sample, feet, search, load, motor_bounds, gain, config,
                      base, rotation, nominal, lower, upper, ground_z, now, remaining):
    # Match the gravity, vertical feedback and angular PD in the MPPI seed.
    # Pitch is about the horizontal lateral axis of the current heading.
    if not np.any(search):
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
    best, best_score = None, (current+1e-6, -np.inf)
    for leg in np.flatnonzero(search):
        neutral = base + yaw @ nominal[leg]
        direction = yaw @ np.array([-demand[-1], demand[-2], 0.])
        direction /= max(np.linalg.norm(direction), 1e-9)
        for target in (neutral, neutral + .04*direction):
            target = target.copy()
            target[2] = ground_z
            target, reachable = project_ground_target(leg, target, base, rotation, lower[leg], upper[leg])
            distance = np.linalg.norm(target-feet[leg])
            # Reserve the existing 40 ms contact confirmation window.
            duration = max(.06, distance)
            if not reachable or duration+.04 >= remaining[leg]:
                continue
            trial_arms, trial_load = arms.copy(), load.copy()
            trial_arms[leg], trial_load[leg] = target-sample.com_position, gain
            score = (capacity(trial_arms, trial_load), -distance)
            if score[0] >= 1.-1e-6 and score > best_score and survives_transfer(
                    sample, feet, load, leg, target, duration, gain, force, rotation, motor_bounds, config):
                best_score = score
                best = BrakeStep(int(leg), feet[leg].copy(), target, now, duration, current, score[0])
    return best
