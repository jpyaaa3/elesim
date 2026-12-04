"""Optical residuals and bounded arm / planted-stance fits for a native SEE target."""
import numpy as np
from scipy.optimize import minimize

from .base_executor import PLANTED_TRIM_DISTANCE, PLANTED_TRIM_YAW


def _camera_errors(residual):
    return np.linalg.norm(residual.reshape(2, 3), axis=1)


def _balance_camera_errors(residual, seed, bounds):
    """Minimize the larger of the normalized position and aim errors."""
    active = bounds[:, 0] < bounds[:, 1]
    if not np.any(active):
        return seed
    def unpack(z):
        q = seed.copy()
        q[active] = z[:-1]
        return q
    def slack(z):
        return z[-1] - _camera_errors(residual(unpack(z)))**2
    initial = np.r_[seed[active], max(_camera_errors(residual(seed)))**2]
    fit = minimize(lambda z: z[-1], initial, method='SLSQP',
                   bounds=[*bounds[active], (0., None)],
                   constraints=[dict(type='ineq', fun=slack)],
                   options=dict(maxiter=64, ftol=1e-9))
    if np.all(np.isfinite(fit.x)):
        candidate = unpack(fit.x)
        if max(_camera_errors(residual(candidate))) < np.sqrt(initial[-1]):
            return candidate
    return seed


def _optical_residual(proposal, camera, cancelled):
    position = np.asarray(proposal['camera_xyz'])
    ray = np.asarray(proposal['view_vector'])
    ray = ray / np.linalg.norm(ray)
    def evaluate(q):
        if cancelled():
            raise InterruptedError('SEE alignment cancelled')
        pose = camera(q)
        return np.r_[(pose[:3, 3] - position) / .01,
                     (pose[:3, 2] - ray) / (2*np.sin(np.deg2rad(2)))]
    return evaluate


def _align_camera(planner, residual, seed, bounds):
    seed = np.clip(seed, *bounds.T)
    seed_error = max(_camera_errors(residual(seed)))
    if seed_error < 1e-6:
        return seed
    q = planner._bounded_fit(residual, seed, *bounds.T)
    if max(_camera_errors(residual(q))) > 1.:
        q = _balance_camera_errors(residual, q, bounds)
    return q if max(_camera_errors(residual(q))) < seed_error else seed


def _planted_camera_trim(planner, proposal, parked, seed, bounds, cancelled):
    """Fit the same optical goal with bounded stance XY/yaw plus the arm."""
    def evaluate(v):
        destination = parked['pose'].copy()
        destination[2] += v[-1]
        camera = planner.camera_at(destination, v[:-1], parked)
        shift = np.asarray(proposal['camera_xyz'])[:2] - camera[:2, 3]
        shift *= min(1., (PLANTED_TRIM_DISTANCE - .002) / max(np.linalg.norm(shift), 1.e-12))
        destination[:2] += shift
        camera[:2, 3] += shift
        return destination, camera

    residual = _optical_residual(proposal, lambda v: evaluate(v)[1], cancelled)
    yaw_limit = PLANTED_TRIM_YAW - np.deg2rad(.25)
    limits = np.vstack([bounds, [-yaw_limit, yaw_limit]])
    value = _align_camera(planner, residual, np.r_[seed, 0.], limits)
    # When aim is just inside its limit, leave room for measured stance
    # settling by balancing it against the available optical position error.
    if .5 < max(_camera_errors(residual(value))) <= 1.:
        value = _balance_camera_errors(residual, value, limits)
    return evaluate(value)[0], value[:-1], residual(value)
