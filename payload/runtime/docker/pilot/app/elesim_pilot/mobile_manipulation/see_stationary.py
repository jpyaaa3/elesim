"""Fit native SEE views at a measured, fixed stance with the full camera ROI."""
import time

import numpy as np
from scipy.optimize import minimize

from .see_optics import _balance_camera_errors, _camera_errors, _optical_residual


class _Deadline(Exception):
    pass


def _framed_fit(camera, optical, seed, bounds, corners, intrinsics):
    """Minimize worst normalized optical error inside all six frustum planes."""
    active = bounds[:, 0] < bounds[:, 1]
    if not active.any():
        return seed
    fx, fy, cx, cy, width, height = intrinsics

    def unpack(value):
        q = seed.copy()
        q[active] = value[:-1]
        return q

    def slack(value):
        q = unpack(value)
        pose = camera(q)
        x, y, z = ((corners-pose[:3,3]) @ pose[:3,:3]).T
        # Solve slightly inside the open far/right/bottom image edges. Final
        # admission still uses the ordinary full-ROI test on the resulting FK.
        frustum = np.r_[z-.1, .8-z, x-z*(4.-cx)/fx, z*(width-4.-cx)/fx-x,
                        y-z*(4.-cy)/fy, z*(height-4.-cy)/fy-y]
        return np.r_[value[-1] - _camera_errors(optical(q))**2, (frustum-1.e-6)/.01]

    result = minimize(lambda value: value[-1], np.r_[seed[active], max(_camera_errors(optical(seed)))**2],
                      method='SLSQP', bounds=[*bounds[active], (0., None)],
                      constraints=[dict(type='ineq', fun=slack)], options=dict(maxiter=64, ftol=1.e-9))
    return unpack(result.x) if np.isfinite(result.x).all() else seed


def framed_stationary_candidates(planner, proposals, snapshot, observed, cancelled, *, seconds, fit_limit=1.):
    """Refine distinct upstream rays within a deadline, keeping completed candidates."""
    deadline = time.monotonic() + seconds
    candidates = []
    refined = set()
    admitted = set()
    stats = dict(ik_calls=0, refined_proposals=[], ik_budget_exhausted=False,
                 framed_fits=0, optically_feasible=0)
    bounds = planner.operating_bounds
    corners = planner._extent_corners(observed)
    cam = planner.model.camera_pose

    def check():
        if cancelled():
            raise InterruptedError('stationary SEE fit cancelled')
        if time.monotonic() >= deadline:
            raise _Deadline

    def checked_camera(q):
        check()
        return cam(q)

    try:
        # Every proposal competes on its closest fixed-base FK sample. Give
        # all distinct views that seed before revisiting any from measured q.
        seeds = []
        for index, prop in enumerate(proposals):
            check()
            ray = prop[3:6] / max(np.linalg.norm(prop[3:6]), 1.e-9)
            cost = np.sum(((planner.poses[:,:3,3]-prop[:3])/.01)**2, axis=1)
            cost += np.sum(((planner.poses[:,:3,2]-ray)/(2*np.sin(np.deg2rad(2))))**2, axis=1)
            k = int(cost.argmin())
            seeds.append((float(cost[k]), index, k))
        seeds.sort()
        for measured_seed in (False, True):
            for _, index, k in seeds:
                check()
                if index in admitted:
                    continue
                seed = snapshot['joint']['q'] if measured_seed else planner.q[k]
                if measured_seed and np.array_equal(seed, planner.q[k]):
                    continue
                prop = proposals[index]
                optical = _optical_residual(dict(camera_xyz=prop[:3], view_vector=prop[3:6]),
                                            checked_camera, lambda: False)
                stats['ik_calls'] += 1
                refined.add(index)
                q = planner._bounded_fit(optical, seed, *bounds.T)
                q = _balance_camera_errors(optical, q, bounds)
                errors = _camera_errors(optical(q))
                if max(errors) > 1.:
                    continue
                stats['optically_feasible'] += 1
                if not planner._contains_extent(observed, cam(q)):
                    stats['framed_fits'] += 1
                    q = _framed_fit(checked_camera, optical, q, bounds, corners, planner.intrinsics)
                    errors = _camera_errors(optical(q))
                    if max(errors) > 1. or not planner._contains_extent(observed, cam(q)):
                        continue
                position_m = float(.01*errors[0])
                aim_deg = float(np.rad2deg(2*np.arcsin(errors[1]*np.sin(np.deg2rad(2)))))
                candidates.append((snapshot['pose'].copy(), q, index, position_m, aim_deg))
                # Retry the measured seed when the closest sample used up the drift reserve.
                if max(errors) <= fit_limit:
                    admitted.add(index)
    except _Deadline:
        stats['ik_budget_exhausted'] = True
    stats['refined_proposals'] = sorted(refined)
    return candidates, stats
