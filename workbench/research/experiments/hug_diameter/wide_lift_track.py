"""Continue the grasp on node2 and the gripper without planar slip.

At the first sample both proximal corners are tangent but node1 is unloaded.
As the proximal bend opens the contact can travel along node2. Match the
two implied cylinder spins between adjacent samples. This local static
construction ignores axial torque and inertia. Its friction and clearance
estimates are diagnostic only. The replay uses unmodified physical contacts.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import root

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_balance import dimensions
from .wide_lift_pulse import pulse
from .wide_lift_seat import saddle
from .wide_lift_slip import _perp
from .wide_lift_wrap import pregrip


@lru_cache(maxsize=128)
def branch(d, initial, pressure=24., tail=3.6, final=-5., steps=18):
    """Return wrenches, ten hinge angles and the two command bends per pose."""
    if not 175 <= d <= 250 or not -40 <= initial < final <= -3 or not 0 < tail <= pressure <= 40 or steps < 8:
        raise ValueError('Outside node2 rolling branch')
    origin, step, h, inset, jaw, mass, com = dimensions()
    radius = d/2.
    seed = pregrip(d, initial, pressure)
    x = np.r_[-np.array(seed['nodes_rad']), seed['center_xz_mm'], -np.deg2rad(seed['q_command_deg'][1])]
    previous = None
    records = []
    for progress in np.linspace(0., 1., steps+1):
        q3 = initial+(final-initial)*progress
        alpha = np.pi/2*progress
        gravity = 9.81*np.sin(alpha)
        load = tail+(pressure-tail)*np.cos(alpha)

        def solve(state, report=False):
            theta = np.cumsum(state[:10])
            along = np.column_stack((np.cos(theta), np.sin(theta)))
            normal = _perp(along)
            pivot = [origin, 0.]+step*np.vstack((np.zeros(2), np.cumsum(along, axis=0)[:-1]))
            center = state[10:12]
            origin_face = pivot+np.array([h]*9+[jaw])[:,None]*normal
            spans = ((center-origin_face)*along).sum(axis=1)
            spans = np.clip(spans, [inset]*9+[79.], [step-inset]*9+[139.])
            surfaces = origin_face+spans[:,None]*along
            dist = np.linalg.norm(center-surfaces, axis=1)
            nodes = [2,9]
            n = (center-surfaces[nodes])/dist[nodes,None]
            tangent = _perp(n)
            proximal, shear = np.linalg.solve(np.column_stack((n[0], tangent[0]-tangent[1])),
                                               [0.,.3*gravity]-load*n[1])
            forces = np.zeros_like(pivot)
            forces[2] = proximal*n[0]+shear*tangent[0]
            forces[9] = load*n[1]-shear*tangent[1]
            distal = np.cumsum(forces[::-1], axis=0)[::-1]
            torque = (center[1]-pivot[:,1])*distal[:,0]-(center[0]-pivot[:,0])*distal[:,1]
            torque[3:] -= radius*shear
            cx = pivot[:,0]+com[:,0]*along[:,0]+com[:,1]*normal[:,0]
            torque -= gravity*(np.cumsum((mass*cx)[::-1])[::-1]-pivot[:,0]*np.cumsum(mass[::-1])[::-1])
            target = np.repeat([-np.deg2rad(q3), state[-1]], 5)/5.
            arms = surfaces[nodes]-pivot[nodes]
            if previous is None:
                constraint = dist[1]-radius
            else:
                th, base, c, levers, t = previous
                movement = pivot[nodes]-base+(theta[nodes]-th)[:,None]*_perp((arms+levers)/2.)
                travel = ((center-c-movement)*(tangent+t)/2.).sum(axis=1)
                constraint = travel[1]-travel[0]
            if not report:
                return np.r_[state[:10]-target-torque/200000., (dist[nodes]-radius)/100., constraint/100.]
            if proximal <= 0 or dist[:5].min() < radius-1e-5:
                raise ValueError('Node2 contact mode lost')
            mu = np.hypot(shear, .3*9.81*np.cos(alpha)/2)/min(proximal, load)
            contact = theta[nodes], pivot[nodes], center, arms, tangent
            return contact, dict(roll_deg=float(90.*progress-90.), nodes_rad=(-state[:10]).tolist(),
                                 q_command_deg=[float(q3), float(-np.rad2deg(state[-1]))],
                                 center_xz_mm=center.tolist(), spans_mm=spans[nodes].tolist(),
                                 proximal_N=float(proximal), distal_N=float(load), shear_N=float(shear),
                                 axial_and_planar_mu=float(mu), constraint_error_mm=float(constraint))

        fit = root(solve, x)
        if not fit.success or np.max(abs(solve(fit.x))) > 1e-6:
            raise ValueError('Could not follow node2 contact')
        x = fit.x
        previous, record = solve(x, True)
        records.append(record)
    return records


def track(d, source, *, begin=790, pressure=24., endpoint=True):
    """Blend the transient acquisition onto a rolling trajectory.

    The commanded grip can differ from the branch at the start. This
    correction is open loop. Reaching the ideal branch is not guaranteed.
    """
    target = source.copy()
    start = float(np.clip(5.*round(np.rad2deg(source[begin,2])), -35., -15.))
    states = branch(d, start, pressure)
    knots = [s['roll_deg'] for s in states]
    bends = np.array([s['q_command_deg'] for s in states])
    roll = np.rad2deg(source[:,1])
    handoff = _ramp(TICKS, begin, begin+55)
    for i in range(2):
        desired = np.deg2rad(np.interp(roll, knots, bends[:,i]))/5.
        target[:,2+i] += handoff*(desired-source[:,2+i])
    if endpoint:
        stop = np.deg2rad(saddle(d, -5., .15)['q_command_deg'])/5.
        target[:,2:] += _ramp(TICKS, 950, 1050)[:,None]*(stop-target[:,2:])
    return validate(target)


def study(d, a, b, k, w, q, sol):
    out = {}
    for extra in (9.,12.):
        source = pulse(d, q, sol['xy_mm'], extra, -10, 0., 0.)
        for begin in (780, 805):
            for pressure in (16., 24., 32., 40.):
                for endpoint in (False, True):
                    name = f'track_{extra:g}_{begin}_{pressure:g}_{int(endpoint)}'
                    try:
                        out[name] = track(d, source, begin=begin, pressure=pressure, endpoint=endpoint)
                    except ValueError as exc:
                        out[name] = str(exc)
    return out
