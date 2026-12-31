"""Acquire a standing large cylinder and leave it on the ground.

Development control for isolating the approach and closure. There is no
lift command. The independent diagnostic is whether the simulator detects a
proper grasp and how long it takes to drift or hit a forbidden link. Use the
normal replay verdict without reclassifying any timeout as a success.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import root

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_balance import dimensions
from .wide_lift_wrap import pregrip


@lru_cache(maxsize=2048)
def tangent(d, q_deg, xy_mm, stroke, load):
    """Close around the specified upright disk at a fixed slide extension.

    Use total q angles in degrees and positive retraction stroke in mm.
    Choose the closest finite inner faces in the URDF. Two equal normal
    loads plus balanced in-plane friction produce collinear resultants on
    the disk. The command compensates the ten hinges as independent springs
    at roll -90 degrees. No axial force is applied while the floor supports
    the object. During lift, gravity increases the required friction.
    """
    if not 150 <= d <= 250 or not 0 <= load <= 20 or not 0 <= stroke <= 60:
        raise ValueError('Outside upright closure model')
    origin, step, h, inset, jaw, _, _ = dimensions()
    center = np.array([xy_mm[1]-103.5+stroke, -xy_mm[0]])
    # The five proximal bars and the gripper base and claws on node9.
    links = np.array([0, 1, 2, 3, 4, 9, 9])
    height = np.array([h]*5+[35.5, jaw])
    start = np.array([inset]*5+[50., 79.])
    end = np.array([step-inset]*5+[83.5, 139.])

    def solve(x, report=False):
        theta = np.cumsum(x[:10])
        along = np.column_stack((np.cos(theta), np.sin(theta)))
        normal = np.column_stack((-np.sin(theta), np.cos(theta)))
        p = [origin, 0.]+step*np.vstack((np.zeros(2), np.cumsum(along, axis=0)[:-1]))
        base = p[links] + height[:, None]*normal[links]
        span = np.einsum('ij,ij->i', center-base, along[links])
        offsets = center-base-np.clip(span, start, end)[:, None]*along[links]
        dist = np.linalg.norm(offsets, axis=1)
        a, b = int(np.argmin(dist[:5])), int(np.argmin(dist[5:])+5)
        n0, n1 = offsets[[a,b]] / dist[[a,b], None]
        chord = n0-n1
        reaction = load*chord/(chord @ n0)
        arm = center-offsets[b]-p
        torque = arm[:, 0]*reaction[1]-arm[:, 1]*reaction[0]
        torque[:a+1] = 0.
        commanded = np.repeat(x[-2:], 5)/5
        if not report:
            return np.r_[x[:10]-commanded-torque/200000., (dist[[a,b]]-d/2)/100.]
        return dict(q_command_deg=(-np.rad2deg(x[-2:])).tolist(), nodes_rad=(-x[:10]).tolist(),
                    stroke_mm=float(stroke), center_xz_mm=center.tolist(), normal_N=float(load),
                    proximal=f'node{a}', distal='gripper_base' if b == 5 else 'gripper_claw',
                    planar_mu=float(np.linalg.norm(chord/(chord @ n0)-n0)),
                    gaps_mm=(dist-d/2).tolist())

    q = np.deg2rad(np.negative(q_deg))
    fit = root(solve, np.r_[np.repeat(q, 5)/5, q])
    if not fit.success or np.max(np.abs(solve(fit.x))) > 1e-6:
        raise ValueError('No converged upright closure')
    return solve(fit.x, True)


def approach(touch, compressed, *, lead=False, slow=False):
    """Unfold at neutral roll. Give the proximal bend a positive bias when
    rotating the arm to avoid sweeping the bar corners through the object.

    Keep slide fixed before first contact. The slower control changes only
    the loading rate after the nominal tangency.
    """
    t = TICKS
    a0, b0 = touch['q_command_deg']
    a1, b1 = compressed['q_command_deg']
    if touch['stroke_mm'] != compressed['stroke_mm']:
        raise ValueError('Closure requires a fixed slide position')
    slide = -120.+(120.-touch['stroke_mm'])*_ramp(t, 260, 555)
    roll = -90.*_ramp(t, 325, 525)
    proximal = -170.+220.*_ramp(t, 0, 360)
    distal = 170.-208.*_ramp(t, 0, 360)
    proximal += (a0+4.-50.)*_ramp(t, 465, 630)
    distal += (b0+6.+38.)*_ramp(t, 360, 630)
    proximal -= 4.*_ramp(t, 630, 660 if lead else 690)
    distal -= 6.*_ramp(t, 630, 690)
    load = _ramp(t, 705, 825 if slow else 765)
    proximal += (a1-a0)*load
    distal += (b1-b0)*load
    q = np.column_stack((slide/1000., np.deg2rad(roll), np.deg2rad(proximal)/5., np.deg2rad(distal)/5.))
    return validate(q)


def study(d, a, b, k, w, q, sol):
    xy = tuple(sol['xy_mm'])
    reserve = pregrip(d, -25., 8.)['linear_reference_solver_y_mm'] - xy[1]
    variants = {}
    for mode, stroke in [('direct', 0.), ('reserve', float(np.clip(reserve, 0., 60.)))]:
        for name, force in [('low', 5.), ('sync', 9.), ('lead', 9.), ('slow', 9.)]:
            key = f'{mode}_{name}'
            try:
                touch = tangent(d, tuple(q), xy, stroke, 0.)
                compressed = tangent(d, tuple(q), xy, stroke, force)
                variants[key] = approach(touch, compressed, lead=name == 'lead', slow=name == 'slow')
            except ValueError as exc:
                variants[key] = str(exc)
    return variants
