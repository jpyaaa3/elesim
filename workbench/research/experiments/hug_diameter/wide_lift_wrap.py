"""Design the initial loaded wrap, distinct from the raised saddle posture.

In the arm plane at roll -90 degrees gravity has no component. The two
opposed in-plane resultants must run along the chord joining the two
contact points. The axial share of gravity is an extra friction demand.
The calculation is an optimistic screen that neglects out-of-plane torque,
damping, sliding, transient contact and floor support. It cannot certify lift.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import root

from .wide_lift_balance import dimensions


@lru_cache(maxsize=1024)
def pregrip(d, q3, load, joint_index=2):
    """Return the distal command for a proximal command and normal load in N.

    At a junction of proximal links choose the first support to carry the
    normal load, leaving the next one just tangent. q3 is total degrees.
    """
    if not 150 <= d <= 250 or not -45 <= q3 <= -5 or not 0 < load <= 40 or joint_index not in (1, 2, 3):
        raise ValueError('Invalid initial wrap')
    origin, step, h, inset, jaw, _, _ = dimensions()
    i, r = joint_index, d/2

    def solve(x, report=False):
        theta = np.cumsum(x[:10])
        along = np.column_stack((np.cos(theta), np.sin(theta)))
        normal = np.column_stack((-np.sin(theta), np.cos(theta)))
        p = [origin, 0.]+step*np.vstack((np.zeros(2), np.cumsum(along, axis=0)[:-1]))
        mid = (theta[i-1]+theta[i])/2
        axis = np.array([-np.sin(mid), np.cos(mid)])
        if (r+h)*np.tan(x[i]/2) < inset:
            corners = p[i]+h*normal[i-1:i+1]+np.array([[-inset], [inset]])*along[i-1:i+1]
            center = corners.mean(0)+axis*np.sqrt(r*r-np.sum((corners[1]-corners[0])**2)/4)
            first_normal = (center-corners[0])/r
        else:
            center = p[i]+axis*(r+h)/np.cos(x[i]/2)
            first_normal = normal[i-1]
        span = (center-p[9]) @ along[9]
        tip = p[9]+min(span, 139.)*along[9]+jaw*normal[9]
        radius = np.linalg.norm(center-tip)
        last_normal = (center-tip)/radius
        chord = first_normal-last_normal
        # Force on the final link is the reaction of the object. Hinges
        # upstream of the proximal contact experience zero net moment.
        reaction = load*chord/(chord @ first_normal)
        arm = tip-p
        torque = arm[:, 0]*reaction[1]-arm[:, 1]*reaction[0]
        torque[:i] = 0.
        cmd = np.repeat([np.deg2rad(-q3), x[-1]], 5)/5
        if not report:
            return np.r_[x[:10]-cmd-torque/200000., (radius-r)/100.]
        shear = np.linalg.norm(reaction-load*first_normal)
        required = np.hypot(shear, .3*9.81/2)/load
        return dict(q_command_deg=[float(q3), float(-np.rad2deg(x[-1]))],
                    q_actual_deg=(-np.rad2deg(x[:10].reshape(2, 5).sum(1))).tolist(),
                    nodes_rad=(-x[:10]).tolist(), center_xz_mm=center.tolist(),
                    jaw_span_mm=float(span), pressure_N=float(load), tangential_N=float(shear),
                    normal_offset_deg=float(np.rad2deg(np.arccos(np.clip(-first_normal @ last_normal, -1., 1.)))),
                    support_normal=first_normal.tolist(), tip_normal=last_normal.tolist(),
                    axial_and_planar_mu=float(required), linear_reference_solver_y_mm=float(center[0]+103.5))

    beta = np.deg2rad(145.-.3*(d-175.))
    x = root(solve, np.r_[np.repeat([np.deg2rad(-q3), beta], 5)/5, beta])
    if not x.success or np.max(np.abs(solve(x.x))) > 1e-6:
        raise ValueError('No converged wrap')
    return solve(x.x, True)
