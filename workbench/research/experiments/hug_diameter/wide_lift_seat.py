"""Shallow loaded posture carried by the two corners flanking node1/node2.

At small proximal bend the finite length of the inner faces matters. The
cylinder can settle between two vertices, with one normal pushing outward.
The distal jaw contacts near its tip, with very little commanded load. The
model predicts equilibrium at roll zero. It predicts neither capture nor
the retention verdict, which must be tested in the unchanged simulator.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import root

from .wide_balance import relax
from .wide_lift import candidates as approaches
from .wide_lift_balance import dimensions


@lru_cache(maxsize=1024)
def saddle(d, q3, load, joint_index=2):
    """Solve force, moment, ten spring balances and the gripper contact gap.

    All forces on the cylinder are normal, passing through the cylinder
    axis. A negative predicted support reaction indicates that this assumed
    three-contact state alone cannot support the selected load.
    """
    if not 150 <= d <= 250 or not -18 <= q3 <= 6 or not 0 < load < 5 or joint_index not in (1, 2, 3):
        raise ValueError('Outside the shallow seat model')
    origin, step, h, inset, jaw, mass, com = dimensions()
    i, r = joint_index, d/2

    def calculate(x, report=False):
        theta = np.cumsum(x[:10])
        along = np.column_stack((np.cos(theta), np.sin(theta)))
        normal = np.column_stack((-np.sin(theta), np.cos(theta)))
        p = [origin, 0.]+step*np.vstack((np.zeros(2), np.cumsum(along, axis=0)[:-1]))
        # Equal distances from two corners fix the cylinder centre. Select
        # the upper intersection of the two circles of radius r.
        corners = p[i]+h*normal[i-1:i+1]+np.array([[-inset], [inset]])*along[i-1:i+1]
        mid = (theta[i-1]+theta[i])/2
        height = np.sqrt(r*r-np.sum((corners[1]-corners[0])**2)/4)
        center = corners.mean(0)+height*np.array([-np.sin(mid), np.cos(mid)])
        supports = (center-corners)/r
        # 50 mm of node9 plus 89 mm to the end of the claw contact face.
        span = (center-p[9]) @ along[9]
        tip = p[9]+min(span, 139.)*along[9]+jaw*normal[9]
        distance = np.linalg.norm(center-tip)
        forces = np.zeros_like(p)
        forces[9] = load*(center-tip)/distance
        reactions = np.linalg.solve(supports.T, [0., .3*9.81]-forces[9])
        forces[i-1:i+1] = reactions[:, None]*supports
        distal = np.cumsum(forces[::-1], axis=0)[::-1]
        torque = distal[:, 0]*(center[1]-p[:, 1])-distal[:, 1]*(center[0]-p[:, 0])
        cx = p[:, 0]+com[:, 0]*along[:, 0]+com[:, 1]*normal[:, 0]
        torque -= 9.81*(np.cumsum((mass*cx)[::-1])[::-1]-p[:, 0]*np.cumsum(mass[::-1])[::-1])
        command = np.repeat([np.deg2rad(-q3), x[-1]], 5)/5
        if not report:
            return np.r_[x[:10]-command-torque/200000., (distance-r)/100.]
        return dict(q_command_deg=[float(q3), float(-np.rad2deg(x[-1]))],
                    q_actual_deg=(-np.rad2deg(x[:10].reshape(2, 5).sum(1))).tolist(),
                    center_xz_mm=center.tolist(), housing_gap_mm=float(np.hypot(center[0], center[1]-60)-r),
                    jaw_span_mm=float(span), joint_index=i, nodes_rad=(-x[:10]).tolist(),
                    proximal_N=reactions.tolist(), distal_N=float(load),
                    forces_N=forces[[i-1, i, 9]].tolist(), tangent_residual_mm=float(distance-r))

    distal = np.deg2rad(150.-.28*(d-175.))
    sol = root(calculate, np.r_[np.repeat([np.deg2rad(-q3), distal], 5)/5, distal])
    if not sol.success or np.max(np.abs(calculate(sol.x))) > 1e-6:
        raise ValueError('No converged shallow seat')
    return calculate(sol.x, True)


def study(d, a, b, k, w, q, sol):
    """A matched endpoint change with the prior wide_balance lift prefix."""
    base = approaches(d, b, k, w, q)['push_slide']
    out = {}
    for angle in (-10., -7.5, -5.):
        for force in (.14, .393, .67):
            candidate = saddle(d, angle, force)
            name = f'seat_{-angle:g}_{round(1000*force)}'
            out[name] = relax(base, candidate['q_command_deg'])
    return out
