"""Planar quasi-static inverse load and a slow closing motion during hold.

Solve the fully raised posture with two proper contacts or the node0/node1
seat and distal jaw. Positive normal loads are compressive. All ten hinges
are independent PD springs with five sharing each bend command. Arms carry
their URDF gravitational loads. Dynamic damping, joint friction, finite
penetration, lateral torque and slip require independent physical replay.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import root

from . import roll_clearance
from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift import candidates as approaches


@lru_cache(maxsize=1)
def dimensions():
    """Neutral positions in mm along the arm, relative to the roll axis."""
    assembly = roll_clearance.Assembly()
    neutral = {k: assembly.vertices(p, {}) for k, p in assembly.moving.items()}
    node = neutral['node0']
    origin = min(node[:, 0])
    step = np.ptp(node[:, 0])
    face = max(node[:, 2])
    inset = min(node[np.isclose(node[:, 2], face), 0])-origin
    jaw = neutral['gripper_claw_left']
    masses = np.zeros(10)
    moment = np.zeros((10, 2))
    for name in assembly.moving:
        i = int(name[-1]) if name.startswith('node') else 9
        inertial = assembly.root.find(f'./link[@name="{name}"]/inertial')
        mass = float(inertial.find('mass').get('value'))
        center = np.fromstring(inertial.find('origin').get('xyz'), sep=' ')
        frame = roll_clearance.fk(assembly.root, name)
        xyz = 1000*(frame[:3, :3] @ center+frame[:3, 3]-assembly.axis)
        masses[i] += mass
        moment[i] += mass*(xyz[[0, 2]]-[origin+i*step, 0.])
    return origin, step, face, inset, max(jaw[:, 2]), masses, moment/masses[:, None]


@lru_cache(maxsize=4096)
def equilibrium(d, q3, load, t_mm=None):
    """Command q4 for a distal force (N) at q3 (degrees).

    t_mm is the abscissa on the node1 inner face from its joint. If omitted,
    use simultaneous node0 and node1 support and solve the two normal
    reactions without shear. Negative reactions falsify that hypothesis.
    """
    origin, step, h, end, jaw, masses, com = dimensions()
    r = d/2
    if load <= 0 or not 150 <= d <= 250 or (t_mm is not None and not end <= t_mm <= step-end):
        raise ValueError('Invalid load, diameter or node1 contact')
    gravity = np.array([0., .3*9.81])

    def equations(x, result=False):
        # Positive angle in this X,Z section is the negative URDF bend.
        theta = np.cumsum(x[:10])
        along = np.column_stack((np.cos(theta), np.sin(theta)))
        normal = np.column_stack((-np.sin(theta), np.cos(theta)))
        joint = [origin, 0.]+step*np.vstack((np.zeros(2), np.cumsum(along, axis=0)[:-1]))
        forces = np.zeros_like(joint)
        forces[9] = load*normal[9]
        if t_mm is None:
            # Ends of the short flat faces truncate the ideal tangent lines.
            # Below the facet switch, the disk sits on the two corners.
            mid = (theta[0]+theta[1])/2
            axis = np.array([-np.sin(mid), np.cos(mid)])
            if (r+h)*np.tan(x[1]/2) >= end:
                c = joint[1]+axis*(r+h)/np.cos(x[1]/2)
                contacts = normal[:2]
            else:
                corners = joint[1]+along[:2]*np.array([[-end], [end]])+h*normal[:2]
                c = corners.mean(0)+axis*np.sqrt(r*r-np.sum((corners[1]-corners[0])**2)/4)
                contacts = (c-corners)/r
            reactions = np.linalg.solve(contacts.T, gravity-forces[9])
            forces[:2] = reactions[:, None]*contacts
            shear = 0.
        else:
            c = joint[1]+t_mm*along[1]+(r+h)*normal[1]
            # Equal, opposed circumferential moments about the cylinder axis.
            p, shear = np.linalg.solve(np.column_stack((normal[1], along[1]-along[9])),
                                       gravity-forces[9])
            reactions = np.array([0., p])
            forces[1] = p*normal[1]+shear*along[1]
            forces[9] -= shear*along[9]
        # Moments on the arm in N mm. Tangential contact couples cancel up
        # to node1 but only the distal couple acts on subsequent hinges.
        distal = np.cumsum(forces[::-1], axis=0)[::-1]
        torque = distal[:, 0]*(c[1]-joint[:, 1])-distal[:, 1]*(c[0]-joint[:, 0])
        torque[2:] += shear*r
        cx = joint[:, 0]+com[:, 0]*along[:, 0]+com[:, 1]*normal[:, 0]
        torque -= 9.81*(np.cumsum((masses*cx)[::-1])[::-1]-joint[:, 0]*np.cumsum(masses[::-1])[::-1])
        commanded = np.repeat([np.deg2rad(-q3), x[-1]], 5)/5
        gap = (c-joint[9]) @ normal[9]-r-jaw
        if not result:
            return np.r_[x[:10]-commanded-torque/200000., gap/100.]
        return dict(q_command_deg=[float(q3), float(-np.rad2deg(x[-1]))],
                    q_actual_deg=(-np.rad2deg(x[:10].reshape(2, 5).sum(1))).tolist(),
                    center_xz_mm=c.tolist(), housing_gap_mm=float(np.hypot(c[0], c[1]-60)-r),
                    jaw_span_mm=float((c-joint[9])@along[9]),
                    proximal_N=reactions.tolist(), distal_N=float(load), shear_N=float(shear),
                    node_spread_rad=np.ptp(x[:10].reshape(2, 5), axis=1).tolist())

    initial = np.deg2rad(140-.34*(d-175.)+.35*(q3+55))
    sol = root(equations, np.r_[np.repeat([np.deg2rad(-q3), initial], 5)/5, initial])
    if not sol.success or np.max(np.abs(equations(sol.x))) > 1e-6:
        raise ValueError('No converged contact force balance')
    return equations(sol.x, True)


def _follow(path, start, finish):
    # Unload while returning to horizontal, then slowly follow inward creep.
    correction = (np.deg2rad(start)/5-path[-1, 2:])
    result = path.copy()
    result[:, 2:] += _ramp(TICKS, 822, 1020)[:, None]*correction
    result[:, 2:] += _ramp(TICKS, 1020, 1560)[:, None]*np.deg2rad(np.subtract(finish, start))/5
    return validate(result)


def candidates(d, path, kernel, weights, q_deg):
    approach = approaches(d, path, kernel, weights, q_deg)['push_slide']
    q = float(np.clip(-39.+.12*(d-175.), -43., -36.))
    out = {}
    for force in (2., 4.):
        def pose(bend, t):
            return equilibrium(d, bend, force, t)['q_command_deg']
        center = pose(q, 24.)
        begin = pose(q, 29.)
        for label, start, end in [('fixed', center, center), ('feed', begin, pose(q, 19.)),
                                  ('follow', begin, pose(q-6., 19.)), ('sweep', begin, pose(q-11., 16.))]:
            out[f'{label}_{force:g}N'] = _follow(approach, start, end)
    return out


def study(d, a, b, k, w, q, sol):
    return candidates(d, b, k, w, q)
