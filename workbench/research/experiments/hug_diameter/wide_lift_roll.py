"""A quasi-static continuation from upright closure to the raised saddle.

The intended cylinder follows the arm's roll with its axis perpendicular to
the plane of bending. Use two adjacent proximal corners (or faces), the end
of the jaw, and a chosen distal normal load. Balance in-plane force and
moment, compensating gravity on the ten bends. The axial share assumes two
contacts split gravity equally. Neither out-of-plane torque nor dynamics
are solved. Force and friction predictions must be checked against replay.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import root

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .wide_lift_acquire import approach, tangent
from .wide_lift_balance import dimensions
from .wide_lift_wrap import pregrip


@lru_cache(maxsize=4096)
def tilted(d, q3, load, roll):
    """Design a command at a roll in total degrees, -90 upright to 0 raised.

    Contact friction on node1 and the gripper must give equal and opposite
    moments around the cylinder. Use the least shear that keeps both support
    normals compressive. Node2 contributes only normal support in this model.
    """
    if not 150 <= d <= 250 or not -45 <= q3 <= -3 or not 0 < load <= 30 or not -90 <= roll <= 0:
        raise ValueError('Outside tilted contact model')
    origin, step, h, inset, jaw, mass, com = dimensions()
    r = d/2
    g = 9.81*np.cos(np.deg2rad(roll))
    axial = -.3*9.81*np.sin(np.deg2rad(roll))

    def solve(x, report=False):
        theta = np.cumsum(x[:10])
        along = np.column_stack((np.cos(theta), np.sin(theta)))
        normal = np.column_stack((-np.sin(theta), np.cos(theta)))
        p = [origin, 0.] + step*np.vstack((np.zeros(2), np.cumsum(along, axis=0)[:-1]))
        mid = (theta[1]+theta[2])/2
        axis = np.array([-np.sin(mid), np.cos(mid)])
        if (r+h)*np.tan(x[2]/2) < inset:
            corners = p[2]+h*normal[1:3]+np.array([[-inset], [inset]])*along[1:3]
            c = corners.mean(0)+axis*np.sqrt(r*r-np.sum((corners[1]-corners[0])**2)/4)
            supports = (c-corners)/r
        else:
            c = p[2]+axis*(r+h)/np.cos(x[2]/2)
            supports = normal[1:3]
        span = (c-p[9]) @ along[9]
        tip = p[9]+min(span, 139.)*along[9]+jaw*normal[9]
        distance = np.linalg.norm(c-tip)
        n = (c-tip)/distance
        tangent = np.array([supports[0], n])[:, ::-1]*[-1., 1.]
        # The two normal loads are affine functions of the signed shear.
        # Project zero onto the interval with both reactions nonnegative.
        rhs = np.column_stack(([0., .3*g]-load*n, tangent[1]-tangent[0]))
        initial, slope = np.linalg.solve(supports.T, rhs).T
        crossing = -initial/slope
        lower = max(crossing[slope > 0], default=-np.inf)
        upper = min(crossing[slope < 0], default=np.inf)
        shear = float(np.clip(0., lower, upper))
        reactions = initial+shear*slope
        forces = np.zeros_like(p)
        forces[1:3] = reactions[:, None]*supports
        forces[1] += shear*tangent[0]
        forces[9] = load*n-shear*tangent[1]
        total = np.cumsum(forces[::-1], axis=0)[::-1]
        torque = total[:, 0]*(c[1]-p[:, 1])-total[:, 1]*(c[0]-p[:, 0])
        torque[2:] -= r*shear
        cx = p[:, 0]+com[:, 0]*along[:, 0]+com[:, 1]*normal[:, 0]
        torque -= g*(np.cumsum((mass*cx)[::-1])[::-1]-p[:, 0]*np.cumsum(mass[::-1])[::-1])
        command = np.repeat([np.deg2rad(-q3), x[-1]], 5)/5
        if not report:
            return np.r_[x[:10]-command-torque/200000., (distance-r)/100.]
        if lower > upper+1e-7 or min(reactions) < -1e-7 or reactions[0] <= 0 or span < 79:
            raise ValueError('No admissible two-corner and jaw support')
        mu = np.hypot(shear, axial/2)/min(load, reactions[0])
        return dict(q_command_deg=[float(q3), float(-np.rad2deg(x[-1]))], roll_deg=float(roll),
                    nodes_rad=(-x[:10]).tolist(), center_xz_mm=c.tolist(),
                    proximal_N=reactions.tolist(), distal_N=float(load), jaw_span_mm=float(span),
                    forces_N=forces[[1,2,9]].tolist(), axial_total_N=float(axial),
                    signed_shear_N=shear, axial_and_planar_mu=float(mu))

    beta = np.deg2rad(150.-.29*(d-175.)+.35*(q3+10.))
    fit = root(solve, np.r_[np.repeat([np.deg2rad(-q3), beta], 5)/5, beta])
    if not fit.success or np.max(np.abs(solve(fit.x))) > 1e-6:
        raise ValueError('No converged tilted balance')
    return solve(fit.x, True)


@lru_cache(maxsize=256)
def continuation(d, initial, finish, pressure, support, opening_deg):
    """Roll samples in degrees. Return q3/q4 and the model's peak friction."""
    if not 10 <= opening_deg <= 90:
        raise ValueError('Expected a positive opening interval within roll')
    progress = np.linspace(0., 90., 19)
    q3 = initial+(finish-initial)*_ramp(progress, 0., opening_deg)
    load = support+(pressure-support)*np.cos(np.deg2rad(progress))
    poses = [tilted(d, q, f, t-90.) for t, q, f in zip(progress, q3, load, strict=True)]
    return progress, np.array([p['q_command_deg'] for p in poses]), max(p['axial_and_planar_mu'] for p in poses)


def lift(d, q, xy, *, reserve=True, pressure=9., finish=-5., support=.15, opening_deg=65.,
         start=780, duration=235, extension=128):
    """Follow the moving force balance after an upright, finite-face grasp.

    The initial upright contact need not lie on the ideal two-corner seat.
    Bridge its command residual over the first 40 degrees. The slide moves
    only after the matched closure above, supplying forward travel before
    the load has appreciable support from gravity in the bending plane.
    """
    stroke = float(np.clip(pregrip(d, -25., 8.)['linear_reference_solver_y_mm']-xy[1], 0., 60.)) if reserve else 0.
    if start < 765 or duration < 180 or max(duration, extension)+start > 1400 or extension <= 0:
        raise ValueError('Allow closure, roll and five seconds of hold')
    first = tangent(d, tuple(q), tuple(xy), stroke, 0.)
    loaded = tangent(d, tuple(q), tuple(xy), stroke, pressure)
    path = approach(first, loaded)
    # Use the same physical model knots over all nearby nominal positions.
    # Round only the reference branch, then restore the exact initial angles.
    q0 = loaded['q_command_deg']
    branch = float(np.clip(5.*round(q0[0]/5.), -40., -15.))
    points, bends, _ = continuation(d, branch, finish, pressure, support, opening_deg)
    residual = np.subtract(q0, bends[0])
    bends = bends+(1.-_ramp(points, 0., 40.))[:, None]*residual
    ticks = TICKS[start:]
    progress = 90.*_ramp(ticks, start, start+duration)
    path[start:,0] = -stroke/1000.*(1.-_ramp(ticks, start, start+extension))
    path[start:,1] = np.deg2rad(progress-90.)
    for i in range(2):
        path[start:,2+i] = np.deg2rad(np.interp(progress, points, bends[:,i]))/5.
    return validate(path)


def study(d, a, b, k, w, q, sol):
    """A matched slide comparison with changes of pressure, timing or pace."""
    out = {}
    for mode in ['direct', 'reserve']:
        for name, cfg in [('nominal', {}), ('gentle', dict(pressure=5., start=800)),
                          ('early', dict(opening_deg=45.)), ('slow', dict(duration=315))]:
            key = f'tilt_{mode}_{name}'
            try:
                out[key] = lift(d, q, sol['xy_mm'], reserve=mode == 'reserve', **cfg)
            except ValueError as exc:
                out[key] = str(exc)
    return out
