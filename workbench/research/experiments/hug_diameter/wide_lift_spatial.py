"""Static support of an axially offset cylinder at a frozen raised pose.

Use the two adjacent lower corners and two upper claw contact lines.
For a cylinder with its axis on Y, the point at either end of each lower
line has the same inward normal. Six point reactions can thus represent
both vertical support and an axial couple. This diagnostic permits any
force distribution within the chosen friction cones. It does not require
that joint torques, compliance or an actual catch realize that distribution.
"""
from argparse import ArgumentParser
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .reuse import digest
from .roll_clearance import URDF
from .wide_lift_seat import saddle


WEIGHT = .3*9.81


@lru_cache(maxsize=128)
def model(d, q3, claw_y):
    """Return point and wrench matrices in mm and N, in the roll frame."""
    # The reference fixes the geometry only. Discard the planar force
    # distribution before solving for nonnegative spatial reactions.
    ref = saddle(d, q3, .15)
    if ref['jaw_span_mm'] < 79.:
        raise ValueError('Contact does not reach the claw')
    magnitude = np.r_[ref['proximal_N'], ref['distal_N']]
    if min(abs(magnitude)) < 1e-8:
        raise ValueError('Cannot recover reference normals')
    direction = np.array(ref['forces_N'])/magnitude[:, None]
    normal = np.repeat(np.column_stack((direction[:, 0], np.zeros(3), direction[:, 1])), 2, axis=0)
    tangent = normal[:, [2, 1, 0]]*[-1., 1., 1.]
    frame = np.stack((normal, tangent, np.tile([0., 1., 0.], (6, 1))), axis=1)
    point = -normal*d/2.
    point[:, 1] = [-44., 44., -44., 44., *claw_y]
    # Moments about the point with the same XZ as the center but Y = 0.
    # Static equilibrium requires M_x = center_y * weight.
    force = frame.reshape(18, 3).T
    moment = np.cross(point[:, None, :], frame).reshape(18, 3).T
    return point, frame, force, moment


def capacity(d, q3, *, load=None, y_mm=None, claw_y=(-46., 22.), sides=32, outer=False):
    """Minimize center Y at fixed pressure or required pressure at fixed Y."""
    if (load is None) == (y_mm is None) or sides < 4 or (load is not None and load <= 0.):
        raise ValueError('Provide one positive load or one axial offset')
    point, frame, force, moment = model(d, q3, tuple(claw_y))
    # The circle in (circumferential, axial) shear coordinates lies
    # between inscribed and circumscribed regular polygons.
    angle = np.arange(sides)*2.*np.pi/sides
    limit = .5 if outer else .5*np.cos(np.pi/sides)
    facets = np.column_stack((np.full(sides, -limit), np.cos(angle), np.sin(angle)))
    jaw = np.r_[np.zeros(12), 1., 0., 0., 1., 0., 0.]
    eccentricity = moment[0]/WEIGHT
    objective, constraint = (eccentricity, jaw) if load is not None else (jaw, eccentricity)
    eq = np.vstack((force, moment[1:], constraint))
    rhs = [0., 0., WEIGHT, 0., 0., load if load is not None else y_mm]
    result = linprog(objective, A_eq=eq, b_eq=rhs, A_ub=np.kron(np.eye(6), facets),
                     b_ub=np.zeros(6*sides), bounds=[(0., None), (None, None), (None, None)]*6,
                     method='highs')
    if not result.success:
        raise ValueError(result.message)
    coeffs = result.x.reshape(6, 3)
    reactions = np.einsum('ij,ijk->ik', coeffs, frame)
    return dict(y_mm=float(eccentricity @ result.x), distal_N=float(jaw @ result.x),
                points_mm=point.tolist(), reactions_N=reactions.tolist(),
                normal_and_shear_N=coeffs.tolist())


def run(output):
    if output.exists():
        raise FileExistsError(output)
    rows = []
    for d in [175, 185, 200, 215, 225]:
        for q3 in [-5., -8., -11.]:
            reference = saddle(d, q3, .15)
            row = dict(diameter_mm=d, q3_deg=q3, q4_deg=reference['q_command_deg'][1])
            for kind, outer in [('inscribed', False), ('circumscribed', True)]:
                row[kind] = dict(offsets=[capacity(d, q3, load=f, outer=outer)
                                          for f in (.15, .3, .5, .8, 1., 2., 3.)],
                                 loads=[capacity(d, q3, y_mm=y, outer=outer) for y in (-40., -62.)])
            rows.append(row)
    src = Path(__file__)
    data = dict(rows=rows, model_sha256=digest(URDF), source_sha256=digest(src),
                saddle_sha256=digest(src.with_name('wide_lift_seat.py')),
                sides=32, friction=.5, claw_y_mm=[-46., 22.])
    with output.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    run(**vars(p.parse_args()))
