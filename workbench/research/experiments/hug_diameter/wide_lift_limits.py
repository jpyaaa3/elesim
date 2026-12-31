"""Local force interval at the raised two-corner seat.

This is a static diagnostic, not an empirical command tolerance. Positive
normal forces maintain the presumed contact set. A support reaching zero
signals a change of mode. Other supports, friction, joint damping and
object motion can all change the feasible range in a real replay.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .physics import projected_gap
from .reuse import digest
from .roll_clearance import Assembly, URDF
from .wide_lift_seat import saddle
from .wide_lift_wrap import pregrip


def limits(d, q3):
    """First observed loss of one unilateral reaction on the local branch."""
    def minimum(load):
        return min(saddle(d, q3, load)['proximal_N'])

    low = .0001
    high = brentq(minimum, low, 4.95)
    loads = np.linspace(low, high, 9)
    samples = [saddle(d, q3, f) for f in loads]
    force = np.array([s['proximal_N'] for s in samples])
    q4 = np.array([s['q_command_deg'][1] for s in samples])
    if force.min() < -1e-6 or np.max(np.diff(q4)) >= 0:
        raise ValueError('Nonmonotone local branch, inspect before reporting')
    return dict(diameter_mm=d, q3_deg=q3, q4_deg=[float(q4[-1]), float(q4[0])],
                width_deg=float(np.ptp(q4)), load_N=[low, high], middle=samples[4])


def gaps(assembly, d, state):
    """Evaluate the actual convex link shapes at ten solved hinge angles."""
    p = state['nodes_rad']
    pose = dict(j_wedge_node0=p[0], **{f'j_node{i}_node{i+1}': p[i+1] for i in range(9)})
    center = np.array([state['center_xz_mm']])
    arm = {k: float(projected_gap(center, assembly.vertices(v, pose)[:, [0, 2]], d/2)[0])
           for k, v in assembly.moving.items()}
    static = assembly.static_gaps(center, d/2)
    closest = min(static, key=lambda k: static[k][0])
    return dict(arm_mm=arm, fixed_swept_lower_bound_mm=float(static[closest][0]),
                fixed_nearest_bound=closest)


def run(output):
    if output.exists():
        raise FileExistsError(output)
    assembly = Assembly()
    rows = []
    for d in range(175, 251, 5):
        wrap = pregrip(d, -25., 8.)
        seats = []
        for q3 in [-12., -10., -7.5, -5., -3.]:
            data = limits(d, q3)
            seats.append(dict(data, middle_gaps=gaps(assembly, d, data['middle'])))
        rows.append(dict(diameter_mm=d, pregrip=wrap, pregrip_gaps=gaps(assembly, d, wrap), seats=seats))
    files = [Path(__file__).with_name(f'wide_lift_{s}.py') for s in ('limits', 'seat', 'wrap', 'balance')]
    record = dict(schema='hug-wide-static-load-v1', model_sha256=digest(URDF),
                  source_sha256={f.name: digest(f) for f in files}, rows=rows)
    with output.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    run(**vars(parser.parse_args()))
