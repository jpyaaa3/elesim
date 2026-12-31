"""Independent D100-only correction on the existing 105–150 mm study charts.

No second bank, replay history or result-based selection enters the generator.
Each point retains the full set of candidate labels. Identical command arrays
at that one position share one lane. Different positions never share a lane.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import geometry as g
from .blend import TICKS, validate
from .library import command_hash
from .reuse import d100, write_batch
from .transfer import limits, transfer
from .wide_geometry import digest, read


LEAD = 'guard_hold'
METHODS = ('relief', 'guard', 'guard_roll', 'guard_bend', LEAD, 'guard_early',
           'clear_hold')


def opening(path, angle_deg=1.):
    """Keep the camera clear while q4 unfolds from +170° through +90°."""
    tick = int(np.flatnonzero(path[:,3] <= np.deg2rad(90.)/5.)[0])
    slew = min(g.MANIFEST['max_step'][1],
               g.MANIFEST['required_physics']['command_slew_per_s'][1]*g.MANIFEST['dt_s'])
    target = np.deg2rad(angle_deg)
    # Gentle rise over 0.30 s. After the crossing release the lower
    # bound at the original allowed rate until the source path dominates.
    bound = target*np.minimum(TICKS/30., 1.) - slew*np.maximum(TICKS-tick, 0.)
    out = path.copy()
    out[:,1] = np.maximum(path[:,1], bound)
    return validate(out)


def hold(path, tick=1040, axes=(1,2)):
    """Stop gradual roll or proximal drift after the commanded lift."""
    out = path.copy()
    out[tick:, list(axes)] = path[tick, list(axes)]
    return validate(out)


def candidates(source, floors):
    """All seven hypotheses retain relief's distal preload and linear motion."""
    baseline = transfer(source, *floors)
    guarded = opening(baseline)
    return dict(relief=baseline, guard=guarded,
                guard_roll=hold(guarded, axes=(1,)), guard_bend=hold(guarded, axes=(2,)),
                guard_hold=hold(guarded), guard_early=hold(guarded, 990),
                clear_hold=hold(opening(baseline, 3.)))


def panel(d, kernel, grid):
    if not 105 <= d <= 150 or [r['point'] for r in grid] != list(range(1,46)):
        raise ValueError('Expected the full 45-point D105–150 chart')
    if len({tuple(pt['solutions'][0]['xy_mm']) for pt in grid if pt['solutions']}) != 45:
        raise ValueError('Each position needs a distinct nominal contact')
    anchors = d100()
    floors = limits(d, .25, 1., kernel)
    rows, commands = [], []
    for pt in grid:
        w = np.asarray(pt['weights'], dtype=float)
        if w.shape != (3,) or w.min() < 0 or not abs(w.sum()-1.) < 1e-10:
            raise ValueError('Expected convex D100 weights')
        source = np.tensordot(w, anchors, axes=1)
        paths = candidates(source, floors)
        seen = {}
        for name in METHODS:
            path = paths[name]
            sha = command_hash(path)
            if sha in seen:
                seen[sha]['aliases'].append(name)
                continue
            contact = pt['solutions'][0]
            row = dict(contact, point=pt['point'], rank=0, q_deg=pt['q_deg'], weights=w.tolist(),
                       method=name, aliases=[name], family='three', diameter_mm=d,
                       estimated_diameter_mm=d, measured_xy_mm=contact['xy_mm'], radius=0, direction=0,
                       split='development', commands_sha256=sha, lane=len(commands))
            seen[sha] = row
            rows.append(row)
            commands.append(path)
    return rows, commands, floors


def prepare(prior, root, d):
    chart = root/'geometry'/f'lattice-{d:g}.json'
    spec = read(chart)
    kernel_path = prior/'geometry/kernel.js'
    if spec['diameter_mm'] != d:
        raise ValueError('Chart diameter mismatch')
    rows, commands, floors = panel(d, g.load_kernel(kernel_path), spec['lattice'])
    key = f'three-{d:g}'
    write_batch(root/'in', key, d, rows, commands, design='wide-three-v1', methods=METHODS,
                primary_method=LEAD, q3_q4_floors_deg=floors, chart_sha256=digest(chart),
                kernel_sha256=digest(kernel_path), anchors_sha256=g.MANIFEST['files']['anchors.npz'],
                generator_sha256=digest(Path(__file__)), policy_diameters_mm=[100])
    print(key, len(commands), 'lanes,', len(METHODS)*45, 'method views', flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('prior', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('diameters', type=float, nargs='+')
    args = parser.parse_args(argv)
    for d in args.diameters:
        prepare(args.prior, args.root, d)


if __name__ == '__main__':
    main()
