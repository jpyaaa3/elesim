"""Development control for a slow upright transfer toward chart point 45.

Begin at the nominal XY, close with the tangent model, then move along a
line in XY with an optional lateral bow. Preserve the actual episode's
initial placement. At the target apply the D225 generation-one candidate
85 policy with a variable amount of opening before the catch.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .blend import TICKS, validate
from .extension_transfer import _ramp
from .reuse import digest, write_batch
from .wide_lift_acquire import approach, tangent
from .wide_residual import NAMES, command


PANEL = (1, 5, 9, 14, 21, 25, 32, 37, 42, 45)
PARENT = 'ce1-225'
PARENT_SHA = 'caeef3ae4c3adf48a5df972a669e2b18b9b336133ca0a50db24f346a018957cf'
PARENT_RESULT = 'bcccb00cc641978916da327ac9560a6070de5d68ccd627e1a27493d97c41010e'
CANDIDATE = 85
PARAMS = np.array([-9.21269, 13.95151, 13., 86.97201, 139.92925, -5.899, 11.52384,
                   12.862, 200.71178, -3., .53856, -7.94065, -9.43109, .51013])


def transfer(d, q, xy, q_target, xy_target, *, pressure, duration, bow, opening):
    """Use only chart geometry and fixed offline coefficients during transfer."""
    if not 0 <= opening <= 1 or not 100 <= duration <= 220 or not 0 <= bow <= 5:
        raise ValueError('Outside upright transfer study')
    stroke = float(PARAMS[7])
    first = tangent(d, tuple(q), tuple(xy), stroke, 0.)

    def pose(p):
        seed = (1.-p)*np.asarray(q)+p*np.asarray(q_target)
        position = (1.-p)*np.asarray(xy)+p*np.asarray(xy_target)
        position[0] -= 4.*p*(1.-p)*bow
        return tangent(d, tuple(seed), tuple(position), stroke, pressure)

    grid, states = [], []
    for p in np.linspace(0., 1., 17):
        try:
            state = pose(p)
        except ValueError:
            # The nearest-feature model is discontinuous at the switch
            # between the claw and base. Interpolate across this switch
            # only if nearby solutions exist on the two different faces.
            if not .01 < p < .99:
                raise
            pair = [pose(p-.01), pose(p+.01)]
            if pair[0]['distal'] == pair[1]['distal']:
                raise
            grid.extend([p-.01, p+.01])
            states.extend(pair)
        else:
            grid.append(p)
            states.append(state)
    path = approach(first, states[0])
    progress = _ramp(TICKS, 765, 765+duration)
    for j in (0, 1):
        bend = np.interp(progress[765:], grid, [s['q_command_deg'][j] for s in states])
        path[765:, 2+j] = np.deg2rad(bend)/5.

    # At tick 643 the original command still has a stationary slide and
    # an upright arm. By 675 both commanded bends are past the closure.
    # Opening = 0 retains closure, 1 reproduces the full original gap.
    catch = command(d, q_target, xy_target, PARAMS)
    join = 765+duration+35
    end = path[join, 2:].copy()
    cap = end+opening*(catch[643, 2:]-end)
    path[:, 2:] += _ramp(TICKS, join-35, join)[:, None]*(cap-end)
    path[join:] = catch[643:643+len(path)-join]
    path[join:join+32, 2:] = np.minimum(path[join:join+32, 2:], cap)
    return validate(path)


def variants(d, row, target):
    q, xy = row['q_deg'], row['solutions'][0]['xy_mm']
    reference = target['q_deg'], target['solutions'][0]['xy_mm']
    yield 'original85', command(d, q, xy, PARAMS)
    for force in (3., 7.):
        for duration in (125, 200):
            for bow in (0., 3.):
                for opening in (0., .35, 1.):
                    label = f'lerp_{force:g}_{duration}_{bow:g}_{opening:g}'
                    try:
                        yield label, transfer(d, q, xy, *reference, pressure=force, duration=duration,
                                              bow=bow, opening=opening)
                    except ValueError as exc:
                        yield label, str(exc)


def prepare(root, d):
    source = root/'in'/f'{PARENT}.json'
    data = json.loads(source.read_text())
    if (digest(source) != PARENT_SHA or digest(root/'out'/source.name) != PARENT_RESULT
            or digest(source.with_suffix('.npz')) != data['input_sha256']
            or list(NAMES) != data['names'] or PARAMS.tolist() != data['params'][CANDIDATE]):
        raise ValueError('CE1 source changed')
    chart = root/'geometry'/f'lattice-{d:g}.json'
    grid = {p['point']: p for p in json.loads(chart.read_text())['lattice']}
    rows, paths = [], []
    for point in PANEL:
        pt = grid[point]
        for name, path in variants(d, pt, grid[45]):
            row = dict(pt['solutions'][0], point=point, rank=0, weights=pt['weights'],
                       q_deg=pt['q_deg'], diameter_mm=d, split='development', method=name)
            if isinstance(path, str):
                row['unsupported'] = path
            else:
                row['lane'] = len(paths)
                paths.append(path)
            rows.append(row)
    provenance = dict(key=PARENT, index_sha256=PARENT_SHA, result_sha256=PARENT_RESULT,
                      input_sha256=data['input_sha256'], candidate=CANDIDATE,
                      names=NAMES, params=PARAMS.tolist(), seed=data['seed'], prior=data['prior'])
    write_batch(root/'in', f'lerp-{d:g}', d, rows, paths, chart_sha256=digest(chart),
                source_sha256=digest(Path(__file__)), parent=provenance, target_point=45)
    print(d, len(paths), len(rows))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('diameters', type=int, nargs='+')
    args = parser.parse_args()
    for diameter in args.diameters:
        prepare(args.root, diameter)
