"""Development-only D100 command transfer for larger cylinders.

Preserve Home, extension, approach timing and the roll trajectory through lift.
Limit negative roll while unfolding the distal segment to clear the camera.
Shift the D100 common lifting bend by a fixed slope and use the local tight
contact boundary for a bounded test of the remaining distal preload.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import geometry as g
from .blend import validate
from .reuse import d100, digest, write_batch
from .transfer import transfer


DEVELOPMENT = (165, 185, 200)
SLOPES = (.50, .58, .65, .72)
PRELOADS = (0., .20, .40, .65)
RELEASE_Q4_DEG = 90.


def approach(path):
    """Stay at nonnegative roll until q4 first unfolds through +90 degrees.

    On the middle D100 anchor, negative roll during early unfolding swings
    the camera toward the object. Release the unilateral limit at the physical
    roll slew rate. The maximum of two rate-limited paths has the same bound.
    """
    crossing = np.flatnonzero(path[:, 3] <= np.deg2rad(RELEASE_Q4_DEG) / 5)
    if not len(crossing):
        raise ValueError('Missing distal opening event')
    floor = -g.MANIFEST['max_step'][1] * np.maximum(0, np.arange(len(path)) - crossing[0])
    result = path.copy()
    result[:, 1] = np.maximum(path[:, 1], floor)
    return validate(result)


def family(diameter, kernel, originals):
    """Return candidate limits in total degrees, retaining unsupported settings.

    The preload is the command beyond the unloaded static contact boundary.
    The endpoint command itself need not be a valid unloaded geometry. Only
    physical replay can evaluate the compliant squeeze and housing clearance.
    """
    if diameter not in DEVELOPMENT:
        raise ValueError('Expected a development diameter')
    q3, q4 = np.median(np.rad2deg(originals[:, -1, 2:]) * 5, axis=0)
    lower, _ = g._bands(np.array([q3]), 100., kernel)
    reserve = float(lower[0] - q4)
    if reserve <= 0:
        raise ValueError('D100 has no positive distal preload')
    settings = {}
    for slope in SLOPES:
        target = float(q3 + slope * (diameter - 100.))
        try:
            lo, hi = g._bands(np.array([target]), diameter, kernel)
            support = dict(q4_interval_deg=[float(lo[0]), float(hi[0])])
        except ValueError as exc:
            support = dict(unsupported=str(exc))
        for preload in PRELOADS:
            method = f'upper-{round(100*slope):02}-{round(100*preload):02}'
            config = dict(slope_deg_per_mm=slope, preload_fraction=preload,
                          reference_preload_deg=reserve, q3_floor_deg=target, **support)
            if 'unsupported' not in config:
                config['q4_floor_deg'] = config['q4_interval_deg'][0] - preload * reserve
                if config['q4_floor_deg'] < -180:
                    config['unsupported'] = 'outside_distal_command_limits'
            settings[method] = config
    return settings


def _batch(grid, diameter, settings, originals):
    rows, commands = [], []
    for point in grid:
        source = np.tensordot(point['weights'], originals, axes=1)
        opened = approach(source)
        for method, cfg in settings.items():
            reason = cfg.get('unsupported')
            if not point['solutions']:
                reason = 'no_contact_solution'
            if not reason:
                try:
                    path = transfer(opened, cfg['q3_floor_deg'], cfg['q4_floor_deg'])
                except ValueError as exc:
                    reason = str(exc)
            for rank, contact in enumerate(point['solutions'] or [{}]):
                row = dict(contact, method=method, split='development', diameter_mm=diameter,
                           point=point['point'], weights=point['weights'], rank=rank, q_deg=point['q_deg'])
                if reason:
                    row['unsupported'] = reason
                else:
                    row['lane'] = len(commands)
                    commands.append(path)
                rows.append(row)
    if len(commands) > 480:
        raise ValueError('Development budget exceeded, no roots may be silently dropped')
    return rows, commands


def prepare(root, chart, output, diameters=DEVELOPMENT):
    if (not diameters or any(d not in DEVELOPMENT for d in diameters)
            or len(set(diameters)) != len(diameters)):
        raise ValueError('Require distinct development diameters')
    kernel = g.load_kernel(root / 'geometry/kernel.js')
    originals = d100()
    for d in diameters:
        file = chart / f'lattice-{d:g}.json'
        spec = json.loads(file.read_text())
        if d != spec['diameter_mm']:
            raise ValueError('Chart diameter mismatch')
        grid = g.lattice(spec['vertices'], divisions=6)
        groups = g.forward_many([point['q_deg'] for point in grid], d, kernel=kernel)
        for point, hits in zip(grid, groups, strict=True):
            point['solutions'] = hits
        settings = family(d, kernel, originals)
        rows, commands = _batch(grid, d, settings, originals)
        key = f'upper-{d:g}'
        write_batch(output, key, d, rows, commands, schema='hug-diameter-upper-v1',
                    kind='D100 analytical transfer', split='development', divisions=6,
                    release_q4_deg=RELEASE_Q4_DEG, methods=settings,
                    kernel_sha256=sha256(kernel.encode()).hexdigest(), chart_sha256=digest(file),
                    anchors_sha256=g.MANIFEST['files']['anchors.npz'],
                    source_sha256={name: digest(Path(__file__).with_name(name))
                                   for name in ('upper.py', 'transfer.py', 'blend.py', 'geometry.py', 'geometry.js')})
        print(key, len(commands), '/', len(rows), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'chart', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('diameters', type=int, choices=DEVELOPMENT, nargs='+')
    prepare(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
