"""Freeze paired nominal and extra-root replay batches without reading outcomes.

From a study root E, pass E, E/bank, E/chart-tight, an output directory,
diameters in mm and --split dev, test or blind. All methods receive the same
solver centres. Each row has either a replay lane or an exclusion reason.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import geometry, transfer
from .blend import METHODS as BLENDS, validate
from .library import Library, read
from .reuse import d100, digest, write_batch


METHODS = ('d100', 'nearest', 'same_q', 'chart', 'phase', 'relief')
SPLITS = ('dev', 'test', 'blind')
RELIEF = (.25, 1.)


def _frozen_grid(file, diameter, library):
    """Reject missing alternatives, changed root order and foreign charts."""
    record = read(file)
    lo, hi, vertices = library.bracket(diameter)
    if (record['diameter_mm'] != diameter or not np.array_equal(vertices, record['vertices'])
            or record['lattice'] != geometry.grid_solutions(vertices, diameter, kernel=library.kernel)):
        raise ValueError(f'Lattice differs from library and solver at D{diameter:g}')
    return record['lattice'], [lo['diameter_mm'], hi['diameter_mm']]


def _commands(method, point, diameter, library, originals, limits, rejected):
    # The release-only baselines must still use D100 when the local interpolation
    # interval starts above it. The D100 indices refer to the fixed correspondence.
    if method in ('d100', 'relief'):
        path = np.tensordot(point['weights'], originals, axes=1)
        info = dict(method=method, diameter_mm=100, weights=point['weights'],
                    refs=[r['case_id'] for r in geometry.MANIFEST['anchors']])
        if method == 'relief':
            if rejected:
                raise ValueError(rejected)
            path = transfer.transfer(path, *limits)
            info['limits'] = limits
        return validate(path), info
    return library.generate(point, diameter, method=method)


def _batch(grid, diameter, split, library, originals, methods=METHODS):
    try:
        limits, rejected = transfer.limits(diameter, *RELIEF, library.kernel), None
    except ValueError as exc:
        limits, rejected = None, str(exc)
    rows, commands = [], []
    for method in methods:
        for point in grid:
            # All branches at this q get the same open-loop path. Their centres
            # and physical replays stay distinct, including unsupported queries.
            path, info, reason = None, None, None
            if not point['solutions']:
                reason = 'no_contact_solution'
            else:
                try:
                    path, info = _commands(method, point, diameter, library, originals, limits, rejected)
                except ValueError as exc:
                    reason = str(exc)
            for rank, contact in enumerate(point['solutions'] or [{}]):
                row = dict(contact, diameter_mm=diameter, method=method, split=split,
                           point=point['point'], rank=rank, weights=point['weights'],
                           q_deg=point['q_deg'], geometric_validity=bool(contact))
                if reason:
                    row['unsupported'] = reason
                    if not contact:
                        row['failed_stage'] = point['failed_stage']
                else:
                    row.update(lane=len(commands), provenance=info)
                    commands.append(path)
                rows.append(row)
    return rows, commands


def prepare(root, library, chart, destination, diameters, *, split, methods=METHODS):
    """Pin bank, mapper, grid, methods and source files in each replay index."""
    ds = [float(d) for d in diameters]
    if (not methods or len(methods) != len(set(methods)) or
            set(methods) - set(BLENDS) - {'relief'}):
        raise ValueError('Choose distinct comparison methods')
    prefix = 'compare' if tuple(methods) == METHODS else 'corrected'
    keys = [f'{prefix}-{d:g}' for d in ds]
    if split not in SPLITS or not ds or not np.isfinite(ds).all() or len(set(keys)) != len(ds):
        raise ValueError('Require a named split and distinct finite diameters')
    root, library, chart, destination = map(Path, (root, library, chart, destination))
    for key in keys:
        for suffix in ('.json', '.npz'):
            target = destination / (key + suffix)
            if target.exists():
                raise FileExistsError(target)
    bank = Library(library, load_evidence=False)
    kernel = geometry.load_kernel(root / 'geometry/kernel.js')
    if bank.kernel != kernel:
        raise ValueError('Library and study preparation kernels differ')
    originals = d100()
    sources = ('comparisons.py', 'library.py', 'blend.py', 'geometry.py', 'geometry.js',
               'transfer.py', 'reuse.py')
    metadata = dict(schema='hug-diameter-comparisons-v1', split=split, divisions=8,
                    methods=list(methods), nearest_tie='lower', relief_parameters=list(RELIEF),
                    kernel_sha256=sha256(kernel.encode()).hexdigest(),
                    anchors_sha256=geometry.MANIFEST['files']['anchors.npz'],
                    library_sha256=digest(library / 'banks.json'),
                    banks=read(library / 'banks.json')['banks'],
                    source_sha256={name: digest(Path(__file__).with_name(name)) for name in sources})
    # Check every requested chart before writing the first batch.
    prepared = []
    for d, key in zip(ds, keys, strict=True):
        file = chart / f'lattice-{d:g}.json'
        grid, bracket = _frozen_grid(file, d, bank)
        prepared.append((key, d, grid, bracket, digest(file)))
    outputs = []
    for key, d, grid, bracket, grid_hash in prepared:
        rows, commands = _batch(grid, d, split, bank, originals, methods)
        exclusions = {m: dict(Counter(r['unsupported'] for r in rows
                                     if r['method'] == m and 'unsupported' in r)) for m in methods}
        write_batch(destination, key, d, rows, commands, **metadata, chart_sha256=grid_hash,
                    bracket_mm=bracket, rejections=exclusions)
        outputs.append(destination / (key + '.json'))
        print(key, split, len(commands), '/', len(rows), flush=True)
    return outputs


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    for name in ('root', 'library', 'chart', 'destination'):
        parser.add_argument(name, type=Path)
    parser.add_argument('diameters', type=float, nargs='+')
    parser.add_argument('--split', required=True, choices=SPLITS)
    parser.add_argument('--methods', nargs='+', default=METHODS)
    prepare(**vars(parser.parse_args(argv)))


if __name__ == '__main__':
    main()
