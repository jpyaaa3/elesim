"""Paired diagnostic: keep the D100 approach and adjust only the last q4 squeeze."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from . import geometry
from .reuse import d100, digest, write_batch


def closure_limit(diameter, *, kernel, fraction=1.0):
    """Translate the saturating D100 finish by the change of the tight q4 boundary.

    Estimate the *common lifting posture* q3 from the three D100 paths after roll
    returns to zero. This is deliberately distinct from the nominal contact q3.
    This rule uses no target rollouts or measured diameter-specific successes.
    """
    paths = d100()
    ref = np.median(np.rad2deg(paths[:, -1, 2]) * 5)
    limit = np.median(np.rad2deg(paths[:, -1, 3]) * 5)
    start, _ = geometry._bands(np.array([ref]), 100., kernel)
    end, _ = geometry._bands(np.array([ref]), diameter, kernel)
    return float(np.clip(limit + fraction * (end[0] - start[0]), -180., 0.))


def capped(path, limit):
    """Clamping one joint preserves Home, timing and the original speed bound."""
    out = path.copy()
    out[:, 3] = np.maximum(out[:, 3], np.deg2rad(limit)/5.)
    return out


def prepare(root, diameter):
    name = f'reuse-{diameter}'
    prefix = root/'reuse'
    kernel = geometry.load_kernel(root/'geometry/kernel.js')
    spec = json.loads((prefix/f'{name}.json').read_text())
    batch = prefix/f'{name}.npz'
    if spec['input_sha256'] != digest(batch):
        raise ValueError('Phase A input changed')
    with np.load(batch, allow_pickle=False) as z:
        original = z['commands']
    index = [r for r in spec['rows'] if r['method'] == 'fixed_xy' and 'lane' in r]
    rows, commands = [], []
    limit = closure_limit(diameter, kernel=kernel)
    for method in ('D100', 'cap'):
        for row in index:
            raw = original[row['lane']]
            cmd = raw if method == 'D100' else capped(raw, limit)
            change = np.flatnonzero(cmd[:, 3] != raw[:, 3])
            rows.append(dict(row, method=method, lane=len(commands), cap_q4_deg=limit if method=='cap' else None,
                             first_change_tick=int(change[0]) if len(change) else None))
            commands.append(cmd)
    print(diameter, len(index), 'paired, q4 stop at', round(limit, 3), 'degrees')
    write_batch(root/'closure', f'closure-{diameter}', diameter, rows, commands, phase='A-control',
                reference_sha256=spec['input_sha256'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    args = parser.parse_args()
    for d in (125, 150):
        prepare(args.study, d)
