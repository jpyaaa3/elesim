"""Publish complete free-body D100 sweeps bound to the tested policy."""
import json
from pathlib import Path
import numpy as np
from elesim_pilot.reconstruction.hug import HugModel
from .data import OUT, read
from .risk import radii
from ..mobile_manipulation.d100_grid import digest
from ..mobile_manipulation.d100_offsets import placements


def publish(root):
    model = HugModel(root)
    source = OUT / 'all'
    cases, commands = read(source)
    meta = model.meta
    meta['files'].pop('capture.json', None)
    if meta != json.loads((source/'cases.json').read_text())['policy']:
        raise ValueError('Sweep uses a different policy')
    with np.load(OUT/'capture.npz') as data:
        trials, xy = data['genesis'], data['xy']
    lanes, _ = placements(cases)
    np.testing.assert_allclose(xy.reshape(-1, 2), [r['actual_xy_mm'] for r in lanes], atol=1e-8, rtol=0)
    keep = np.flatnonzero(np.isin(trials, [0, 1]).all(axis=1) & (trials[:, 0] == 0))
    rows = []
    for i, lengths in zip(keep, radii(trials[keep] != 0), strict=True):
        row = cases[i]
        np.testing.assert_array_equal(model.commands(row).astype(np.float32), commands[i].astype(np.float32))
        if max(lengths) > 0:
            rows.append(dict(row, radii_mm=lengths.tolist()))
    solved = model.solve_many([r['xy_mm'] for r in rows])
    for row, result in zip(rows, solved, strict=True):
        if result is None or (row['feature'], row['root']) != (result['feature'], result['root']):
            raise ValueError('Nominal contact branch mismatch')
        np.testing.assert_allclose(row['weights'], result['weights'], atol=1e-8, rtol=0)
    dest = root/'capture.json'
    dest.write_text('[\n'+',\n'.join(json.dumps(r, separators=(',', ':')) for r in rows)+'\n]\n')
    meta['files'][dest.name] = digest(dest)
    (root/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(len(rows), 'policies')


if __name__ == '__main__':
    publish(Path('payload/data/policies/hug-d100'))
