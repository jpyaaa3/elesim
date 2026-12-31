"""Matched zero-error free-body checks. Reuse the actual deployed standing controller."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .library import read
from .reuse import digest,write_batch


def prepare(root,diameters):
    for d in diameters:
        index=root/'tolerance'/f'tol-{d:g}.json'
        meta=read(index)
        rows=[row for row in meta['rows'] if row['estimated_diameter_mm']==d and
              row['radius_mm']==0 and 'lane' in row]
        if len(rows)!=45 or digest(index.with_suffix('.npz'))!=meta['input_sha256']:
            raise ValueError('Need the original 45 undisturbed commands')
        with np.load(index.with_suffix('.npz'),allow_pickle=False) as f:
            paths=f['commands'][[r['lane'] for r in rows]]
        unpack=[dict(r,reference_lane=r['lane'],lane=i) for i,r in enumerate(rows)]
        write_batch(root/'stance',f'stance-{d:g}',d,unpack,paths,source_sha256=digest(index))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    args=p.parse_args()
    prepare(args.root,[125,110,140])
