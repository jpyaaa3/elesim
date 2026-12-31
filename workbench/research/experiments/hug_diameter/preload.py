"""Causal hold study. Change one terminal bend at a time, after lifting starts."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .blend import adjust, stabilize, validate
from .library import read
from .reuse import digest, write_batch


def prepare(root, diameter, *, strength=False):
    index = root/'corrected'/f'corrected-{diameter:g}.json'
    spec = read(index)
    if spec['input_sha256']!=digest(index.with_suffix('.npz')):
        raise ValueError('Altered contact batch')
    rows,commands=[],[]
    with np.load(index.with_suffix('.npz'),allow_pickle=False) as f:
        data=f['commands']
    for row in spec['rows']:
        if row['method']!='square' or row['rank']!=0:
            continue
        path=data[row['lane']]
        info=row['provenance']
        args=info['phase_knots'],info['alpha']
        variants={'square':path,'quiet':validate(stabilize(path,*args,axes=(1,2,3)))}
        for axis in (3,4):
            for deg in (-3.,-1.,1.,3.):
                variants[f'q{axis}_{deg:+g}']=adjust(path,*args,**{f'q{axis}':deg})
        if strength:
            variants = {f'q3_{deg:+g}': adjust(path,*args,q3=deg) for deg in (-4.,-6.,-8.,-10.,6.)}
        for label,cmd in variants.items():
            rows.append(dict(row,split='diagnostic',method=label,lane=len(commands),source_lane=row['lane']))
            commands.append(cmd)
    key='strength' if strength else 'preload'
    write_batch(root/key,f'{key}-{diameter:g}',diameter,rows,commands,
                source_sha256=digest(index),code_sha256=digest(Path(__file__)),split='diagnostic')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('diameter',type=float)
    parser.add_argument('--strength', action='store_true')
    prepare(**vars(parser.parse_args()))
