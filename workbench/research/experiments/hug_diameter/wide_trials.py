"""Prepare development experiments on the original 45 points of a wide chart."""
import argparse
from pathlib import Path
import numpy as np

from . import geometry as g
from .blend import validate
from .library import read, read_bank
from .reuse import d100, write_batch, digest


class Sources:
    def __init__(self, prior):
        self.kernel = g.load_kernel(prior/'geometry/kernel.js')
        bank = prior/'bank'
        self.banks = [read_bank(bank/a['name'], a['sha256']) for a in read(bank/'banks.json')['banks']]
        if [a['diameter_mm'] for a in self.banks] != [100,150]:
            raise ValueError('Unexpected prior diameter banks')
        self.lower = d100()
        self.upper = self.banks[-1]['paths']

    def commands(self, weights):
        return tuple(np.tensordot(weights, paths, axes=1) for paths in (self.lower, self.upper))


def generate(sources, root, d, tag, factory, points=None):
    chart = root/'geometry'/f'lattice-{d:g}.json'
    grid = read(chart)
    rows, commands = [], []
    for pt in grid['lattice']:
        if points and pt['point'] not in points:
            continue
        sol = pt['solutions'][0]
        w = np.asarray(pt['weights'])
        a,b = sources.commands(w)
        for name, result in factory(d,a,b,sources.kernel,w,pt['q_deg'],sol).items():
            row = dict(sol,point=pt['point'],rank=0,weights=w.tolist(),q_deg=pt['q_deg'],
                       diameter_mm=d,split='development',method=name)
            if isinstance(result,str):
                row['unsupported']=result
            else:
                row['lane']=len(commands)
                commands.append(validate(result))
            rows.append(row)
    key = f'{tag}-{d:g}'
    write_batch(root/'in', key, d, rows, commands, chart_sha256=digest(chart))
    print(key,len(commands),len(rows),flush=True)


def controls(d,a,b,k,w,q,sol):
    if d<100:
        from .wide_small import candidates
        return dict(d100=a,**candidates(d,a,k,w))
    from .wide_lift import candidates
    return dict(d100=a,d150=b,**candidates(d,b,k,w,q))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prior',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('tag')
    p.add_argument('diameters',nargs='+',type=float)
    args=p.parse_args()
    src=Sources(args.prior)
    for d in args.diameters:
        generate(src,args.output,d,args.tag,controls)
