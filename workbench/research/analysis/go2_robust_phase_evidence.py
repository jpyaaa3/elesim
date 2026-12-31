"""Measure the training load phase before selecting a new brake sampling interval."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_outcome_refit import PREFIX
from ..experiments.go2_robust_context import FEATURES, head


def half_interval(loads):
    p = np.asarray(loads, dtype=float)
    require(p.ndim==2 and p.shape[1]==4 and len(p)>=150 and np.isfinite(p).all(),
            'incomplete walking loads')
    difference = p @ [1.,-1.,-1.,1.]
    corr = [np.corrcoef(difference[d:],difference[:-d])[0,1] for d in range(10,32)]
    require(np.isfinite(corr).all() and min(corr)<0, 'no opposing diagonal support')
    best = int(np.argmin(corr))
    return best+10, float(corr[best])


def evidence(root):
    folder = root/'xr01'
    prefix = read(checked_path(folder, 'checks/prefix-64.json', PREFIX['xr01']))
    output = []
    for pair in prefix['pairs']:
        if pair['channel'] != 3:
            continue
        row = pair['rows'][0]
        path = checked_path(folder, 'results/'+row['name']+'.npz', row['sha256'])
        with np.load(path, allow_pickle=False) as z:
            c = json.loads(str(z['case']))
            require(c['split']=='train' and c['key']==pair['key'] and c['n']==pair['release']
                    and c['robust']['explore']==3, 'unexpected population')
            opt, = [x for x in z['rl_options'] if x[1]==3 and x[4]==.5]
            f = opt[7:]
            ticks, r = half_interval(z['robust_feedback'][150:c['n'],12:16])
            output.append(dict(key=c['key'], slot=pair['slot'], sha=row['sha256'],
                               n=c['n'], half=ticks, correlation=r, head=head(3,f),
                               diagonal=float(f[FEATURES.index('diagonal')])))
    require(len(output)==16, 'missing brake training draws')
    return output


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    rows = evidence(root)
    (root/'checks/phase-evidence.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    for h in sorted({r['head'] for r in rows}):
        print(h,[(r['key'],r['half'],round(r['diagonal'],3)) for r in rows if r['head']==h])
