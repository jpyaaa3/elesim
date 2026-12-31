"""Paired, holdout-blind preselection. Never open a final evaluation here."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .go2_compound_score import score,write_table


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def initial(file, material=True):
    with np.load(file) as a:
        return np.r_[a['rows'][0,:56],a['arm0'],a['stand'],a['mu'] if material else []]


def evaluate(root, seeds):
    root=Path(root)
    results=root/'results'
    nominal=[]
    for prefix in ('base-A','ref-B','c4-C','c4-D0'):
        for key in ('WQ','WE','SQ','SE','AQ','AE','DQ','DE'):
            f=results/f'{prefix}-{key}.npz'
            b=results/f'ref-B-{key}.npz'
            if not np.array_equal(initial(f,False),initial(b,False)):
                raise ValueError(f'unmatched nominal trial {f}')
            if prefix=='c4-C':
                with np.load(f) as c,np.load(b) as orig:
                    for column,n in (('rows',351),('write',350)):
                        if not np.array_equal(c[column][:n],orig[column][:n]):
                            raise ValueError(f'B vs C movement changed {f}')
            nominal.append(score(f))
    write_table(root/'nominal.csv',nominal)
    modes=['C','D0']+[f'D1v{s}' for s in seeds]
    plans=json.loads((root/'src/selA.json').read_text())+json.loads((root/'src/selB.json').read_text())
    plans={c['name']:c for c in plans}
    by_mode={}
    rows=[]
    selected=None
    for mode in modes:
        metrics=[]
        for phase in ('S1','S2'):
            for key in ('WQ','SE','WE','SQ','AQ','AE','DQ','DE'):
                name=f'{phase}-{mode}-{key}'
                f=results/f'{name}.npz'
                c=score(f,plans[name])
                baseline=results/f'{phase}-C-{key}.npz'
                if not np.array_equal(initial(f),initial(baseline)):
                    raise ValueError(f'selection mismatch {name}')
                if not c['audited']:
                    raise ValueError(f'missing audit {name}')
                c.update(variant=mode,condition=f'{phase}-{key}')
                metrics.append(c)
        rows.extend(metrics)
        worst=max(max(abs(x-100.) for x in [r['rx'],r['ry'],r['rw']] if np.isfinite(x))
                  if np.isfinite(r['rw']) else float('inf') for r in metrics)
        success={r['condition'] for r in metrics if r['physical']}
        rank=(sum(bool(r['fault']) for r in metrics),-sum(r['home'] for r in metrics),
              -len(success),worst,4 if mode.startswith('D1') else 0,np.median([r['p95'] for r in metrics]))
        dropped=set(by_mode[selected]['success'])-success if selected else set()
        by_mode[mode]=dict(rank=list(rank),success=sorted(success),lost=sorted(dropped),
                           independent=sum(r['independent'] for r in metrics),
                           strict=sum(r['strict'] for r in metrics),solver_free=sum(r['solo'] for r in metrics))
        if not selected or (not dropped and rank<tuple(by_mode[selected]['rank'])):
            selected=mode
    write_table(root/'selection.csv',rows)
    picked='D1' if selected.startswith('D1') else selected
    decision=dict(candidate=picked,selected=selected,options=by_mode,
                 finish=digest(root/'src/go2_compound_finish.py'),denominator=16,
                 checkpoint=f'/out/train{selected[-2:]}/v04/policy.pt' if picked=='D1' else None)
    (root/'selection.json').write_text(json.dumps(decision,indent=2))
    return decision


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--static-only',action='store_true')
    args=parser.parse_args()
    print(evaluate(args.root,[] if args.static_only else [11,12]))
