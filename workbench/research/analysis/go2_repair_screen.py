"""Compare complete two-friction cohorts, including losses. No held-out data here."""
from collections import defaultdict
from pathlib import Path
import argparse
import json
import numpy as np

from .go2_compound_audit import check_force, fingerprint, measured_stop
from .go2_compound_score import score
from .go2_compound_transitions import write_table
from ..experiments.go2_compound_matrix import selection
from ..experiments.go2_repair_training_plan import METHODS, SEEDS


def rank(rows, updates):
    if len(rows)!=16 or len({r['id'] for r in rows})!=16:
        raise ValueError('Expected 16 independent selection pairs')
    return (sum(bool(r['fault']) or r['first_tilt']!=-1 for r in rows),
            -sum(int(r['home']) for r in rows), -sum(int(r['strict']) for r in rows),
            max(r['error'] for r in rows),updates, max(r['p95'] for r in rows))


def choose(grouped):
    protected={k:{r['id'] for r in grouped[k] if r['strict']} for k in ('B','C','D0','fixed')}
    summary=[]
    for label,rows in grouped.items():
        order=rank(rows,4 if label[0].isdigit() else 0)
        passed={r['id'] for r in rows if r['strict']}
        lost=set.union(*protected.values())-passed
        summary.append(dict(label=label,faults=order[0],home=-order[1],success=-order[2],
                            worst_pct=order[3],updates=order[4],max_p95=order[5],
                            gains=sorted(passed-protected['D0']),lost=sorted(lost),
                            gains_fixed=sorted(passed-protected['fixed']),
                            lost_fixed=sorted(protected['fixed']-passed),rank=order))
    eligible=[r for r in summary if not r['lost'] and r['label'] not in ('B','C','D0')]
    selected=min(eligible,key=lambda r:r['rank'])['label'] if eligible else None
    return selected,summary


def compare(root,old,legacy=False):
    ref=np.load(root/'src/home_gait/loaded_stand.npz')
    folder=root/'checks'
    if legacy:
        folder=folder/'legacy'
        folder.mkdir(exist_ok=True)
    cohorts=defaultdict(list)
    allrows=[]
    starts={}
    for label in ['B','C','D0','fixed']+[f'{s}-{m}' for s in SEEDS for m in METHODS]:
        path='trained' if label[0].isdigit() else label
        location=old if path in ('C','D0') else root
        for case in selection(label):
            folder_in=location/'results'
            if path=='trained' and not legacy:
                folder_in=folder_in/'observed'
            f=folder_in/(case['name']+'.npz')
            d=score(f)
            key=case['name'].replace('-'+label+'-','-')
            with np.load(f,allow_pickle=False) as z:
                c=json.loads(str(z['case']))
                if c['path']!=path or any(c[k]!=case[k] for k in ('key','mu','seed','film')):
                    raise ValueError('Mismatched selection '+case['name'])
                check_force(z,c,d)
                raw=z['rows']
                if not np.array_equal(raw[:,9],measured_stop(raw,ref)):
                    raise ValueError('Stand mismatch')
                if c.get('switch') or c.get('cmd') or c.get('n',350)!=350:
                    raise ValueError('Unexpected command')
                if 'history0' in z and z['history0'].any():
                    raise ValueError('Nonzero starting history')
                initial=np.r_[raw[0,1:56],z['arm0'],z['stand'],z['mu']]
                if not np.array_equal(starts.setdefault(key,initial),initial):
                    raise ValueError(f'Mismatched start {key}: {abs(starts[key]-initial).max()}')
                if path=='trained':
                    cfg=c['correction']
                    weights=folder_in/'train'/(label+'-v4.pt')
                    if (z['draw_explore'] or int(z['draw_version'])!=4 or
                        cfg.get('weights')!='/out/'+weights.relative_to(root/'results').as_posix() or
                        fingerprint(weights)!=json.loads(weights.with_suffix('.json').read_text())['sha256']):
                        raise ValueError('Wrong policy')
                    d.update(max_correction=float(abs(z['draw_action']).max()),
                             checkpoint=fingerprint(weights))
                values=(d['rx'] if case['key'][0] in 'WS' else d['ry'],d['rw'])
                error=max(abs(v-100.) for v in values) if np.isfinite(values).all() else float('inf')
                d.update(label=label,id=key,error=error,sha256=fingerprint(f))
                cohorts[label].append(d)
                allrows.append(d)
    best,summary=choose(cohorts)
    write_table(folder/'selection.csv',allrows)
    write_table(folder/'ranking.csv',summary)
    (folder/'choice.json').write_text(json.dumps(dict(selected=best,compared=list(cohorts)),indent=2))
    print('Selected',best)
    for r in summary:
        print(r['label'],r['success'],r['home'],round(r['worst_pct'],2),r['lost'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('old',type=Path)
    p.add_argument('--legacy',action='store_true',help='Diagnostic screen with pre-restoration velocities unavailable')
    compare(**vars(p.parse_args()))
