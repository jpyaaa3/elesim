"""A pre-freeze intervention check, separate from PPO screening and blind data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..experiments.go2_compound_matrix import save
from ..experiments.go2_repair_training_plan import screening
from .go2_compound_audit import check_force, fingerprint
from .go2_compound_score import score
from .go2_compound_transitions import write_table


def cases(brake,prefix='guard'):
    """Only forward commands enter the changed brake. Recheck all five methods."""
    controls=[c for c in screening() if c['path']=='fixed']
    for c in [*controls,*screening(measured=True)]:
        if c['key'] in ('WE','WQ'):
            yield dict(c,name=prefix+'-'+c['name'],event_stop=brake,film=True)


def original(root,c):
    folder=root/'results'
    if c['path']=='trained':
        folder=folder/'observed'
    return folder/(c['name'].split('-',1)[1]+'.npz')


def assess(root,plan,out):
    rows=[]
    prefix=root/'checks'
    selection=json.loads((prefix/'choice.json').read_text())['selected']
    with (prefix/'selection.csv').open() as stream:
        scores={d['name']:d for d in csv.DictReader(stream)}
    if len(plan)!=20:
        raise ValueError('Missing forward selection conditions')
    for case in plan:
        before=original(root,case)
        ref=scores[before.stem]
        if fingerprint(before)!=ref['sha256']:
            raise ValueError('Original screening changed')
        f=root/'results'/(case['name']+'.npz')
        d=score(f,case)
        with np.load(before,allow_pickle=False) as a,np.load(f,allow_pickle=False) as b:
            p=json.loads(str(a['case']))
            for k in ('name','film','event_stop','boot'):
                p.pop(k)
            if p!={k:v for k,v in case.items() if k not in ('name','film','event_stop','boot')}:
                raise ValueError('Control configuration mismatch')
            for key in ('mu','stand','history0','arm0'):
                np.testing.assert_array_equal(a[key],b[key])
            np.testing.assert_array_equal(a['rows'][:351],b['rows'][:351])
            np.testing.assert_array_equal(a['write'][:350],b['write'][:350])
            check_force(b,case,d)
            if not d['independent']:
                raise ValueError('Unverified controller')
            d.update(selected=selection==ref['label'],method=ref['label'],reference=before.stem,
                     before_pass=ref['strict']=='True',before_fault=ref['fault'],first_change=None,
                     release_offset=int(b.get('release_offset',0)),release_option=case['event_stop'])
            n=min(len(a['rows']),len(b['rows']))
            delta=np.flatnonzero((a['rows'][:n]!=b['rows'][:n]).any(axis=1))
            if len(delta):
                d['first_change']=int(delta[0])
            d.update(lost=bool(d['before_pass'] and not d['strict']),
                     gained=bool(not d['before_pass'] and d['strict']),sha256=fingerprint(f))
            rows.append(d)
    write_table(prefix/(out+'.csv'),rows)
    for method in sorted({d['method'] for d in rows}):
        group=[d for d in rows if d['method']==method]
        print(method, 'before',sum(d['before_pass'] for d in group),
              'after',sum(d['strict'] for d in group),'lost',sum(d['lost'] for d in group),
              'faults',sum(bool(d['fault']) for d in group))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--brake',type=json.loads)
    parser.add_argument('--name',default='guard')
    args=parser.parse_args()
    plan=args.root/'plans'/(args.name+'.json')
    if args.brake:
        if plan.exists():
            raise FileExistsError(plan)
        save(plan,cases(args.brake,args.name))
    else:
        assess(args.root,json.loads(plan.read_text()),args.name)


if __name__=='__main__':
    main()
