"""Split pre-stop roll from roll gained under braking in matched public runs."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_public_replicate import controls, GROUPS
from .go2_robust_refit_compare import compare, records, PARENT, require, contrast


def measure(z,n):
    rows=z['rows']
    require(n<len(rows)-1,'incomplete approach')
    r=rows[n:]
    angle=r[:,4]
    k=int(np.argmax(abs(angle)))
    sign=1 if angle[k]>=0 else -1
    first=np.flatnonzero(abs(angle)>10.)
    return dict(approach_peak=float(abs(rows[:n+1,4]).max()),release=float(angle[0]),
                peak=float(abs(angle[k])),peak_tick=k,change_toward_peak=float(sign*(angle[k]-angle[0])),
                first_roll_limit=int(first[0]) if first.size else None,
                release_loads=r[0,10:14].tolist(),release_rate=float(r[0,17]))


def analyze(root,group):
    before=PARENT[group]
    parent=records(root,before,compare(root,before))
    report=compare(root,group)
    current=records(root,group,report)
    out=[]
    for c,path in controls(root,group):
        with np.load(path,allow_pickle=False) as raw:
            off=dict(raw)
        case=json.loads(str(off['case']))
        name=('vc11-'+case['name'].split('-')[1] if path.parents[1].name==GROUPS[group][0]
              else case['condition'])
        n=case['n']
        for role in ('dr','nominal'):
            key=(name,role)
            a,b=parent[key],current[key]
            with np.load(a[1]) as raw:
                old=dict(raw)
            with np.load(b[1]) as raw:
                new=dict(raw)
            for field in ('write','rows','rl_clock','robust_feedback','rl_sensors'):
                end=n+int(field=='rows')
                np.testing.assert_array_equal(old[field][:end],new[field][:end])
            shared=case['robust']['sha256']==b[0]['robust']['sha256']
            require(shared==(role=='dr'),'unexpected off actor')
            effect=contrast(new,off,role='off',shared_weights=shared)
            shift=contrast(old,new,role='off_decel',shared_weights=False)
            require(shift['first_write'] is None or shift['first_write']>=n,'early refit')
            out.append(dict(name=name,key=case['key'],role=role,n=n,old_pass=a[2]['passed'],
                            new_pass=b[2]['passed'],off=measure(off,n),old=measure(old,n),
                            new=measure(new,n),first_effect=effect['first_write'],
                            refit_effect=shift['first_write']))
    require(len(out)==40,'incomplete release comparisons')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('group',choices=('phase1','phase2'))
    args=p.parse_args()
    rows=analyze(args.root,args.group)
    (args.root/'checks'/('release-load-'+args.group+'.json')).write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for r in rows:
        if not r['new_pass'] or not r['old_pass']:
            print(r['name'],r['role'],r['refit_effect'],[(round(r[k]['release'],2),round(r[k]['peak'],2))
                                                       for k in ('off','old','new')])
