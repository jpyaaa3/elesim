"""Recompute all held scores and acceptance changes without altering the parent."""
from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import fingerprint,extract,verify_registry
from .go2_compound_score import velocity
from .go2_compound_transitions import segment,edge,write_table
from .go2_lateral_validation import compare_pair,rank
from .go2_repair_audit import control_check, first_violation
from ..experiments.go2_stability_followup import (source, family, confirmation, development, draws,
                                                TREATMENTS, EXPECTED, PARENT, NEW)

RESERVED='1c32095d5c508ebaac67b8760342863917dd17fef410209c7fe0251c1491d256'


def turn_metrics(c,r,z,d):
    (tick,u),=c['switch']
    n=c['n']
    if (n!=tick+200 or u[:2]!=[0.,0.] or abs(u[2])!=.8 or u[2]!=-r[0,58]
            or np.any(r[0,56:58])):
        raise ValueError('Not the registered pivot reversal')
    v=velocity(r)
    base=dict(group='flip',name=c['name'],key=c['key'],path=c['path'])
    old=np.array(u)*-1
    new=np.array(u)
    segments=[segment(base,0,0,tick,old,v,r),segment(base,1,tick,n,new,v,r)]
    action=edge(base,0,tick,n,old,new,v,r,z['write'],z['trace'])
    # The same final 50-tick window and standing criteria apply at new
    # request times. An intended reversal has no maintained axis.
    tracking=all(s['tracking'] for s in segments)
    ok=(tracking and not d['fault'] and d['ticks']==n+220 and max(d['roll'],d['pitch'])<=10
        and not d['recovery'] and not d['reposition'] and d['home'] and d['stand']
        and d['independent'] and not action['interruption'])
    if c['group']=='flip' and d['task_pass']!=ok:
        raise ValueError('Parent reversal scoring mismatch')
    d.update(task_pass=bool(ok),first_pct=segments[0]['ratio_w_pct'],second_pct=segments[1]['ratio_w_pct'],
             response_ms=action['response_ms'],reason=' '.join(k for k,b in
             (('tracking',not tracking),('fault',d['fault']),('tilt',max(d['roll'],d['pitch'])>10),
              ('home',not d['home']),('stand',not d['stand']),('recovery',d['recovery']),
              ('reposition',d['reposition']),('owner',not d['independent'])) if b))
    return segments,[action]


def rate(f,c,lane,sha,ref,mode,freeze=None):
    if freeze is None:
        freeze=dict(id='',boot=[lane])
    reg=c if c['condition'].startswith('N-') else None
    d,_,effects=extract(f,c,lane,sha,freeze,ref,reg)
    r=control_check(f,c,d)
    segments,edges=[],[]
    if family(c)=='pivot':
        with np.load(f,allow_pickle=False) as z:
            segments,edges=turn_metrics(c,r,z,d)
    tick,cause=first_violation(d,r,segments,edges)
    k=d['n']
    held=r[k+1:,9]
    last=np.flatnonzero(held==0)
    d.update(final_ticks=len(held)-(int(last[-1])+1 if last.size else 0),
             family=family(c),condition=c['condition'],mode=mode,
             verified=effects['variation_ok'] if effects else True,
             first_violation=tick,first_cause=cause)
    return d


def choose(data):
    accepted={}
    for branch,labels in TREATMENTS.items():
        rows=[r for r in data if r['family']==branch]
        base=[r for r in rows if r['mode']=='base']
        required={r['condition'] for r in base}
        prior={r['condition'] for r in base if r['task_pass']}
        if len(base)!=EXPECTED[branch] or len(required)!=len(base) or not all(r['verified'] for r in base):
            raise ValueError('Missing controls in '+branch)
        eligible=[]
        for mode in labels:
            records=[r for r in rows if r['mode']==mode]
            if {r['condition'] for r in records}!=required or len(records)!=len(base):
                raise ValueError('Unmatched '+mode)
            ok={r['condition'] for r in records if r['task_pass']}
            if prior<ok and rank(records)[0]==0 and all(r['verified'] for r in records):
                eligible.append((rank(records),mode))
        accepted[branch]=min(eligible)[1] if eligible else None
    return accepted


def plans(root,validate):
    out=root/'followup'
    p=out/'checks'
    reg,cert=source(root)
    extra=p/'reserved.json'
    if fingerprint(extra)!=RESERVED or json.loads(extra.read_text())!=list(draws(cert)):
        raise ValueError('New draws changed')
    for line in (p/'inputs.sha256').read_text().splitlines():
        h,file=line.split('  ',1)
        if fingerprint(out/file)!=h:
            raise ValueError('Changed input '+file)
    selection=dict(parent=PARENT,inputs=fingerprint(p/'inputs.sha256'),reserved=RESERVED)
    if validate:
        selection['measurements']=fingerprint(p/'development.csv')
        choice=json.loads((p/'selection.json').read_text())
        if any(choice[k]!=v for k,v in selection.items()):
            raise ValueError('Candidate changed')
        expected=list(confirmation(list(draws(cert)),choice['accepted']))
        name='confirm'
    else:
        expected=list(development(reg))
        name='develop'
    saved={}
    for file in (out/'plans').glob(name+'*.json'):
        for c in json.loads(file.read_text()):
            if c['name'] in saved:
                raise ValueError('Nonunique intervention')
            saved[c['name']]=(c,file.stem,fingerprint(file))
    if {k:c for k,(c,_,_) in saved.items()}!={c['name']:c for c in expected}:
        raise ValueError('Study plan mismatch')
    return saved,reg,selection


def run(root,validate=False):
    freeze,queue=verify_registry(root)
    p=root/'followup'
    saved,controls,selection=plans(root,validate)
    grouped=defaultdict(dict)
    with np.load(p/'src/home_gait/loaded_stand.npz') as z:
        ref={k:z[k] for k in ('body','feet','joints','rpy')}
    for name,(c,lane,sha) in saved.items():
        mode=name.rsplit('-',1)[-1]
        cond=c['condition']
        items=grouped[cond]
        if not validate and not items:
            base,stage,h=queue[controls[cond]['name']]
            f=root/'results'/(base['name']+'.npz')
            items['base']=(f,rate(f,base,stage,h,ref,'base',freeze))
        f=p/'results'/(name+'.npz')
        items[mode]=(f,rate(f,c,lane,sha,ref,mode))
    data=[]
    for cond,items in grouped.items():
        basefile,base=items['base']
        for mode,(f,d) in items.items():
            if mode!='base':
                k=d['n']
                unchanged=dict(tripod=k+24,pivot=k-200,reverse=0,arm=k+24)[d['family']]
                compare_pair(basefile,f,unchanged)
            d.update(lost=bool(base['task_pass'] and not d['task_pass']),
                     gained=bool(d['task_pass'] and not base['task_pass']))
            data.append(d)
    table=p/'checks'/('validation.csv' if validate else 'development.csv')
    write_table(table,data)
    for branch,labels in TREATMENTS.items():
        for mode in ('base',*labels):
            part=[r for r in data if r['family']==branch and r['mode']==mode]
            if part:
                if len(part)!=(NEW if validate else EXPECTED)[branch]:
                    raise ValueError('Missing '+branch)
                print(branch,mode,len(part),sum(r['task_pass'] for r in part),
                      'lost',sum(r['lost'] for r in part),'gained',sum(r['gained'] for r in part),
                      'faults',sum(bool(r['fault']) for r in part))
    if not validate:
        selection.update(accepted=choose(data),measurements=fingerprint(table))
        print('Eligible',selection['accepted'])
        file=p/'checks/selection.json'
        if file.is_file() and json.loads(file.read_text())!=selection:
            raise ValueError('Selection changed')
        file.write_text(json.dumps(selection,indent=1))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--validate',action='store_true')
    run(**vars(parser.parse_args()))
