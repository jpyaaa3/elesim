"""Audit independent, post-freeze arm and payload confirmations in the same flat plant."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import fingerprint, extract, verify_registry
from .go2_compound_transitions import write_table
from .go2_repair_audit import control_check, first_violation, match
from ..experiments import go2_lateral_validation as lateral
from ..experiments import go2_longitudinal_validation as forward

RESERVED='1482066e9bf86452f1a76f46180b89c6a7b4c8d19e6450e8dde364320bfd9bc0'
MASS='cd2ecc685ac3170099cd8101d3a46d0070adb7b932769842e4e48dbe221861bb'
FORWARD='575f9302485b49e6655f2dfce9d3d9fd607425a7394a9a1e7a213600ee9f979b'


def rate(f,case,lane,digest,ref,mode,freeze=None):
    if freeze is None:
        freeze=dict(boot=[lane],id='')
    d,_,effects=extract(f,case,lane,digest,freeze,ref,case)
    r=control_check(f,case,d)
    k=case['n']
    last=np.flatnonzero(r[k+1:,9]==0)
    tick,cause=first_violation(d,r,[],[])
    d.update(final_ticks=max(0,len(r)-k-1-(int(last[-1])+1 if last.size else 0)),
             verified=effects['variation_ok'],condition=case['condition'],
             first_violation=tick,first_cause=cause,policy=mode,
             initial_sha256=effects['initial_sha256'],delay=case['delay'],gain=case['gain'],
             push=case['push'],applied=effects.get('push_verified'),
             recovery_by_150=effects.get('recovered_by_150'))
    return d


def rank(rows):
    return (sum(bool(d['fault']) or max(d['roll'],d['pitch'])>10. for d in rows),
            -sum(bool(d['task_pass']) for d in rows),-min(d['final_ticks'] for d in rows),
            max(max(d['roll'],d['pitch']) for d in rows))


def choose(records,study=lateral):
    expected=4*len(study.KEYS)
    ref=[r for r in records if r['policy']=='base']
    conditions={d['condition'] for d in ref}
    if len(ref)!=expected or len(conditions)!=expected or not all(d['verified'] for d in ref):
        raise ValueError('Incomplete or invalid controls')
    prior={r['condition'] for r in ref if r['task_pass']}
    eligible=[]
    for label in study.MODES:
        rows=[r for r in records if r['policy']==label]
        passes={r['condition'] for r in rows if r['task_pass']}
        if len(rows)!=expected or {r['condition'] for r in rows}!=conditions:
            raise ValueError('Missing matched cases')
        if prior<passes and rank(rows)[0]==0 and all(d['verified'] for d in rows):
            eligible.append((rank(rows),label))
    return min(eligible)[1] if eligible else None


def verify_plans(out,study,controls,validate):
    is_forward=study is forward
    tag='forward' if is_forward else 'lateral'
    prefix='forward-' if is_forward else ''
    checks=out/'checks'
    files={'reserved-forward.json':FORWARD} if is_forward else {
        'reserved.json':RESERVED,'reserved-mass.json':MASS}
    for filename,h in files.items():
        if fingerprint(checks/filename)!=h:
            raise ValueError('Modified independent draw')
    index=checks/(tag+'.sha256')
    for line in index.read_text().splitlines():
        h,filename=line.split('  ',1)
        if fingerprint(out/filename)!=h:
            raise ValueError('Modified study input '+filename)
    selection=dict(parent=lateral.PARENT,inputs=fingerprint(index),
                   reserved=FORWARD if is_forward else RESERVED)
    if not is_forward:
        selection['mass']=MASS
    if validate:
        registered=[d for k in files for d in json.loads((checks/k).read_text())]
        choice=json.loads((checks/(prefix+'candidate.json')).read_text())
        selection['measurements']=fingerprint(checks/(prefix+'development.csv'))
        if any(choice[k]!=v for k,v in selection.items()):
            raise ValueError('Modified candidate')
        expected=list(study.confirmation(registered,choice['chosen']))
        tags=[tag+'Check']
    else:
        expected=list(study.develop([d for d,_,_ in controls.values()]))
        tags=[tag] if is_forward else [tag,tag+'Damp']
    plans={}
    for name in tags:
        for lane in lateral.LANES:
            f=out/'plans'/(name+lane+'.json')
            data=json.loads(f.read_text())
            for c in data:
                if not c['domain'].startswith(lane) or c['name'] in plans:
                    raise ValueError('Mixed plant or duplicate condition')
                plans[c['name']]=(c,f.stem,fingerprint(f))
    if {k:c for k,(c,_,_) in plans.items()}!={c['name']:c for c in expected}:
        raise ValueError('Unexpected physical or control parameters')
    return plans,selection


def compare_pair(base,trial,unmodified_ticks):
    if not match(base,trial):
        raise ValueError('Mismatched release or initial state')
    with np.load(base,allow_pickle=False) as a,np.load(trial,allow_pickle=False) as b:
        for key in ('domain_gyro_noise','arm_target'):
            if key in a or key in b:
                n=min(len(a[key]),len(b[key]))
                np.testing.assert_array_equal(a[key][:n],b[key][:n])
        n=unmodified_ticks
        for key,end in (('rows',n+1),('write',n)):
            np.testing.assert_array_equal(a[key][:end],b[key][:end])


def run(root,validate=False,longitudinal=False):
    frozen,controls=verify_registry(root)
    out=root/'extra'
    if frozen['id']!=lateral.PARENT:
        raise ValueError('Mismatched parent')
    study=forward if longitudinal else lateral
    prefix='forward-' if longitudinal else ''
    plans,selection=verify_plans(out,study,controls,validate)
    with np.load(out/'src/home_gait/loaded_stand.npz') as z:
        ref={k:z[k] for k in ('body','feet','joints','rpy')}
    by_condition={}
    for c,lane,sha in plans.values():
        cond=c['condition']
        mode=study.policy(c)
        items=by_condition.setdefault(cond,{})
        if not validate and not items:
            matches=[n for n,(d,_,_) in controls.items() if d.get('condition')==cond and d['path']=='D2']
            old,=matches
            case,previous,stamp=controls[old]
            src=root/'results'/(old+'.npz')
            items['base']=(src,rate(src,case,previous,stamp,ref,'base',frozen))
        path=out/'results'/(c['name']+'.npz')
        if mode in items:
            raise ValueError('Duplicate trial')
        items[mode]=(path,rate(path,c,lane,sha,ref,mode))
    if len(by_condition)!=(8 if validate else 4)*len(study.KEYS):
        raise ValueError('Incomplete follow-up')
    records=[]
    for cond,items in by_condition.items():
        if len(items)!=(2 if validate else 1+len(study.MODES)):
            raise ValueError(cond)
        ref_file,base=items['base']
        for mode,(file,d) in items.items():
            if mode!='base':
                unmodified=(0 if mode in ('steer','both') else d['n'] if longitudinal else d['n']+24)
                compare_pair(ref_file,file,unmodified)
            if mode=='both' and 'steer' in items:
                compare_pair(items['steer'][0],file,d['n'])
            d.update(lost=bool(base['task_pass'] and not d['task_pass']),
                     gained=bool(d['task_pass'] and not base['task_pass']))
            records.append(d)
    table=out/'checks'/(prefix+('validation.csv' if validate else 'development.csv'))
    write_table(table,records)
    for mode in ['base',*study.MODES]:
        g=[d for d in records if d['policy']==mode]
        if g:
            print(mode,len(g),sum(d['task_pass'] for d in g),'lost',sum(d['lost'] for d in g),
                  'new',sum(d['gained'] for d in g),'min',min(d['final_ticks'] for d in g))
    if not validate:
        label=choose(records,study)
        print('Selected for separate confirmation',label)
        selection.update(chosen=label,measurements=fingerprint(table))
        f=out/'checks'/(prefix+'candidate.json')
        if f.exists() and json.loads(f.read_text())!=selection:
            raise ValueError('Choice changed')
        f.write_text(json.dumps(selection,indent=1))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--validate',action='store_true')
    p.add_argument('--longitudinal',action='store_true')
    run(**vars(p.parse_args()))
