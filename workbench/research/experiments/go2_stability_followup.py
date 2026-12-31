"""Disjoint intervention study after the variable-speed, reversal and arm tests."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .go2_compound_matrix import velocity
from .go2_compound_registry import digest
from .go2_lateral_validation import PARENT, save_once
from .go2_repair_evaluation import controller

TREATMENTS={
    'tripod': ('reserve','bridge','mate'),
    'reverse': ('mirror',),
    'pivot': ('history','rate'),
    'arm': ('both',),
}
EXPECTED=dict(tripod=8,reverse=4,pivot=4,arm=20)
NEW=dict(tripod=8,reverse=4,pivot=4,arm=16)


def family(c):
    key=c['key']
    if c['group']=='V' and len(key)==3 and key[0]=='W':
        return 'tripod'
    if c['group']=='V' and key in ('SQ','SE') and -.52<c['cmd'][0]<0:
        return 'reverse'
    if c['group'] in ('flip','post_flip') and key in ('Q','E'):
        return 'pivot'
    if c['group']=='X' and c.get('domain') in ('X1','X2'):
        return 'arm'
    raise ValueError('Unregistered study input')


def support(c,mode):
    branch=family(c)
    out=deepcopy(c)
    out['name']=c['condition']+'-'+mode
    if branch=='pivot':
        # Preserve the original frozen schedule parser. Our new turn times
        # require a different registration and the same segment scoring.
        out['group']='post_flip'
    if mode=='base':
        return out
    if mode not in TREATMENTS[branch]:
        raise ValueError('Treatment does not apply to the request')
    if branch=='tripod':
        out['event_stop']['three_axis']=mode
    elif branch=='reverse':
        out['mirror_slow']=True
    elif branch=='pivot':
        out['joint_response']['reverse_pivot']=mode
    else:
        out['arm_settle']=dict(mode=mode)
    return out


def source(root):
    cert=None
    freeze=json.loads((root/'sealed/freeze.json').read_text())
    plan=root/'sealed/plan.json'
    if freeze['id']!=PARENT or digest(plan)!=freeze['files']['sealed/plan.json']:
        raise ValueError('Parent differs')
    registered={}
    for c in json.loads(plan.read_text()):
        if c['path']!='D2' or c.get('split')=='blind':
            continue
        try:
            lane=family(c)
        except ValueError:
            continue
        if lane=='arm':
            cert=c['arm_certificate']
        if c['condition'] in registered:
            raise ValueError('Duplicate controls')
        registered[c['condition']]=c
    if Counter(map(family,registered.values()))!=EXPECTED or not cert:
        raise ValueError('Incomplete controls')
    return registered,cert


def draws(cert):
    rng=np.random.default_rng(1216991)
    for i in range(2):
        for key in ('WAQ','WAE','WDQ','WDE','SQ','SE','Q','E'):
            c=dict(key=key,condition=f'N-fresh-{i}-{key}',mu=float(rng.uniform(.935,1.065)),
                   seed=int(rng.integers(2300000,2400000)))
            if key in ('Q','E'):
                when=int(rng.integers(203,210)) if not i else int(rng.integers(221,231))
                c.update(group='flip',switch=[[when,(-velocity(key)).tolist()]],n=when+200)
            else:
                speed=(.505,.482)[i] if key[0]=='W' else (.365,.376)[i]
                turn=(.515,.537)[i] if key[0]=='W' else (.745,.783)[i]
                c.update(group='V',cmd=(velocity(key)*[speed,speed,turn]).tolist(),
                         n=int(rng.integers(351,382)))
            yield c
    for domain in ('X1','X2'):
        for key in ('WQ','WE','SQ','SE','AQ','AE','DQ','DE'):
            yield dict(key=key,group='X',split='blind',condition=f'N-fresh-{domain}-{key}',
                       domain=domain,pose='capture' if domain=='X1' else 'home',dynamic=domain=='X2',
                       seed=int(rng.integers(2400000,2500000)),noise_seed=int(rng.integers(2500000,2600000)),
                       mu=float(rng.uniform(.93,1.07)),gain=float(rng.uniform(.95,1.025)),
                       gyro_sigma=float(rng.uniform(.004,.012)),delay=int(rng.integers(1,3)),
                       push=float(rng.uniform(.24,.5)),n=int(rng.integers(352,396)),arm_certificate=cert)


def development(registered):
    for cond,c in registered.items():
        branch=family(c)
        for mode in TREATMENTS[branch]:
            yield support(c,mode)


def confirmation(draws,choices):
    for i,parameters in enumerate(draws):
        branch=family(parameters)
        mode=choices.get(branch)
        if not mode:
            continue
        if mode not in TREATMENTS[branch]:
            raise ValueError('Unregistered option')
        c=controller(parameters,'D2')
        for m in (('base',mode) if (i+i//2)%2 else (mode,'base')):
            yield support(c,m)


def register(root,validate=False):
    out=root/'followup'
    for name in ('plans','checks','logs','results'):
        (out/name).mkdir(parents=True,exist_ok=True)
    registered,cert=source(root)
    reserve=list(draws(cert))
    if Counter(map(family,reserve))!=NEW or len({r['mu'] for r in reserve})!=sum(NEW.values()):
        raise ValueError('Unexpected follow-up count')
    if {r['mu'] for r in reserve}&{c.get('mu',1.) for c in registered.values()}:
        raise ValueError('Repeated draw')
    reg=out/'checks/reserved.json'
    if not reg.exists() and not validate:
        reg.write_text(json.dumps(reserve,sort_keys=True,allow_nan=False,indent=1)+'\n')
    if json.loads(reg.read_text())!=reserve:
        raise ValueError('Changed physical draw')
    if validate:
        choice=json.loads((out/'checks/selection.json').read_text())
        if (choice['reserved']!=digest(reg) or choice['parent']!=PARENT
                or choice['inputs']!=digest(out/'checks/inputs.sha256')
                or choice['measurements']!=digest(out/'checks/development.csv')):
            raise ValueError('Modified selection')
        records=list(confirmation(reserve,choice['accepted']))
        label='confirm'
    else:
        records=list(development(registered))
        label='develop'
    for tag,loaded in [('Legs',False),('Arms',True)]:
        cases=[c for c in records if (family(c)=='arm')==loaded]
        if cases:
            save_once(out/'plans'/(label+tag+'.json'),cases)
    print(label,Counter(map(family,records)),digest(reg))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--validate',action='store_true')
    register(**vars(parser.parse_args()))
