"""Decompose steering and landing on previously exposed forward turns."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_compound_registry import digest
from .go2_lateral_validation import LANES, PARENT, save_once
from .go2_repair_evaluation import controller

MODES=('brake','steer','both')
KEYS=('WQ','WE')


def variant(case,mode):
    if mode not in ('base',*MODES):
        raise ValueError('Unknown forward turn experiment')
    c=controller(dict(case,name=case['condition']+'-'+mode),'D2')
    if mode in ('brake','both'):
        c['event_stop']['front_pair']=True
    if mode in ('steer','both'):
        c['joint_response']['trim_yaw']=1.
    return c


def policy(case):
    return ('base','brake','steer','both')[int(bool(case['event_stop'].get('front_pair')))
                                          +2*int(bool(case['joint_response'].get('trim_yaw')))]


def develop(parent):
    for case in parent:
        if (case.get('split')=='blind' and case['key'] in KEYS and case['path']=='D2'
                and case['domain'] in ('X1','X2','H3','H4')):
            if variant(case,'base')!=dict(case,name=case['condition']+'-base'):
                raise ValueError('Control changed')
            for mode in MODES:
                yield variant(case,mode)


def draws(cert):
    rng=np.random.default_rng(1216963)
    for domain in ('X1','X2','H3','H4'):
        for delay in (2,1):
            for key in KEYS:
                case=dict(group='X',split='blind',key=key,domain=domain,
                          condition=f'N-forward-{domain}-{delay}-{key}',
                          seed=int(rng.integers(2200000,2250000)),
                          noise_seed=int(rng.integers(2250000,2300000)),
                          mu=float(rng.uniform(.93,1.07)),gain=float(rng.uniform(.95,1.025)),
                          gyro_sigma=float(rng.uniform(.004,.012)),delay=delay,
                          push=0.,n=int(rng.integers(352,396)),
                          pose='capture' if domain=='X1' else 'home',dynamic=domain=='X2')
                if domain.startswith('X'):
                    case.update(arm_certificate=cert,push=float(rng.uniform(.24,.5)))
                yield case


def confirmation(inputs,mode):
    if mode not in MODES:
        raise ValueError('No eligible change')
    for i,c in enumerate(inputs):
        for label in (('base',mode) if (i+i//2)%2 else (mode,'base')):
            yield variant(c,label)


def register(root,validate=False):
    f=json.loads((root/'sealed/freeze.json').read_text())
    if f['id']!=PARENT or digest(root/'sealed/plan.json')!=f['files']['sealed/plan.json']:
        raise ValueError('Unexpected parent')
    parent=json.loads((root/'sealed/plan.json').read_text())
    cases=list(develop(parent))
    if len(cases)!=24 or len({v['condition'] for v in cases})!=8:
        raise ValueError('Incomplete development set')
    out=root/'extra'
    reg=out/'checks/reserved-forward.json'
    new=list(draws(next(v['arm_certificate'] for v in cases if v['dynamic'])))
    if len({v['mu'] for v in new}-{v.get('mu') for v in parent})!=16:
        raise ValueError('Repeated input')
    if not reg.exists() and not validate:
        reg.write_text(json.dumps(new,sort_keys=True,indent=1,allow_nan=False)+'\n')
    if json.loads(reg.read_text())!=new:
        raise ValueError('Changed forward registration')
    tag='forward'
    if validate:
        choice=json.loads((out/'checks/forward-candidate.json').read_text())
        if (choice['reserved']!=digest(reg) or choice['parent']!=PARENT
                or choice['inputs']!=digest(out/'checks/forward.sha256')
                or choice['measurements']!=digest(out/'checks/forward-development.csv')):
            raise ValueError('Changed development results')
        cases=list(confirmation(new,choice['chosen']))
        tag+='Check'
    for lane in LANES:
        save_once(out/'plans'/(tag+lane+'.json'),(c for c in cases if c['domain'].startswith(lane)))
    print(tag,len(cases),digest(reg))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--validate',action='store_true')
    register(**vars(parser.parse_args()))
