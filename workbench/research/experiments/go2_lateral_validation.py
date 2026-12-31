"""A separate post-freeze study. Its new draws are excluded from brake selection."""
import argparse
from pathlib import Path
import json

import numpy as np

from .go2_compound_matrix import save
from .go2_repair_evaluation import controller
from .go2_compound_registry import digest


PARENT='f6b166a115be2cfff7eb6c3f8f0c2c8d5838a6f8cf0846db7f2a3ad50ea7aca2'
MODES=('load','landing','damped')
KEYS=('AQ','DE','AE','DQ')
LANES=('X','H3','H4')


def policy(case):
    support=case.get('lateral_support',{})
    if support.get('damp'):
        return 'damped'
    return support.get('mode','base')


def draws(cert):
    # Four directions, two independent combinations per arm condition. All
    # are inside the same flat-ground perturbation envelope as the parent.
    rng=np.random.default_rng(1216961)
    for i in range(4):
        for key in KEYS:
            moving=i%2==0
            domain='X2' if moving else 'X1'
            yield dict(group='X',split='blind',key=key,domain=domain,
                       condition=f'N-post-{i}-{key}',seed=int(rng.integers(1920000,1980000)),
                       noise_seed=int(rng.integers(2050000,2100000)),
                       mu=float(rng.uniform(.93,1.07)),gain=float(rng.uniform(.95,1.025)),
                       gyro_sigma=float(rng.uniform(.004,.012)),delay=2 if i<2 else 1,
                       push=float(rng.uniform(.24,.5)),n=int(rng.integers(352,396)),
                       pose='home' if moving else 'capture',dynamic=moving,arm_certificate=cert)


def variant(c,mode):
    if mode not in (*MODES,'base'):
        raise ValueError(mode)
    case=controller(dict(c,name=c['condition']+'-'+mode),'D2')
    if mode=='damped':
        case['lateral_support']=dict(mode='landing',damp=True)
    elif mode!='base':
        case['lateral_support']=dict(mode=mode)
    return case


def develop(parent,modes=MODES):
    for lane in ('X2','X1','H3','H4'):
        for c in parent:
            if c.get('domain')==lane and c['key'] in KEYS and c['path']=='D2' and c.get('split')=='blind':
                if variant(c,'base')!=dict(c,name=c['condition']+'-base'):
                    raise ValueError('Control changed')
                for mode in modes:
                    yield variant(c,mode)


def mass_draws():
    # Include both delays for each command with a shifted payload and with
    # increased mass. These are different plants from the X1/X2 arm trials.
    rng=np.random.default_rng(1216962)
    for domain in ('H3','H4'):
        for delay in (1,2):
            for key in KEYS:
                yield dict(group='X',split='blind',key=key,domain=domain,
                           condition=f'N-post-{domain}-{delay}-{key}',
                           seed=int(rng.integers(2100000,2150000)),
                           noise_seed=int(rng.integers(2150000,2200000)),
                           mu=float(rng.uniform(.93,1.07)),gain=float(rng.uniform(.95,1.025)),
                           gyro_sigma=float(rng.uniform(.004,.012)),delay=delay,
                           push=0.,n=int(rng.integers(352,396)),pose='home',dynamic=False)


def save_once(file,rows):
    rows=list(rows)
    if file.exists():
        if json.loads(file.read_text())!=rows:
            raise ValueError('Already registered with other inputs')
        return
    save(file,rows)


def register(root):
    f=json.loads((root/'sealed/freeze.json').read_text())
    if f['id']!=PARENT or digest(root/'sealed/plan.json')!=f['files']['sealed/plan.json']:
        raise ValueError('Unexpected starting point')
    parent=json.loads((root/'sealed/plan.json').read_text())
    plan=list(develop(parent,('load','landing')))
    if len(plan)!=32 or len(set(c['condition'] for c in plan))!=16:
        raise ValueError('Missing prior arm or mass group')
    out=root/'extra'
    (out/'plans').mkdir(parents=True,exist_ok=True)
    (out/'checks').mkdir(exist_ok=True)
    for lane in LANES:
        for name,items in [('lateral',plan),('lateralDamp',develop(parent,('damped',)))]:
            save_once(out/'plans'/(name+lane+'.json'),(c for c in items if c['domain'].startswith(lane)))
    new=list(draws(plan[0]['arm_certificate']))
    mu={c.get('mu') for c in parent}
    if len({c['mu'] for c in new}-mu)!=16:
        raise ValueError('Repeated condition')
    inputs=out/'checks/reserved.json'
    if not inputs.exists():
        inputs.write_text(json.dumps(new,indent=1,sort_keys=True,allow_nan=False)+'\n')
    if json.loads(inputs.read_text())!=new:
        raise ValueError('Existing registration changed')
    mass=out/'checks/reserved-mass.json'
    extra=list(mass_draws())
    if len({c['mu'] for c in new+extra}-mu)!=32:
        raise ValueError('Repeated mass condition')
    if not mass.exists():
        mass.write_text(json.dumps(extra,indent=1,sort_keys=True,allow_nan=False)+'\n')
    if json.loads(mass.read_text())!=extra:
        raise ValueError('Existing mass registration changed')
    print('Registration',digest(inputs),digest(mass))


def confirmation(inputs,mode):
    if mode not in MODES:
        raise ValueError('No eligible change')
    for j,c in enumerate(inputs):
        methods=['base',mode]
        if (j+j//4)%2:
            methods.reverse()
        yield from (variant(c,m) for m in methods)


def validate(root):
    p=root/'extra'
    reg=p/'checks/reserved.json'
    mass=p/'checks/reserved-mass.json'
    pinned=json.loads((p/'checks/candidate.json').read_text())
    if (pinned['reserved']!=digest(reg) or pinned['mass']!=digest(mass)
            or pinned['parent']!=PARENT or pinned['inputs']!=digest(p/'checks/lateral.sha256')
            or pinned['measurements']!=digest(p/'checks/development.csv')):
        raise ValueError('Registration mismatch')
    mode=pinned['chosen']
    inputs=json.loads(reg.read_text())+json.loads(mass.read_text())
    for lane in LANES:
        cases=[c for c in confirmation(inputs,mode) if c['domain'].startswith(lane)]
        dest=p/'plans'/('lateralCheck'+lane+'.json')
        save_once(dest,cases)
        print('Deployment-free validation',lane,len(cases),digest(dest))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--validate',action='store_true')
    args=parser.parse_args()
    (validate if args.validate else register)(args.root)
