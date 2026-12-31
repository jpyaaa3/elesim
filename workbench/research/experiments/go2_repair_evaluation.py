"""Construct paired, single-plant D2 evaluations. Generation never opens a result."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .go2_compound_matrix import save, velocity
from .go2_compound_registry import digest
from .go2_repair_home_plan import HomeDesign, paired_plans
from .go2_repair_routes import fixed, D0_X
from .go2_repair_training_plan import METHODS, SEEDS
from .go2_repair_transfer import PROFILES

OLD = dict(F=40,boot=8,V=24,T=384,flip=8,H=32,P=48,X=16,R=287)
NEW = dict(F=40,boot=8,V=24,T=32,flip=8,H=8,P=12,X=4,R=14)
PIN = 'b2a4cd521f84aa98d6fa0c7c60be67835ec42e89c40d0c2c1d6cdb9b13a85e1d'
PREVIOUS = '2d23505660d29f4448aeea22613e840f668a2ce01539a3843fba7aac01753ff4'
BLIND = 'fab854ae1bbba023ceedefb3bc23c860155adac98cdd9f49ed6bd38da68a00a3'
LANDING = dict(roll_guard=True,swing_window=6,verify_departure=True,damp=2.25)
EVALUATED = {f'{s}-{m}': f'/out/observed/train/{s}-{m}-v4.pt' for s in SEEDS for m in METHODS}


def controller(c, path, weights=None):
    out=dict(c,path=path,film=True)
    if c.get('dynamic'):
        out.update(arm_diagnostics=True,release_arm_servo=True)
    if path=='D2':
        if weights:
            tag=Path(weights).stem
            seed,method,v=tag.split('-')
            if method not in ('guided','plain') or not v.startswith('v'):
                raise ValueError('Unknown residual')
            out['correction']=dict(seed=int(seed),weights=weights,version=int(v[1:]))
        result=fixed(out)
        result['event_stop'].update(LANDING)
        return result
    if path=='D0':
        out.update(finish=True,scales=[1.1,1.1,D0_X[c['key'][0]]] if c['key'][0] in D0_X else [1.,1.,1.])
    elif path not in ('A','B'):
        raise ValueError(path)
    return out


def handover(reg=None,weights=None):
    if reg is None:
        schedule=[dict(profile=p,edges=t,n=n,seed=s,key=k,mu=1.)
                  for p,(t,n) in PROFILES.items() for s in (1214001,1214005) for k in ('WQ','SE')]
    else:
        schedule=[dict(c,profile='novel'+str(len(c['edges']))) for c in reg['handover']]
    for c in schedule:
        key=c['key']
        switch=[[t,velocity(key if i%2 else key[0]).tolist()] for i,t in enumerate(c['edges'])]
        name='transfer-{profile}-{key}-{seed}-D2'.format(**c)
        yield controller(dict(c,group='handover',tail=220,switch=switch,name=name),'D2',weights)


def external(c):
    if 'condition' in c:
        return c
    old={k:v for k,v in c.items() if k not in ('name','film','path','boot','scales','finish')}
    return dict(old,condition=c['name'].replace('-D0-','-'))


def paired(c,paths,weights):
    params=external(c)
    suffix='-'+params['key']
    if not params['condition'].endswith(suffix):
        raise ValueError('Unexpected key')
    prefix=params['condition'][:-len(suffix)]
    for p in paths:
        yield controller(dict(params,name=prefix+'-'+p+suffix),p,weights)


def additional(draws,weights):
    """The supplementary draw is not eligible for model selection or tuning."""
    if len(draws)!=32 or len({c['condition'] for c in draws})!=32:
        raise ValueError('Expected all blind draws')
    runs=defaultdict(list)
    for i,c in enumerate(draws):
        lane='blind'+c['domain']
        pair=list(paired(c,['D0','D2'],weights))
        # Additional methods are diagnostic controls. Do not run the selected
        # method twice or revisit the selection after any blind result.
        selected_name=pair[-1]['name']
        for policy,checkpoint in {'fixed':None,**EVALUATED}.items():
            if weights==checkpoint:
                continue
            name=selected_name.replace('-D2-',f'-{policy}-')
            base=controller(dict(c,name=name),'D2',checkpoint)
            pair.append(dict(base,path='diagnostic',diagnostic=policy))
        if len(pair)!=6:
            raise ValueError('Unknown residual in the blind comparison')
        offset=i%len(pair)
        runs[lane].extend(pair[offset:]+pair[:offset])
    return runs


def create(old,reg,home,weights=None):
    plans=defaultdict(list)
    for novel,inputs in ((False,[c for c in old if c['path']=='D0']),(True,reg['conditions'])):
        name='new' if novel else 'old'
        expected=NEW if novel else OLD
        if Counter(c['group'] for c in inputs)!=expected:
            raise ValueError('Incomplete condition source')
        for i,c in enumerate(inputs):
            g=c['group']
            domain=c.get('domain')
            if g=='R':
                continue
            if g=='F':
                controls=['A','B','D0','D2']
                r=i%4
                plans[name+'F'].extend(paired(c,controls[r:]+controls[:r],weights))
                continue
            if c.get('dynamic'):
                # Arm prescription fix is identical in both controls and D2.
                plans[name+'MPC'].extend(paired(c,['A'],None))
            elif novel and (g in ('V','flip','T') or domain=='P1'):
                plans[name+'MPC'].extend(paired(c,['A'],None))
            if domain in ('H3','H4'):
                lane=name+domain
            elif g=='T':
                lane=name+'T'
            else:
                lane=name+'Other'
            # The historical D0/MPPI controls remain references only when the
            # matched physical start, command and material checks pass.
            paths=['D0','D2'] if novel or c.get('dynamic') else ['D2']
            plans[lane].extend(paired(c,paths,weights))
    home_cases=paired_plans(old,reg,home)
    for key,lane in [('full','oldR'),('novel','newR')]:
        for c in home_cases[key]:
            if c['path']=='RHome' and key=='full':
                continue
            plans[lane].append(dict(c,film=True))
    for pref,counts in [('old',OLD),('new',NEW)]:
        check=Counter(c['group'] for k,v in plans.items() if k.startswith(pref)
                      for c in v if c['path'] in ('D2','RFixed'))
        if check!=counts:
            raise ValueError(check)
    for folder,r in [('solo_manual',None),('solo_novel',reg)]:
        plans[folder]=list(handover(r,weights))
    cases=[c for values in plans.values() for c in values]
    if len(cases)!=len({c['name'] for c in cases}):
        raise ValueError('Name collision')
    return dict(plans)


def build(root,prior,design,weights=None,seal=False):
    archive=prior/'sealed/plan.json'
    registration=root/'checks/novel.json'
    if digest(archive)!=PREVIOUS or digest(registration)!=PIN:
        raise ValueError('A registered input changed')
    groups=create(json.loads(archive.read_text()),json.loads(registration.read_text()),
                  HomeDesign(**json.loads(design.read_text())),weights)
    extra=root/'checks/blind.json'
    if digest(extra)!=BLIND:
        raise ValueError('Changed blind inputs')
    groups.update(additional(json.loads(extra.read_text()),weights))
    dest=root/('sealed' if seal else 'preview')
    dest.mkdir(exist_ok=not seal)
    save(dest/'plan.json',[c for rows in groups.values() for c in rows])
    for lane,rows in groups.items():
        save(dest/(lane+'.json'),rows)
    files=[f for f in (root/'src').rglob('*') if f.is_file() and f.suffix in ('.npz','.pt','.py')]
    files.extend([root/'go2_repair_gpu.sh',registration,extra,*[dest/(key+'.json') for key in ('plan',*groups)]])
    (dest/'home.json').write_bytes(design.read_bytes())
    files.append(dest/'home.json')
    if seal:
        files.extend([root/'checks/jobs.json',root/'go2_repair_task.sh',root/'checks/runtime_d100.py',
                      root/'checks/blind.sha256',root/'checks/scoring.sha256'])
        files.extend(f for f in (root/'app').iterdir() if f.suffix in ('.py','.sha256'))
        files.extend((root/'d100').glob('*.npz'))
        proof='levelGuard' if LANDING.get('damp') else 'guard'
        release=root/'plans'/(proof+'.json')
        cases=json.loads(release.read_text())
        if len(cases)!=20 or any(c['event_stop']!=controller(dict(key=c['key']),'D2')['event_stop']
                                 for c in cases):
            raise ValueError('Unchecked release configuration')
        files.extend([release,root/'checks'/(proof+'.csv'),root/'checks/observed-reload-screen.csv'])
        for checkpoint in EVALUATED.values():
            f=root/'results'/Path(checkpoint).relative_to('/out')
            if digest(f)!=json.loads(f.with_suffix('.json').read_text())['sha256']:
                raise ValueError('Unverified diagnostic checkpoint')
            files.append(f)
        files += [root/'checks/training.sha256',root/'checks/observed.sha256',root/'checks/choice.json']
        choice=json.loads((root/'checks/choice.json').read_text())['selected']
        if choice is None or weights!=EVALUATED.get(choice) or choice not in ('fixed',*EVALUATED):
            raise ValueError('Different selection result')
        if choice not in (None,'fixed') and not weights:
            raise ValueError('Missing selected policy')
    h={str(f.relative_to(root)):digest(f) for f in sorted(files)}
    freeze=dict(id=sha256(json.dumps(h,sort_keys=True).encode()).hexdigest(),
                path='D2',weights=weights,files=h,counts={k:len(v) for k,v in groups.items()},
                boot=[k for k in groups if not k.endswith(('F','MPC'))],prior=PREVIOUS,novel=PIN,blind=BLIND)
    if seal:
        (dest/'freeze.json').write_text(json.dumps(freeze,indent=2))
        (dest/'checks.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in h.items()))
    return freeze


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','prior','design'):
        p.add_argument(key,type=Path)
    p.add_argument('--weights')
    p.add_argument('--seal',action='store_true')
    f=build(**vars(p.parse_args()))
    print(f['id'],f['counts'])
