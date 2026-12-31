"""Deterministic development and paired PPO inputs. No evaluation rows loaded."""
import argparse
import json
from pathlib import Path
import numpy as np

from .go2_compound_matrix import KEYS, reversals, save, selection, variable, velocity, transitions
from .go2_repair_routes import fixed

SEEDS=(1216111,1216112)
METHODS=('plain','guided')


def teachers():
    for i,key in enumerate(('WQ','WE','A','D','AQ','AE','DQ','DE')):
        yield dict(name='teach-ref-'+key,path='A',key=key,group='teacher',
                   mu=.994,n=384,film=False,seed=1216100+i)
    for i,key in enumerate(('AQ','DE','WE','WQ')):
        yield dict(name='teach-transition-'+key,path='A',key=key,group='teacher',
                   switch=[[183,velocity(key[0]).tolist()]],mu=1.006,n=422,film=False,seed=1216120+i)


def probes(cert):
    for c in reversals('d4'):
        if c['key'] in ('W','S'):
            yield fixed(dict(c,group='flip'),'d4')
    for c in variable('d4'):
        if c['name'].startswith('V1') and c['key'] in ('WQ','AQ','AE','DQ','DE'):
            yield fixed(dict(c,group='V'),'d4')
        if c['name'].startswith('V0') and c['key'] in ('AQ','DE'):
            for mode in ('guard','transfer','landing'):
                yield fixed(dict(c,name=c['name'].replace('d4','d4'+mode),group='V',
                                 lateral_stop=dict(mode=mode,power=2.)),'d4')
    for key in ('AQ','DE','WQ'):
        for zero in (False,True):
            case=dict(key=key,n=342,mu=.996,group='causal',film=False,
                      name=f'causal-{int(zero)}-{key}')
            if key=='DE':
                case.update(dynamic=True,domain='H2',pose='home',arm_certificate=cert,
                            noise_seed=1216280,delay=1,arm_diagnostics=True)
            if zero:
                case['correction']=dict(seed=SEEDS[0],version=0)
            yield fixed(case)
    for key in ('AQ','WE'):
        for kind in ('fixed','sampled'):
            case=dict(key=key,n=344,mu=1.009,group='probe',film=False,name=f'probe-{kind}-{key}')
            if kind=='sampled':
                case['correction']=dict(seed=SEEDS[0],draw=137,explore=True,version=0)
            yield fixed(case)


def braking_probes():
    # The brake is selected using only the last delivered velocity.
    for tag,gain,short in [('lead',.5,False),('fast',0.,True),('both',.5,True)]:
        for v in variable('d5'+tag):
            if v['name'].startswith('V0') and v['key'] in ('AQ','DE','AE','DQ'):
                cfg=dict(mode='transfer',power=2.,landing_gain=gain,short_swing=short)
                yield fixed(dict(v,group='V',lateral_stop=cfg,lateral_limit=.23),'d5')
        for v in reversals('d5'+tag):
            if v['name'].startswith('flip7'):
                cfg=dict(mode='transfer',power=2.,landing_gain=gain,short_swing=short)
                yield fixed(dict(v,group='flip',reverse_stop=cfg),'d5')
    for v in transitions('d5'):
        if (v['name'][:5],v['key']) in {
                ('T03r0','WQ'), ('T02r1','WQ'),('T07r0','WQ'), ('T15r1','WE'),
                ('T00r1','WQ'), ('T01r0','WE'),('T11r1','WE'), ('T19r1','WQ')}:
            yield fixed(dict(v,group='T',film=True),'d5')


def common(i,block,cert):
    # All four arms see identical physical initializations at each update.
    rng=np.random.default_rng(1216930+block*100+i)
    k=('AQ','WQ','DE','AE','WE','DQ','A','D')[i]
    c=dict(key=k,group='train',split='train',n=320+2*i,mu=float(rng.uniform(.951,1.049)),
           pose='home',seed=1216600+i,noise_seed=1216700+10*block+i,
           gain=1.,delay=0,gyro_sigma=0.,push=0.,film=False,dynamic=False,domain='train')
    if i>=6:
        c.update(switch=[[139,velocity(k+'Q').tolist()],[243,velocity(k).tolist()]],n=362+2*i)
    if block==1:
        if i==2:
            c.update(switch=[[151,velocity('AE').tolist()]],n=370)
        if i==4:
            c.update(switch=[[148,[0.,0.,0.]],[292,velocity(k).tolist()]],n=461)
    if block in (2,3):
        c.update(domain='H3' if block==2 else 'H4',train_fraction=.037 if block==2 else .042)
        if block==3:
            c.update(gain=float(rng.uniform(.951,1.025)),delay=int(i%3!=0),
                     gyro_sigma=float(rng.uniform(.004,.012)))
    if block==4:
        if i%3!=1:
            c.update(dynamic=True,arm_certificate=cert,arm_diagnostics=True)
        c.update(push=float(rng.uniform(.24,.48)),gain=float(rng.uniform(.953,1.01)),
                 gyro_sigma=float(rng.uniform(.004,.009)),delay=i%2)
    return c


def training(block,cert):
    for i in range(8):
        case=common(i,block,cert)
        for seed in SEEDS:
            for method in METHODS:
                tag=f'{seed}-{method}'
                corr=dict(seed=seed,version=block-1,explore=True,draw=seed+block*100+i)
                if block>1:
                    corr['weights']=f'/out/train/{tag}-v{block-1}.pt'
                yield fixed(dict(case,name=f'train{block}-{tag}-{i}',correction=corr,
                                 train_method=method))


def screening(measured=False):
    for c in selection('fixed'):
        if not measured:
            yield fixed(dict(c,group='select'),'fixed')
        for seed in SEEDS:
            for method in METHODS:
                tag=f'{seed}-{method}'
                folder='/out/observed/train' if measured else '/out/train'
                cfg=dict(weights=f'{folder}/{tag}-v4.pt',seed=seed,version=4)
                yield fixed(dict(c,name=c['name'].replace('fixed',tag),group='select',
                                 correction=cfg),'trained')


def force_pairs(cert):
    # Include both signs and the kinematically driven arm. Identical draws
    # let the first affected step isolate the wrench from policy feedback.
    for i in (0,1,2,4):
        case=common(i,4,cert)
        for active in (0,1):
            yield fixed(dict(case,group='force_pair',name=f"forcePair-{i}-{active}",
                             push=case['push']*active,film=True))


def restarts(cert):
    """Reproduce the training stop/restart with and without exploration."""
    training_input=common(4,1,cert)
    tests=[fixed(dict(training_input,name='fixed',group='restart'))]
    for i,k in enumerate(('WQ','WE')):
        # Dither both the material and the final release, not just the seed.
        tests.append(fixed(dict(training_input,name='offset'+str(i),key=k,group='restart',
                               mu=(.978,1.024)[i],n=training_input['n']+(3 if i else -3),
                               switch=[[148,[0.,0.,0.]],[292,velocity(k).tolist()]])))
    for c in training(1,cert):
        if c['key']=='WE' and c['train_method']=='plain':
            tests.append(dict(c,name=str(c['correction']['seed']),group='restart'))
    for case in tests:
        limits=(0,6,12) if 'correction' not in case else (6,12)
        for limit in limits:
            cfg=dict(case['event_stop'],catch_limit=limit)
            yield dict(case,name=f"restart-{case['name']}-{limit}",event_stop=cfg,film=True)


def launch_pairs(cert):
    """Forward-only development, with a held-in-place control for each case."""
    for c in screening():
        if c['path']=='fixed' and c['key'].startswith('W'):
            yield c
    for c in restarts(cert):
        if c['event_stop']['catch_limit']==0:
            yield c
    for c in training(1,cert):
        if c['key']=='WE' and c['train_method']=='plain':
            yield c


def launch_tests(cert,confirm=False):
    for base in launch_pairs(cert):
        stop=dict(base['event_stop'],roll_guard=True,catch_limit=0,swing_window=6)
        if confirm:
            stop.update(verify_departure=True)
        prefix='confirm' if confirm else 'launch'
        yield dict(base,name=prefix+'-'+base['name'],event_stop=stop,film=True)


def release_sweep():
    """Dither the two high-speed turning directions around the failed transfer."""
    for key in ('WQ','WE'):
        for i,n in enumerate((343,347,353,357,363,369)):
            c=fixed(dict(group='development',key=key,n=n,mu=(.956,1.022)[i%2],film=True))
            base='sweep-'+key+'-'+str(n)
            for option in ('original','bearing'):
                stop=c['event_stop'].copy()
                if option=='bearing':
                    stop.update(roll_guard=True,swing_window=6,verify_departure=True)
                yield dict(c,name=base+'-'+option,event_stop=stop)


def settle_tests(cert):
    for c in release_sweep():
        if c['name'].endswith('bearing'):
            yield dict(c,name='settle-'+c['name'],event_stop=dict(c['event_stop'],damp=True))
    for c in launch_tests(cert,True):
        yield dict(c,name='settle-'+c['name'],event_stop=dict(c['event_stop'],damp=True))


def mass_release(cert):
    for case in training(2,cert):
        if case['key']!='WQ' or case['train_method']!='plain':
            continue
        # Reproduce each noisy actor and add a zero-residual pair.
        seed=case['correction']['seed']
        yield dict(case,name=f'mass-release-{seed}',group='brake',film=True,
                   event_stop=dict(case['event_stop'],roll_guard=True))
        if seed==SEEDS[0]:
            for guard in (False,True):
                base={k:v for k,v in case.items() if k not in ('correction','train_method')}
                yield dict(base,name=f'mass-release-fixed-{int(guard)}',group='brake',film=True,
                           event_stop=dict(case['event_stop'],roll_guard=guard))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--phase',choices=['development','pretrain','train','restart','observed','launch','confirm','sweep','settle','level'],required=True)
    args=p.parse_args()
    plans=args.root/'plans'
    cert=json.loads((plans/'arm1.json').read_text())[0]['arm_certificate']
    if args.phase=='level':
        save(plans/'level.json',[dict(c,name=c['name'].replace('settle-','level-'),event_stop=dict(c['event_stop'],damp=2.25)) for c in settle_tests(cert)])
        return
    if args.phase=='settle':
        save(plans/'settle.json',settle_tests(cert))
        return
    if args.phase=='sweep':
        save(plans/'sweep.json',release_sweep())
        return
    if args.phase in ('launch','confirm'):
        save(plans/(args.phase+'.json'),launch_tests(cert,args.phase=='confirm'))
        return
    if args.phase=='observed':
        save(plans/'forcePair.json',force_pairs(cert))
        save(plans/'screenObserved.json',screening(True))
        return
    if args.phase=='restart':
        save(plans/'restart.json',restarts(cert))
        save(plans/'massRelease.json',mass_release(cert))
        return
    if args.phase=='development':
        save(plans/'teacher.json',teachers())
        save(plans/'stride4.json',probes(cert))
        save(plans/'single.json',[dict(key=k,name='solo-B-'+k,path='B',film=False) for k in KEYS])
        return
    if args.phase=='pretrain':
        save(plans/'stride5.json',braking_probes())
        save(plans/'screenB.json',[dict(v,group='select') for v in selection('B')])
        return
    for block in range(1,5):
        save(plans/f'train{block}.json',training(block,cert))
    save(plans/'screen.json',screening())


if __name__=='__main__':
    main()
