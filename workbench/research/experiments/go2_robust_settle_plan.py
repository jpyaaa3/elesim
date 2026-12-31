"""Matched branch starting at XC V2, changing only terminal damping at V3."""
from copy import deepcopy
from random import Random

from .go2_robust_context_plan import _anchors, _case
from .go2_robust_crossed_plan import MIRRORS, FAMILIES
from .go2_robust_varied_plan import _physical
from .go2_robust_phase_pair import BUDGET, SEEDS, PINS, jobs
from ..analysis.go2_robust_acceptance_registry import read, require, checked_path
from ..analysis.go2_robust_compare import matched_pair


def draws(seed,reserve):
    """Different release ticks even when the nominal simulator ignores the world seed."""
    branch=SEEDS.index(seed)
    rng=Random(9351000+seed+100*int(reserve))
    cells=[]
    for m,mirror in enumerate(MIRRORS):
        for side,key in enumerate(mirror):
            lane=(branch+m+side)%2
            low,high=(([7,10,12,15],[8,10,13,15]),([8,9,11,14],[7,11,12,14]))[lane]
            if reserve:
                low=[d+8 for d in low]
                high=[d+8 for d in high]
            rng.shuffle(low)
            rng.shuffle(high)
            for i,family in enumerate(FAMILIES):
                pair=(374-low[i],374+high[i])
                cells.append((key,family,pair,rng.randrange(10**8),rng.randrange(10**8),
                              (10,20,'dynamic')[(m+side+i+branch)%3],
                              ('travel','transfer','brake')[(2*m+side+i+branch)%3]))
    rng.shuffle(cells)
    return cells


def schedule(seed,randomized,initial,cert,reports):
    tag=('dr-' if randomized else 'nominal-')+str(seed)
    rows=[]
    for reserve in (False,True):
        for key,family,stops,world,noise,delay,trigger in draws(seed,reserve):
            first=1000*seed+1300+len(rows)//2
            for shift,n in enumerate(stops):
                base=_case(dict(n=n,seed=world),key,False,noise)
                spec=dict(mode='context',path='/trial/plans/initial.npz',sha256=initial,
                          noise=first,explore=5,occurrence=0)
                slot=len(rows)//2
                base.update(robust=spec,film=False,branch=tag,train_block=0,train_slot=slot,
                            train_budget=BUDGET,train_reserve=reserve,xc_reports=reports)
                c=_physical(base,cert,randomized,family,delay,trigger)
                for sign in (1,-1):
                    name=f'{tag}-settle-p{slot}-s{int(sign>0)}'
                    rows.append(deepcopy(dict(c,name=name,robust=dict(spec,noise=first+shift,sign=sign))))
    require(sum(c['n']+c['tail'] for c in rows if not c['train_reserve'])==BUDGET,
            'different settlement budget')
    return rows


def registered(root,seed):
    parents=jobs(seed,'xc')
    pins={p:PINS[p] for p in parents}
    reports=[read(checked_path(root/p,'checks/training.json',pins[p])) for p in parents]
    require(matched_pair(*reports)==seed,'wrong parent branch')
    cert=_anchors(root)['N-random-X2-DE']['arm_certificate']
    plans=[]
    for parent,report in zip(parents,reports,strict=True):
        stats=report['stats']
        require(stats['steps']==170928 and stats['updates']==stats['update_opportunities']==2,
                'wrong initial training')
        checked_path(root/parent,'results/'+report['role']+'-v2.npz',stats['actor'])
        plans.append(schedule(seed,stats['randomized'],stats['actor'],cert,pins))
    return plans,reports
