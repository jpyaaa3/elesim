"""Separate fixed landing changes from residual effects on disclosed command switches."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_switch_pair import registration

ORIGINAL='70e27004280e638fbe8a168ae501d3164c789171c66bae3b879ce563bfd9239f'


def carry_ticks(rows,start):
    """Replay the same requests from zero, isolating persistence of the limiter state."""
    if not start or not len(rows):
        return 0
    previous=np.zeros(12)
    for i,row in enumerate(rows):
        if (start+i)%2==0:
            previous=np.clip(np.clip(row[2:14],-.04,.04),previous-.01,previous+.01)
        if np.max(abs(previous-row[14:26]))<=1.e-12:
            return i
    return len(rows)


def segments(case,raw):
    n=case.get('n',350)
    boundaries=[0]+[tick for tick,_ in case.get('switch',[])]+[n,n+220]
    writes=raw['robust_targets']
    report=[]
    for start,end in zip(boundaries,boundaries[1:]):
        rows=writes[start:end]
        action=rows[:,14:26]
        choices=raw['rl_options']
        event=(choices[:,0]>=start)&(choices[:,0]<end)
        nonzero=np.flatnonzero(action.any(1))
        report.append(dict(start=start,end=end,ticks=len(action),carry_ticks=carry_ticks(rows,start),choices=int(event.sum()),
                           active_ticks=int(len(nonzero)),first_active=start+int(nonzero[0]) if len(nonzero) else None,
                           peak_rad=float(abs(action).max(initial=0.))))
    return report


def lifts(raw, *, veto_retry=False):
    """These controls have direct, delay-free observations on every physics tick."""
    events=[]
    pending=None
    load=raw['rows'][:,10:14]
    for row in raw['landing_log']:
        tick,stamp,prior,leg,step,mask,fresh,allowed=map(int,row[:8])
        done=[i for i in range(4) if mask&(1<<i)]
        require(done and leg not in done and step in (0,1) and tick==stamp==prior+1 and fresh,
                'unexpected admission clock')
        old=load[prior,done].min()
        now=load[tick,done].min()
        np.testing.assert_allclose(row[8:],[old,now,max(0.,now)],rtol=1.e-6,atol=1.e-7)
        supports=np.delete(load[tick],leg)
        expected=supports.min()>5. and (not step or old>5.)
        if veto_retry:
            # A failed step-one transfer leaves this same foreleg pending.
            # The retry must already have two fresh loads at step zero.
            if leg not in (0,1) or done!=[3-leg]:
                pending=None
            elif step:
                pending=None if expected else leg
            elif pending==leg:
                expected=expected and old>5.
        require(bool(allowed)==expected,'unexplained guard decision')
        future=np.delete(load[tick+1:tick+6],leg,axis=1)
        events.append(dict(tick=tick,leg=leg,step=step,allowed=bool(allowed),
                           support_min_N=float(supports.min()),
                           next_min_N=float(future.min()) if len(future)==5 else None))
    return events


def audit(folder):
    root=folder.parent
    former=root/'cr01'
    log=checked_path(former,'logs/cr01.outputs',ORIGINAL)
    hashes={file:sha for sha,file in (line.split() for line in log.read_text().splitlines())}
    parents,plan=registration(folder)
    records=read(folder/'checks/switch.json')
    require(records['plan']==fingerprint(folder/'plans/cr02.json') and len(records['rows'])==18,
            'wrong comparison')
    with np.load(former/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        stand=dict(z)
    output=[]
    for i,(case,record) in enumerate(zip(parents,records['rows'],strict=True)):
        require(record['condition']==case['parent'],'wrong order')
        name='results/'+case['name']+'.npz'
        path=checked_path(former,name,hashes[name])
        before=rescore(path,case,stand,'zero')
        with np.load(path,allow_pickle=False) as z:
            old=dict(z)
        row=dict(case=record['condition'],group=case['group'],original=before['status'])
        for c in plan[i*3:i*3+3]:
            role=c['name'].split('--')[-1]
            score=record['scores'][role]
            m=score['motion']
            require(all(m[key]==before[key] for key in ('environment_hash','initial_hash','command_hash')),
                    'different starting state or inputs')
            trace=checked_path(folder,'results/'+c['name']+'.npz',score['sha256'])
            with np.load(trace,allow_pickle=False) as z:
                raw=dict(z)
            sections=segments(c,raw)
            if role=='off':
                require(not any(s['active_ticks'] for s in sections),'residual leaked')
                effect=contrast(old,raw,role='fixed')
                k=effect['first_write']
                if k is not None:
                    require(k>=case.get('n',350) and effect['next_tick'],'unexpected baseline change')
            else:
                effect=score['effect']
            row[role]=dict(pass_gate=score['passed'],cause=m['reason'],first=m['first_violation'],
                           stable=m.get('stable_tick'),roll=m['roll'],pitch=m['pitch'],
                           tracking_error=m.get('tracking_error'),effect=effect,segments=sections,lifts=lifts(raw))
        output.append(row)
    return output


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    result=audit(folder)
    (folder/'checks/attribution.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for x in result:
        print(x['case'],*(str(x[k]['effect']['first_write'])+'/'+(x[k]['cause'] or 'PASS')
                         for k in ('off','nominal','dr')))
