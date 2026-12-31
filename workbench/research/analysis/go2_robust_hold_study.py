"""Public paired credit for the final horizontal brake with an active arm."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from ..experiments import go2_robust_hold_policy as hold
from .go2_robust_rail import audit_arm, certify, fingerprint, plan as rail_plan, read, require, scenario
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_trials import reference, stand_window
from .go2_robust_stand_deltas import conditions, diagnose


def settling(rows, release, ref):
    """Keep incomplete trials visible without crediting a shortened hold."""
    tail=rows[release+1:]
    require(len(tail)<=220, 'post-stop samples beyond deadline')
    if len(tail)<220:
        return dict(complete=False, observed=len(tail))
    # First required tick of the final continuous second is release + 121.
    misses=diagnose(tail,ref,120)
    last={}
    for key,(values,op,limit) in conditions(tail,ref).items():
        bad=np.flatnonzero(~op(values,limit))
        last[key]=int(bad[-1])+1 if bad.size else 0
    hold,issues=stand_window(tail[:,9].astype(bool),release)
    require(hold['final_hold']==220-max(last.values()),'inconsistent settling time')
    return dict(complete=True, last_failed_tick=last, misses121=misses,
                speed121_mm_s=float(1000*np.linalg.norm(tail[120,14:17])),
                issues=issues, **hold)


def plan(folder,stage=False):
    require(folder.name=='hd01','unknown hold study')
    parent=folder.parent/'ra01'
    base=rail_plan(parent)
    require(read(parent/'plans/ra01.json')==base,'changed warm start')
    with hold.rail.active():
        w,v,k=hold.ctx.load(parent/'plans/initial.npz',base[0]['robust']['sha256'])
    path=folder/'plans/initial.npz'
    with hold.active():
        if stage and not path.exists():
            hold.ctx.save(path,hold.expand(w),hold.expand(v),k)
        digest=fingerprint(path)
        a,b,n=hold.ctx.load(path,digest)
        require(n==k and np.array_equal(a,hold.expand(w)) and np.array_equal(b,hold.expand(v)),
                'wrong hold warm start')
    cert=certify()
    out=[]
    for slot in range(32):
        key=('WQ','WE','SQ','SE','AQ','DE','AE','DQ')[slot%8]
        seed=214500+slot
        case=scenario(cert,key,slot,seed,switch=False)
        case.update(branch='hold-2145',train_block=0,train_slot=slot,train_reserve=slot>=16,
                    train_budget=27840,split='train')
        for sign in (1,-1):
            spec=dict(mode='context',path='/trial/plans/initial.npz',sha256=digest,explore=7,
                      occurrence=0,noise=seed,sign=sign)
            out.append(dict(case,robust=spec,name=f'hold-2145-b0-p{slot}-s{int(sign>0)}'))
    return out


def audit(folder):
    cases=plan(folder)
    result=audit_arm(folder,cases,hold.active,-10)
    rows=result['rows']
    with np.load(folder/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
        stand=dict(z)
    contrasts=[]
    for i in range(0,len(rows),2):
        runs=[]
        for row in rows[i:i+2]:
            with np.load(folder/'results'/(row['name']+'.npz'),allow_pickle=False) as z:
                raw=dict(z)
            case=json.loads(str(raw['case']))
            row['settling']=settling(raw['rows'],case['n'],reference(raw,case,stand))
            choice=raw['rl_options']
            events=choice[choice[:,1]==7]
            if not len(events):
                continue
            require(len(events)==1,'repeated hold decision')
            tick=int(events[0,0])
            require(raw['robust_phase'][tick]=='hold','early intervention')
            runs.append((int(events[0,2]),tick,raw,row))
        if len(runs)!=2:
            continue
        (off,t,x,a),(on,u,y,b)=sorted(runs,key=lambda r:r[0])
        require((off,on)==(0,1) and t==u,'unmatched assignment')
        effect=contrast(y,x,role='training')
        if effect['first_write'] is not None:
            require(effect['first_write']>=t and effect['next_tick'],'unexpected state transition')
        contrasts.append(dict(slot=i//2,key=cases[i]['key'],tick=t,effect=effect,
                              before=a['passed'],after=b['passed']))
    result['contrasts']=contrasts
    return result


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    folder=cli.parse_args().folder
    (folder/'checks/hold.json').write_text(json.dumps(audit(folder),indent=2,allow_nan=False)+'\n')
