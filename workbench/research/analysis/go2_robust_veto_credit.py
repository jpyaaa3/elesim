"""Audit first-transfer cancellations and paired rewards on registered training data."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require, digest
from .go2_robust_acceptance_trials import rescore
from .go2_robust_lift_audit import lifts
from ..experiments.go2_robust_context import head, load, matched
from ..experiments.go2_robust_phase_pair import PINS
from ..experiments.go2_robust_reward import contact_motion


def rotation_cost(brake):
    """Isolate changes to the existing capped terminal cost, preserving the clip."""
    require(len(brake)==221 and not brake[:-1,56:59].any(), 'not a full stop')
    yaw=np.unwrap(np.deg2rad(brake[:,6]))
    rolling=float(abs(yaw[48:]-yaw[:-48]).max())
    aligned=float(abs(np.diff(np.rad2deg(np.unwrap(np.deg2rad(brake[::48,6]))))).max())
    travel=np.linalg.norm(brake[:,1:3]-brake[0,1:3],axis=1).max()
    other=float(travel/.15+contact_motion(brake).max()/.01)
    old=min(20.,other+rolling/.25)
    scales=dict(aligned_rad=np.deg2rad(aligned),rolling_deg=np.rad2deg(rolling),aligned_deg=aligned)
    return dict(rolling_deg=float(np.rad2deg(rolling)),aligned_deg=aligned,
                clipped=[k for k,v in scales.items() if other+v/.25>=20.],
                delta={k:float(.14*(old-min(20.,other+v/.25))) for k,v in scales.items()})


def event(events):
    first=[e for e in events if e['step']==1 and len(e['done'])==1]
    if not first:
        return None
    return dict(tick=first[0]['tick'], rejected=not first[0]['approved'],
                cancellations=sum(not e['approved'] for e in first),
                started=first[-1]['approved'], loss=first[-1]['first_loss'] if first[-1]['approved'] else None)


def before_check(values, motor):
    return all(x['event'] is not None and motor < x['event']['tick']+x['release']
               for x in values)


def scan(root,job,refit=None):
    folder=root/job
    reg=read(checked_path(folder,'checks/training.json',PINS[job])) if refit is None else refit
    def source(name):
        return checked_path(folder,name,reg['files'][job+'/'+name])
    cases={c['name']:c for c in read(source('plans/'+job+'.json'))}
    with np.load(source('src/home_gait/loaded_stand.npz'),allow_pickle=False) as ref:
        stand=dict(ref)
    if refit is not None:
        old=load(folder/'plans/initial.npz',reg['refit']['from_sha256'])[0]
        new=load(folder/'results'/(reg['role']+'-v3.npz'),reg['stats']['actor'])[0]
    pairs=defaultdict(list)
    for t in reg['trials']:
        if not t['used'] or (refit is not None and t['block']!=2):
            continue
        c=cases[t['case']]
        require(c['split']=='train' and not t['budget_cut'] and digest(c)==t['registration_sha256'],
                'unexpected training trace')
        key='results/'+t['case']
        with np.load(source(key+'.credit.npz'), allow_pickle=False) as z:
            pairs[c['robust']['noise']].append((c,dict(z),source(key+'.npz')))
    rows=[]
    for noise,pair in pairs.items():
        effects=[]
        require(len(pair)==2 and matched([(c,d) for c,d,_ in pair],effects=effects)[1]==['',''],
                'unverified pair')
        values=[]
        for c,credit,file in pair:
            idx=int(credit['experiment'][0])
            opt=credit['options'][idx]
            with np.load(file,allow_pickle=False) as z:
                outcome=event(lifts(z,c))
                brake=z['rows'][c['n']:]
                rotation=rotation_cost(brake) if len(brake)==221 else None
            score=rescore(file,c,stand,'training')
            if rotation is not None:
                require(abs(rotation['aligned_deg']-score['brake_net_deg'])<1.e-9,'yaw mismatch')
            values.append(dict(name=c['name'],selected=int(opt[2]),value=float(credit['returns'][idx]),
                               rotation=rotation,
                               peak_mm=score.get('brake_peak_mm'),slip_mm=score.get('brake_slip_mm'),
                               yaw_deg=score.get('brake_net_deg'),stable=score.get('stable_tick'),
                               event=outcome,passed=score['status']=='PASS',reason=score['reason'],
                               violation=score['first_violation'],release=c['n']))
        left,right=sorted(values,key=lambda v:v['selected'])
        require((left['selected'],right['selected'])==(0,1),'missing side')
        early=before_check(values,effects[0]['motor'])
        rows.append(dict(job=job,pair=noise,cmd=c['key'],action=effects[0]['target'],
                         gain=right['value']-left['value'],motor=effects[0]['motor'],
                         before_check=early,off=left,on=right))
        if refit is not None:
            obs=opt[7:]
            h=head(int(opt[1]),obs)
            rows[-1].update(head=h, v2=bool(old[h]@obs>0), v3=bool(new[h]@obs>0))
    expected=reg['stats']['valid'] if refit is None else 2*len(reg['refit']['effects'])
    require(len(rows)*2==expected,'incomplete pair ledger')
    return rows


def outcome_credit(rows):
    """Compare only branches at the recorded draw, never extrapolate to a rollout."""
    counts=Counter()
    for r in rows:
        diff=int(r['on']['passed'])-int(r['off']['passed'])
        counts['pairs']+=1
        counts['distinct_outcomes']+=bool(diff)
        counts['reward_agrees']+=diff*r['gain']>0
        counts['reward_conflicts']+=diff*r['gain']<0
        if 'v2' in r:
            change=int(r['v3'])-int(r['v2'])
            counts['changed']+=bool(change)
            counts['recovered']+=change*diff>0
            counts['lost']+=change*diff<0
    return counts


def cost_delta(sample,mode):
    if mode!='separate':
        return sample['rotation']['delta'][mode]
    # Same maximum penalty, without letting yaw erase the other two gradients.
    distance=sample['peak_mm']/150.
    slip=sample['slip_mm']/10.
    old=min(20.,distance+slip+np.deg2rad(sample['rotation']['rolling_deg'])/.25)
    new=(min(5.,distance)+min(5.,slip)+min(10.,np.log1p(sample['yaw_deg']/.25)))
    return float(.14*(old-new))


def rotation_summary(rows, mode):
    counts=Counter()
    for r in rows:
        left,right=r['off'],r['on']
        if left['rotation'] is None or right['rotation'] is None:
            counts['incomplete_pair']+=1
            continue
        counts['full']+=1
        gain=r['gain']
        if mode!='original':
            gain+=cost_delta(right,mode)-cost_delta(left,mode)
            if mode!='separate':
                counts['both_clipped']+=all(mode in x['rotation']['clipped'] for x in (left,right))
        counts['reversed']+=bool(gain*r['gain']<0)
        counts['pass_conflict']+=bool(gain*(int(right['passed'])-int(left['passed']))<0)
        for metric in ('yaw_deg','peak_mm','slip_mm'):
            counts[metric]+=bool(gain*(right[metric]-left[metric])<0)
    return counts


def summary(rows):
    changes=[]
    counts=Counter()
    for r in rows:
        for x in (r['off'],r['on']):
            k='unreached' if not x['event'] else 'cancel' if x['event']['rejected'] else 'allow'
            counts[k]+=1
            counts[k+'_pass']+=int(x['passed'])
        if not r['before_check']:
            continue
        left,right=r['off'],r['on']
        delta=int(right['event']['rejected'])-int(left['event']['rejected'])
        if delta:
            changes.append(dict(pair=r['pair'],cmd=r['cmd'],action=r['action'],
                                reward_for_avoiding=-delta*r['gain'],
                                pass_for_avoiding=-delta*(int(right['passed'])-int(left['passed']))))
    return dict(counts=counts,changes=changes,credit=outcome_credit(rows))


def phase_reports(root, seed):
    from .go2_robust_brake_refit import _one
    from .go2_robust_compare import matched_pair
    from ..experiments.go2_robust_phase_pair import registered, jobs
    plans,parents=registered(root,seed)
    reports={}
    for job,plan,parent,prior in zip(jobs(seed,'zq'),plans,jobs(seed,'xc'),parents,strict=True):
        report=_one(root/job,plan,parent,prior,phase=True)
        require(digest(report)==digest(read(root/job/'checks/training.json')), 'refit mismatch')
        reports[job]=report
    require(matched_pair(*reports.values())==seed,'unmatched refits')
    return reports


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--phase-seed',type=int,choices=(1216201,1216202))
    args=cli.parse_args()
    reports=phase_reports(args.root,args.phase_seed) if args.phase_seed else dict.fromkeys(PINS)
    for job,report in reports.items():
        rows=scan(args.root,job,report)
        result=summary(rows)
        if report is not None:
            require(result['credit']['changed']==report['refit']['training_shadow']['changed'],
                    'different actions at the same registered observation')
        result['rotation']={mode:rotation_summary(rows,mode) for mode in
                            ('original','aligned_rad','rolling_deg','aligned_deg','separate')}
        out=args.root/job/'checks/veto-credit.json'
        out.write_text(json.dumps(dict(rows=rows,**result),indent=1,allow_nan=False)+'\n')
        print(job,result['counts'],len(result['changes']),flush=True)
