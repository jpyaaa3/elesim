"""Resolve both failed branches of matched training draws against measured Stand."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .go2_lateral_support import physical
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_acceptance_trials import reference, rescore, stand_window
from .go2_robust_veto_credit import PINS


def settle_limits(s,phases,ref):
    """Use only delivered samples and the previous tick's floor memory."""
    idx=np.flatnonzero(np.isin(phases,['hold','settle']))
    if not len(idx):
        return []
    h=np.flatnonzero(phases=='hold')
    last=int(h[0]) if len(h) else len(phases)-1
    blocked=[]
    for k in idx[idx<=last]:
        require(k>=5,'missing floor memory')
        history=np.clip((15.-s[k-5:k,12:16])/10.,0.,1.)
        memory=np.maximum(0.,(history-.2*np.arange(4,-1,-1)[:,None]).max(axis=0))
        flags=dict(tilt=np.max(abs(s[k,3:5]-ref['rpy'][:2]))>=.035,
                   speed=np.linalg.norm(s[k,6:9])>=.10,
                   load=s[k,12:16].min()<=5.,floor=memory.max()>=.25)
        reasons=[key for key,v in flags.items() if v]
        require(bool(reasons)==(phases[k]=='settle'),f'handoff mismatch at {k} {phases[k]} {reasons} {s[k,3:16]} {memory} {ref["rpy"]}')
        if reasons:
            blocked.append(reasons)
    return blocked


def describe(rows, phases, n, ref, targets, fixed, feedback, nominal):
    stop=rows[n:]
    failures,metrics=physical(stop,ref)
    if len(stop)!=221:
        return dict(full=False, observed=len(stop)-1)
    ready=stop[:,9]>0
    stats,issues=stand_window(ready[1:],0)
    def detail(t):
        return dict(tick=t,phase=str(phases[n+t-1]),
                    cause=[k for k,v in failures.items() if v[t]],
                    rate=stop[t,17:20].tolist(),velocity=stop[t,14:17].tolist(),
                    worst=str(metrics['worst_foot'][t]),xy_mm=float(metrics['max_xy_mm'][t]),
                    joint_deg=float(metrics['max_joint_deg'][t]),
                    loads=stop[t,10:14].tolist())
    start=stats['stable_tick']
    indices=np.flatnonzero(phases[n:]=='hold')
    handoff=None
    if len(indices):
        h=int(indices[0])
        begin=n+h
        require(len(phases)==len(rows)-1,'wrong phase clock')
        active=np.flatnonzero(targets[begin:,14:26].any(1))
        fixed_active=[] if fixed is None else np.flatnonzero(fixed[begin:len(phases),1:].any(1))
        handoff=dict(tick=h,fixed_recorded=fixed is not None, xy_mm=float(metrics['max_xy_mm'][h]),
                     speed=float(metrics['speed_mm_s'][h]),rate=float(metrics['omega_rad_s'][h]),
                     rl_last=h+int(active[-1]) if len(active) else None,
                     fixed_last=h+int(fixed_active[-1]) if len(fixed_active) else None,
                     settle_ticks=int(np.sum(phases[n:begin]=='settle')))
    limits=settle_limits(feedback[n:],phases[n:],nominal)
    return dict(full=True,**stats,handoff=handoff,limits=limits,issues={reason:detail(t) for t,reason in issues},
                last=detail(220 if start is None else start-1) if start!=1 else None)


def pair_result(folder,report,draw,stand):
    def source(name):
        return checked_path(folder,name,report['files'][folder.name+'/'+name])
    raw=[]
    results=[]
    for branch in ('off','on'):
        item=draw[branch]
        name=item['name']
        path=source('results/'+name+'.npz')
        with np.load(path,allow_pickle=False) as z:
            case=json.loads(str(z['case']))
            require(case['split']=='train' and case['robust']['noise']==draw['pair']
                    and case['name']==name and case['n']==item['release'],'wrong trial')
            raw.append({k:z[k] for k in ('rows','write','stand','arm0','history0','mu','servo_gain',
                       'domain_gyro_noise','arm_target','sensor_timestamp','robust_targets') if k in z})
            diag=describe(z['rows'],z['robust_phase'],case["n"],reference(z,case,stand),
                          z['robust_targets'],z.get("settle_trace"),z["robust_feedback"],stand)
        score=rescore(path,case,stand,'training')
        require(score['status']=='FAIL' and score['reason']==item['reason']
                and score['first_violation']==item['violation'],'changed outcome')
        results.append(dict(name=name,reason=item['reason'],violation=item['violation']-case['n'],**diag))
    diff=contrast(*raw,role='training')
    tick=diff['first_write']
    require(tick==draw['motor'] and diff['applied'],'motor mismatch')
    kind='rad' if raw[0]['write'][tick,1]==1 else 'Nm'
    delta=abs(raw[0]['robust_targets'][tick,14:26]-raw[1]['robust_targets'][tick,14:26])
    return dict(job=folder.name,pair=draw['pair'],action=draw['action'],cmd=draw['cmd'],
                motor=tick-case['n'],unit=kind,correction_rad=float(delta.max()),effect=diff,branches=results)


def audit(root):
    pairs=[]
    controls=[]
    for job,pin in PINS.items():
        folder=root/job
        report=read(checked_path(folder,'checks/training.json',pin))
        standfile='src/home_gait/loaded_stand.npz'
        with np.load(checked_path(folder,standfile,report['files'][job+'/'+standfile])) as z:
            stand=dict(z)
        rows=read(folder/'checks/veto-credit.json')['rows']
        names=[r[k]['name'] for r in rows for k in ('on','off')]
        require(sorted(names)==sorted(t['case'] for t in report['trials'] if t['used']),'incomplete roster')
        for r in rows:
            if not (r['on']['passed'] or r['off']['passed']):
                pairs.append(pair_result(folder,report,r,stand))
            for role in ('off','on'):
                item=r[role]
                name='results/'+item['name']+'.npz'
                path=checked_path(folder,name,report['files'][job+'/'+name])
                with np.load(path,allow_pickle=False) as z:
                    case=json.loads(str(z['case']))
                    require(case['split']=='train' and case['robust']['noise']==r['pair']
                            and case['name']==item['name'],'wrong trial roster')
                    data=describe(z['rows'],z['robust_phase'],case["n"],reference(z,case,stand),
                                  z['robust_targets'],z.get("settle_trace"),z["robust_feedback"],stand)
                if data['full']:
                    require(data['stable_tick']==item['stable'] and
                            (not item['passed'] or not data['issues']),'stand mismatch')
                controls.append(dict(job=job,cmd=r['cmd'],party=role,name=item['name'],
                                     pair=r['pair'],action=r['action'],**data))
    (root/'checks/stand-branches.json').write_text(json.dumps(controls,indent=1,allow_nan=False)+'\n')
    return pairs


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    pairs=audit(args.root)
    (args.root/'checks/stand-credit.json').write_text(json.dumps(pairs,indent=2,allow_nan=False)+'\n')
    print(len(pairs),Counter((x['reason'],tuple(x.get('issues',{}).get(x['reason'],{}).get('cause',[])))
                             for p in pairs for x in p['branches']))
