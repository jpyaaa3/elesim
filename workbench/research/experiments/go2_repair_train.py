"""One complete version update, after single-environment on-policy episodes.

The paired arms have exactly the same plant configurations and random draws.
No teacher material is used when sampling actions or reloading for evaluation.
"""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .go2_repair_learning import CorrectionPPO,rollout
    from .go2_repair_reward import speeds
else:
    from go2_repair_learning import CorrectionPPO,rollout
    from go2_repair_reward import speeds


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def results(raw,c):
    n=c['n']
    r=raw['rows']
    v=speeds(r)
    fail=str(raw['fault'])
    home=r[n+1:,9].astype(bool)
    tracking=True
    intervals=[]
    cuts=[0]+[t for t,_ in c.get('switch',[])]+[n]
    for a,b in zip(cuts,cuts[1:]):
        if b>len(v):
            tracking=False
            continue
        cmd=r[a,56:59]
        u=cmd!=0
        mean=v[b-50:b].mean(0)
        error=abs(mean[u]/cmd[u]-1.)
        tracking=tracking and bool(np.all(error<=.1))
        if not cmd[2]:
            tracking=tracking and bool(abs(v[b-50:b,2]).mean()<=.08)
        if not u.any():
            tracking=tracking and bool(r[b-49:b+1,9].all())
        intervals.append(dict(request=cmd.tolist(),actual=mean.tolist(),max_error=float(error.max(initial=0.))))
    end=bool(len(home)>=100 and home[-100:].all() and home[np.flatnonzero(home)[0]:].all())
    ok=bool(not fail and tracking and end and abs(r[:,4:6]).max()<=10 and not np.any(r[:,7:9]))
    return dict(stable_train=ok,home=end,fault=fail,tracked=tracking,intervals=intervals)


def inspect_case(raw,c):
    if json.loads(str(raw['case']))!=c or not raw['boot'] or len(raw['attempts']):
        raise ValueError('Unpaired input or solver activity')
    if raw['prep'].any() or raw['boundary'].any() or np.any(raw['source']!=[2,0,-1,-1,-1,0,0]):
        raise ValueError('Solver dependency')
    if not np.all(raw['write'][:,0]==1) or not np.allclose(raw['mu'],.8*c['mu']):
        raise ValueError('Incorrect motor or material state')
    if c.get('dynamic') and ('arm_measured' not in raw or not raw['arm_tracking_ok']):
        raise ValueError('Missing arm evidence')
    if c.get('domain') in ('H3','H4') and not json.loads(str(raw['domain_live_links'])):
        raise ValueError('Missing mass change')
    if c.get('delay') and 'domain_sensed' not in raw:
        raise ValueError('Missing delivery trace')
    if c.get('push') and len(raw['rows'])>111 and not raw['domain_force'].size:
        raise ValueError('Missing disturbance')
    if c.get('gain',1.)!=1. and not raw['servo_gain'].size:
        raise ValueError('Missing servo measurement')
    if int(raw['draw_version'])!=c['correction']['version']:
        raise ValueError('Wrong actor version')


def update(plan,out,teacher_file,plan_hash):
    guide=json.loads(teacher_file.read_text())
    out=Path(out)
    ck=out/'train'
    ck.mkdir(exist_ok=True)
    groups=defaultdict(list)
    identical=defaultdict(list)
    for c in plan:
        cfg=c['correction']
        seed,arm=cfg['seed'],c['train_method']
        if c['split']!='train' or arm not in ('guided','plain'):
            raise ValueError('Invalid update source')
        groups[(seed,arm)].append(c)
        pair={k:v for k,v in c.items() if k not in ('name','train_method','correction')}
        identical[(seed,cfg['draw'])].append(pair)
    if (len(groups)!=4 or any(len(g)!=8 for g in groups.values())
            or any(len(v)!=2 or v[0]!=v[1] for v in identical.values())):
        raise ValueError('Unbalanced training controls')
    for (seed,method),cases in groups.items():
        cfg=cases[0]['correction']
        version=cfg['version']
        label=f'{seed}-{method}-v{version+1}'
        destination=ck/(label+'.pt')
        if destination.exists():
            old=CorrectionPPO.load(destination,resume=False)
            if old.metadata.get('plan')!=plan_hash:
                raise ValueError('Cannot resume a different study')
            continue
        if version:
            agent=CorrectionPPO.load(Path(cfg['weights']))
            if agent.metadata['method']!=method or agent.seed!=seed or agent.version!=version:
                raise ValueError('Training continuation mismatch')
        else:
            agent=CorrectionPPO(seed)
        episodes=[]
        summary=[]
        for case in cases:
            path=out/(case['name']+'.npz')
            with np.load(path,allow_pickle=False) as raw:
                inspect_case(raw,case)
                ep,extra=rollout(raw,case['n'],guide if method=='guided' else {})
                episodes.append(ep)
                summary.append(dict(name=case['name'],sha256=fingerprint(path),**results(raw,case),
                                    samples=len(ep.rewards),reward=float(ep.rewards.sum()),
                                    teacher=float(extra.sum())))
        reference=torch.from_numpy(np.concatenate([ep.obs for ep in episodes]))
        with torch.no_grad():
            before=agent.actor(reference).tanh()
        record=agent.update(episodes)
        with torch.no_grad():
            after=agent.actor(reference).tanh()
            effect=(after-before).abs().amax(0).tolist()
        agent.metadata.update(plan=plan_hash,method=method,episodes=summary,update=record,
                              teacher_hash=fingerprint(teacher_file) if method=='guided' else None,
                              change=effect)
        agent.save(destination)
        restored=CorrectionPPO.load(destination,resume=False)
        with torch.no_grad():
            torch.testing.assert_close(restored.actor(reference).tanh(),after,rtol=0.,atol=0.)
        report=dict(agent.metadata,sha256=fingerprint(destination))
        destination.with_suffix('.json').write_text(json.dumps(report,indent=1,allow_nan=False))
        print('PPO',label,record,'effect',effect,'passed',sum(x['stable_train'] for x in summary),
              'teacher',sum(x['teacher'] for x in summary),flush=True)
