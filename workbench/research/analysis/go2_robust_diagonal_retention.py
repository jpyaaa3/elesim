"""Audit the contact already confirmed when the diagonal partner starts moving."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_lift_audit import lifts


from ..experiments.go2_robust_retention import margin, LEG_ORDER


def retention(z,c,stand):
    # Replay approval against delivered samples before looking at synchronized force.
    audit=lifts(z,c)
    first=[a for a in audit if a['step']==1 and a['approved'] and len(a['done'])==1]
    if not first:
        return None
    require(len(first)==1,'multiple second swings')
    event=first[0]
    toe=event['done'][0]
    k=c['n']+event['tick']
    stamp=int(z['rl_clock'][k,1])
    joints=int(z['rl_clock'][k,0])
    force=z['rows'][:,10+toe]
    delivered=z['robust_feedback'][:,12+toe]
    require(force[stamp]==delivered[k] and delivered[k]>5.,'unverified bearing toe')
    # A loss at k cannot be attributed to the step-one command at k.
    sample=force[k:k+9]
    missing=np.flatnonzero(sample<=5.)
    longest=max((len(t) for t in np.split(missing,np.flatnonzero(np.diff(missing)>1)+1)),default=0)
    gap=np.flatnonzero(force[stamp+1:k+1]<=5.)
    prior=int(z['landing_log'][z['landing_log'][:,0]==k,2].item())
    require(prior<stamp,'stale transfer')
    obs=z['robust_feedback']
    phase=z['robust_phase']
    ztoe=obs[k,42+3*toe]
    dz=ztoe-obs[k-1,42+3*toe]
    rates=obs[k,9:11]
    decision,=[row for row in z['landing_log'] if row[0]==k and row[4]==1]
    pre=z['stand'].reshape(4,3)-stand['joints'][LEG_ORDER].reshape(4,3)
    model=margin(obs[k,16:28],obs[k,3:6],pre,stand['kp'][LEG_ORDER].reshape(4,3),decision)
    return dict(model=model,k=k-c['n'],leg=event['leg'],toe=toe,diagonal=toe+event['leg']==3,
                delay=k-stamp,foot_delay=k-joints,prior=float(force[prior]),
                received=float(delivered[k]),now=float(sample[0]),fresh_foot=joints>int(z['rl_clock'][k-1,0]),
                rising_mm=float(dz*1000.),gyro=rates.tolist(),lost_in_delay=bool(len(gap)),
                lost_at_issue=bool(sample[0]<=5.),first=int(missing[0]) if len(missing) else None,
                consecutive=longest,samples=len(sample),load=sample.tolist(),
                continuous=bool(len(phase[k:k+8])==8 and np.all(phase[k:k+8]==phase[k])))


def training(folder):
    reg=read(folder/'checks/training.json')
    rows=[]
    with np.load(checked_path(folder,'src/home_gait/loaded_stand.npz',reg['files'][folder.name+'/src/home_gait/loaded_stand.npz'])) as raw:
        stand=dict(raw)
    for draw in read(folder/'checks/veto-credit.json')['rows']:
        for choice in ('off','on'):
            item=draw[choice]
            rel='results/'+item['name']+'.npz'
            sha=reg['files'][folder.name+'/'+rel]
            with np.load(checked_path(folder,rel,sha)) as raw:
                z={key:raw[key] for key in ('case','stand','rows','robust_feedback','rl_clock','landing_log','robust_phase')}
            c=json.loads(str(z['case']))
            require(c['split']=='train' and c['name']==item['name'] and c['n']==item['release'],'wrong training split')
            rows.append(dict(name=c['name'],key=c['key'],passed=item['passed'],reason=item['reason'],
                             effect=retention(z,c,stand),sha=sha))
    require(len(rows)==128,'incomplete')
    return rows


def public(root):
    rows=[]
    for item in read(checked_path(root,'checks/width-preview.json','2714e03f5b1070e6d1efb85914283aa28014cca914a4b734aa0914ad24b4613c')):
        with np.load(root/item['batch']/'src/home_gait/loaded_stand.npz') as raw:
            stand=dict(raw)
        with np.load(checked_path(root/item['batch'],'results/'+item['name']+'.npz',item['sha'])) as raw:
            z={key:raw[key] for key in ('case','stand','rows','robust_feedback','rl_clock','landing_log','robust_phase')}
        c=json.loads(str(z['case']))
        require(c['split']=='development','unexpected split')
        rows.append(dict(name=item['batch']+'-'+c['name'],key=c['key'],passed=item['passed'],reason=item['reason'],
                         effect=retention(z,c,stand),sha=item['sha']))
    return rows


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    for folder in [root]+[root/f'zq0{i}' for i in range(1,5)]:
        rows=public(root) if folder==root else training(folder)
        (folder/'checks/diagonal-retention.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
        print(folder.name,Counter((r['reason'],r['effect']['diagonal'] if r['effect'] else None) for r in rows),flush=True)
