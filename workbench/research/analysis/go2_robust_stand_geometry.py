"""Measure unavoidable foot-placement error and signed drift after final loading."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_stand_deltas import checked_path, read, reference, diagnose, require

LEGS = ('FL','FR','RL','RR')


def bound(feet, target):
    """Any projection of a fixed 3D separation has at most its 3D length."""
    a,b = np.array(list(combinations(range(4),2))).T
    desired = np.linalg.norm(target[a,:2]-target[b,:2],axis=1)
    actual = np.linalg.norm(feet[:,a]-feet[:,b],axis=2)
    deficit = np.maximum(0.,desired-actual)*1000.
    return deficit.max(axis=1)/2, [LEGS[a[i]]+'-'+LEGS[b[i]] for i in deficit.argmax(axis=1)]


def decompose(rows, ref, end=121):
    r = rows[:end+1]
    feet = r[:,44:56].reshape(-1,4,3)
    rot = Rotation.from_euler('xyz',r[:,4:7],degrees=True).inv().as_matrix()
    base = r[:,1:4]
    xyz = np.einsum('tij,tfj->tfi',rot,feet-base[:,None,:])
    xy = (xyz[:,:,:2]-ref['feet'][:,:2])*1000.
    d = np.linalg.norm(xy,axis=2)
    i = int(d[-1].argmax())
    if r[-1,10+i]<=5 or d[-1,i]==0:
        return None
    k = int(np.flatnonzero(r[:,10+i]<=5).max(initial=-1)+1)
    axis = xy[-1,i]/d[-1,i]
    # Exact additive decomposition with post-contact displacement evaluated
    # in the terminal frame. This is a kinematic identity, not a force model.
    def project(x):
        return float(axis@x[:2]*1000.)
    terms = dict(at_load=float(axis@xy[k,i]),foot=project(rot[-1]@(feet[-1,i]-feet[k,i])),
                 translation=project(rot[-1]@(base[k]-base[-1])),
                 rotation=project((rot[-1]-rot[k])@(feet[k,i]-base[k])))
    np.testing.assert_allclose(sum(terms.values()),d[-1,i],rtol=0,atol=1.e-9)
    lower,pairs = bound(feet,ref['feet'])
    require(np.all(lower<=d.max(axis=1)+1.e-9),'impossible lower bound')
    all_loaded = int(np.flatnonzero(r[:,10:14].min(axis=1)<=5).max(initial=-1)+1)
    history = []
    for t in range(90,end+1):
        a,b = (LEGS.index(leg) for leg in pairs[t].split('-'))
        separation = np.linalg.norm(feet[:t+1,a]-feet[:t+1,b],axis=1)
        # Follow the same two feet even when the maximizer changes.
        closing = 500.*float(separation[t]-separation[t-8])
        history.append(dict(tick=t,pair=pairs[t],bound=float(lower[t]),recovery=closing,
                            loaded=bool(r[t,10:14].min()>5.),
                            remaining=float(max(0.,lower[t]-10.))))
    return dict(history=history,leg=LEGS[i],load=k,all_loaded=all_loaded,load_error=float(d[k,i]),
                final_error=float(d[-1,i]),terms=terms,lower=float(lower[-1]),pair=pairs[-1],
                loaded_lower=float(lower[all_loaded]) if all_loaded<=end else None,
                foot_motion=float(1000*np.linalg.norm(feet[-1,i]-feet[k,i])))


def observation(z, n, target):
    # Only delivered samples. No lookahead at physical landing or later contacts.
    log = []
    feedback, stamps, phases = z['robust_feedback'],z['rl_clock'],z['robust_phase']
    for age in (98,100,105,110,115,120):
        k = n+age
        if k>=len(feedback) or phases[k] not in ('settle','hold'):
            continue
        prev = next((j for j in range(k-1,k-4,-1) if np.all(stamps[j,:2]<stamps[k,:2])),None)
        if prev is None or np.min(feedback[[prev,k],12:16])<=12.:
            continue
        foot = feedback[[prev,k],40:].reshape(2,4,3)
        lower, pairs = bound(foot,target)
        log.append(dict(tick=age,stamp=int(stamps[k,0]-n),bound=float(lower.min()),
                        same=pairs[0]==pairs[1],pair=pairs[1]))
    return log


def training(folder):
    reg = read(folder/'checks/training.json')
    def source(path):
        return checked_path(folder,path,reg['files'][folder.name+'/'+path])
    with np.load(source('src/home_gait/loaded_stand.npz')) as s:
        stand = dict(s)
    result = []
    for item in read(folder/'checks/width-forecast.json'):
        with np.load(source('results/'+item['name']+'.npz')) as z:
            c=json.loads(str(z['case']))
            require(c['split']=='train' and c['name']==item['name'],'unexpected training input')
            ref=reference(z,c,stand)
            r=z['rows'][c['n']:]
            row=dict(name=c['name'],passed=item['passed'],reason=item['reason'],command=c['key'])
            if len(r)>121:
                issues=diagnose(r,ref,121)
                require(issues==item['deadline'],'inconsistent deadline')
                row.update(issues=issues,geometry=decompose(r,ref),
                           observed=observation(z,c['n'],stand['feet']))
            result.append(row)
    return result


def audit(root):
    items = read(checked_path(root,'checks/width-preview.json',
                '2714e03f5b1070e6d1efb85914283aa28014cca914a4b734aa0914ad24b4613c'))
    out = []
    for item in items:
        folder = root/item['batch']
        file = checked_path(folder,'results/'+item['name']+'.npz',item['sha'])
        with np.load(file) as z, np.load(folder/'src/home_gait/loaded_stand.npz') as stand:
            c = json.loads(str(z['case']))
            require(c['name']==item['name'] and c['split']=='development','wrong source')
            ref = reference(z,c,stand)
            rows = z['rows'][c['n']:]
            row = dict(item,command=c['key'],ticks=len(rows)-1)
            if len(rows)>121:
                row.update(issues=diagnose(rows,ref,121),geometry=decompose(rows,ref),
                           observed=observation(z,c['n'],stand['feet']))
            out.append(row)
    return out


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--training', action='store_true')
    args=parser.parse_args()
    root = args.root
    if args.training:
        for job in ('zq01','zq02','zq03','zq04'):
            results = training(root/job)
            (root/job/'checks/stand-geometry.json').write_text(json.dumps(results,allow_nan=False)+'\n')
            print(job,len(results),flush=True)
        raise SystemExit(0)
    rows = audit(root)
    (root/'checks/stand-geometry.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    for r in rows:
        if r['reason']=='home100':
            g=r['geometry']
            print(r['name'],r['command'],g['leg'],g['load'],g['all_loaded'],
                  [round(v,2) for v in [g['load_error'],*g['terms'].values(),g['final_error'],
                                        g['loaded_lower'],g['lower']]],g['pair'])
