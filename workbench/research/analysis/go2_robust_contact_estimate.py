"""Estimate *current* missing support from delayed observations and past PD commands.

Only a shadow evaluator. The physical sample at k labels the estimate and never
enters its features. No next-tick labels or uncommitted writes enter the model.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from scipy.spatial.transform import Rotation

from .go2_robust_support_forecast import fit, checked_path, read, require
from ..experiments.go2_robust_control import LEG_ORDER

PINS={'zq01':'44e0286a601a64fe8fe1595f3eabb99e3ffc14b4750bfe6acd231fc718948b9d',
      'zq03':'e250ecc443968671fc6d99916012145de3ecc96ed068e7b90274670cb5562ce7',
      'ur01':'35c543520d31086238371637b689c46dad231735d2f08d225bb9b161e8cd7791'}


def inputs(obs,clock,write,k):
    require(np.all(k>=5) and np.all(write[k-1,1]==1) and np.all(write[k-2,1]==1),
            'need two past position writes')
    x=obs[k]
    age=k[:,None]-clock[k]
    require(np.all((age>=0)&(age<=2)),'bad clocks')
    p=np.maximum(x[:,12:16],0.)
    side=np.array([1.,-1.,1.,-1.])
    fore=np.array([1.,1.,-1.,-1.])
    ones=np.ones_like(p)
    common=[ones*fore,ones*age[:,1:2],ones*age[:,:1],ones*age[:,3:4],x[:,9:10]*side,
            x[:,10:11]*fore,ones*x[:,8:9]*10.,p.sum(1,keepdims=True)*ones/200.]
    for t in range(4):
        loads=np.maximum(obs[k-t,12:16],0.)
        common.extend([loads/50.,np.log1p(loads/5.),loads[:,::-1]/50.])
    z=1000.*x[:,42:52:3]
    h=z-z.min(axis=1,keepdims=True)
    common.extend([h,z-20.,z-1000.*obs[k-1,42:52:3]])
    # World vertical row of the same Jacobian used by _reaction_torque.
    q=x[:,16:28][:,LEG_ORDER].reshape(-1,4,3)
    dq=x[:,28:40][:,LEG_ORDER].reshape(-1,4,3)
    a,b,c=np.moveaxis(q,2,0)
    up=Rotation.from_euler('xyz',x[:,3:6]).as_matrix()[:,2,:]
    ux,uy,uz=(up[:,i:i+1] for i in range(3))
    d=.213*(np.cos(b)+np.cos(b+c))
    f=-.213*(np.sin(b)+np.sin(b+c))
    lateral=np.sin(a)*uy-np.cos(a)*uz
    j=np.stack([(d*np.cos(a)-.0955*side*np.sin(a))*uy+(.0955*side*np.cos(a)+d*np.sin(a))*uz,
                -d*ux+f*lateral,-.213*(np.cos(b+c)*ux+np.sin(b+c)*lateral)],axis=2)
    rate=(j*dq).sum(2)
    common.extend([10.*rate,10.*(rate+x[:,8:9]),np.abs(rate)*10.])
    control=[]
    for t in (1,2):
        error=write[k-t,7:].reshape(-1,4,3)-q
        drop=-(j*error).sum(2)*1000.
        control.extend([drop,drop*age[:,1:2],drop.mean(axis=1,keepdims=True)*ones,
                        (j*(6.*dq-90.*error)).sum(2)/(1.e-6+(j*j).sum(2))/50.])
    return np.stack(common,axis=2),np.stack(common+control,axis=2)


def support_only(phases,k):
    """The first placement tick is a tentative, zero-weight toe selection."""
    names=np.array(['place_FL','place_FR','place_RL','place_RR'])
    actual=(phases[k-1]==phases[k-2])
    return ~(actual[:,None] & (phases[k-1,None]==names))


def collect(folder,extra=None,*,exclude_swing=False):
    manifest=checked_path(folder,'logs/'+folder.name+'.outputs',PINS[folder.name])
    files={p:h for h,p in (line.split() for line in manifest.read_text().splitlines())}
    batches=[]
    tests=[]
    for case in read(folder/'plans'/(folder.name+'.json')):
        if case['train_reserve']:
            continue
        path='results/'+case['name']+'.npz'
        with np.load(checked_path(folder,path,files[path])) as z:
            c=json.loads(str(z['case']))
            require(c['split']=='train' and c['name']==case['name'],'wrong split')
            clock,obs,write,r,log=(z[k] for k in ('rl_clock','robust_feedback','write','rows','landing_log'))
            phases=z['robust_phase']
        np.testing.assert_allclose(obs[:,12:16],r[clock[:,1],10:14],atol=1.e-5)
        k=np.arange(c['n']+30,min(len(write),c['n']+121))
        k=k[(write[k-1,1]==1)&(write[k-2,1]==1)]
        if not len(k):
            continue
        xs=inputs(obs,clock,write,k)
        if extra is not None:
            xs=(xs[0],extra(obs,clock,write,k))
        mask=(obs[k,12:16]>5.) & (clock[k,1:2]<k[:,None])
        y=r[k,10:14]<=5.
        train_mask = mask & support_only(phases,k) if exclude_swing else mask
        batches.append((*[x[train_mask] for x in xs],y[train_mask].astype(int)))
        for event in log:
            t,stamp,_,leg,step,done,_,approved=map(int,event[:8])
            if step!=1 or not approved or t==stamp:
                continue
            require(t in k and stamp==clock[t,1],'missing position history')
            idx=int(np.searchsorted(k,t))
            keep=np.arange(4)!=leg
            require(mask[idx,keep].all(),'unsupported veto bypass')
            tests.append((case['name'],t-c['n'],done.bit_count(),bool(y[idx,keep].any()),
                          xs[0][idx,keep],xs[1][idx,keep]))
    return tuple(np.concatenate(a) for a in zip(*batches)),tests


def check(train,test):
    records=[]
    scores=[]
    for index in range(2):
        avg,scale,w=fit(train[index],train[2])
        x=np.stack([t[4+index] for t in test])
        scores.append(expit(w[0]+((x-avg)/scale)@w[1:]).max(axis=1))
    for item,a,b in zip(test,*scores,strict=True):
        name,tick,done,lost=item[:4]
        records.append(dict(name=name,tick=tick,completed=done,lost=lost,delayed=float(a),motor=float(b)))
    return records


def summary(rows):
    result={}
    for name in ('delayed','motor'):
        fired=[r for r in rows if r[name]>=.5]
        result[name]=dict(detected=sum(r['lost'] for r in fired),false=sum(not r['lost'] for r in fired),
                          lost=sum(r['lost'] for r in rows),total=len(rows))
    return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    root=p.parse_args().root
    data={k:collect(root/k) for k in PINS}
    result={}
    for a,b in [('zq01','zq03'),('zq03','zq01'),('zq03','ur01')]:
        train=data[a][0]
        rows=check(train,data[b][1])
        info=dict(training=len(train[2]),all=summary(rows),second=summary([r for r in rows if r['completed']==1]))
        print(a,b,info,flush=True)
        result[a+'-on-'+b]=dict(summary=info,rows=rows)
    (root/'checks/contact-estimate.json').write_text(json.dumps(result,allow_nan=False,indent=1)+'\n')
