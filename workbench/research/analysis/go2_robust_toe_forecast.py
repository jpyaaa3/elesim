"""Can delayed limb velocity predict contact loss on the first loaded transfer?"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.spatial.transform import Rotation

from .go2_robust_support_forecast import PINS, fit, metrics, checked_path, read, require
from ..experiments.go2_repair_finish import _reaction_torque
from ..experiments.go2_robust_control import LEG_ORDER
from ..experiments.go2_robust_settle_shear import body_feet


def toe_motion(obs):
    """World vertical velocity from measured encoders, base velocity and gyro."""
    q=obs[16:28][LEG_ORDER].reshape(4,3)
    dq=obs[28:40][LEG_ORDER].reshape(4,3)
    up=Rotation.from_euler('xyz',obs[3:6]).inv().apply([0.,0.,1.])
    jac=_reaction_torque(q,np.broadcast_to(up,(4,3)))
    return obs[8]+np.sum(jac*dq,axis=1)+np.cross(obs[9:12],body_feet(q))@up


def features(feedback,clock,k,leg,receiver):
    require(k>=4 and leg!=receiver and {leg,receiver} <= set(range(4)), 'bad leg')
    idx=[k]
    for i in range(k-1,max(-1,k-8),-1):
        if clock[i,1]!=clock[idx[-1],1]:
            idx.append(i)
        if len(idx)==3:
            break
    require(len(idx)==3 and np.all(np.diff(clock[idx,1])<0) and
            np.all(clock[idx]<=np.array(idx)[:,None]) and
            np.all(clock[idx]>=np.array(idx)[:,None]-2),'bad observation timing')
    p=np.maximum(0.,feedback[idx,12:16])
    v=np.stack([toe_motion(row) for row in feedback[idx]])
    return np.array([np.r_[k-clock[k,[0,1,3]],float(i==receiver),float(i<2),float(i==3-leg),
                           np.log1p(p[:,i]/10.),p[:,i]/100.,v[:,i],p[0,leg]/100.,
                           feedback[k,8],(-1 if i%2 else 1)*feedback[k,9],
                           (-1 if i<2 else 1)*feedback[k,10]]
                     for i in range(4) if i!=leg])


def sample(z):
    for row in z['landing_log']:
        k,stamp,_,leg,step,mask,_,ok=map(int,row[:8])
        if step!=1 or not ok or mask.bit_count()!=1:
            continue
        clock=z['rl_clock']
        require(stamp==clock[k,1], 'lost sensor clock')
        x=features(z['robust_feedback'],clock,k,leg,mask.bit_length()-1)
        loads=z['rows'][k:k+2,10:14]
        require(loads.shape==(2,4),'incomplete contact trace')
        y=np.delete(loads,leg,axis=1)<=5.
        return x, y


def training(root,job):
    report=read(checked_path(root/job,'checks/training.json',PINS[job]))
    rows=[]
    for t in report['trials']:
        f=job+'/results/'+t['case']+'.npz'
        with np.load(checked_path(root,f,report['files'][f]),allow_pickle=False) as z:
            c=json.loads(str(z['case']))
            require(c['split']=='train' and c['name']==t['case'],'training only')
            row=sample(z)
            if row is not None:
                rows.append(row)
    return tuple(map(np.stack,zip(*rows)))


def predict(weights,x):
    mu,scale,w=weights
    return expit(w[0]+((x-mu)/scale)@w[1:]).max(axis=1)


def run(root):
    data={j:training(root,j) for j in PINS}
    models={}
    results={}
    for j,(x,y) in data.items():
        models[j]=fit(x.reshape(-1,x.shape[-1]),y[:,1,:].astype(int).ravel())
        other='xc03' if j in ('xc01','xc02') else 'xc01'
        a,b=data[other]
        p=predict(models[j],a)
        valid=~b[:,0].any(1)
        target=b[:,1].any(1).astype(int)
        results[j]=dict(test=other,all=metrics(target,p),loaded_at_start=metrics(target[valid],p[valid]))
    trials=read(root/'checks/lift-audit.json')
    public=[]
    for t in trials:
        if t['branch']!='before':
            continue
        group=('xe01','xf01','xf02','xf03','xe05','xe06','xe07','xe08')[int(t['job'][-1])-1]
        path=checked_path(root/group,'results/'+t['name']+'.npz',t['sha'])
        with np.load(path,allow_pickle=False) as z:
            a,b=sample(z)
        public.append(dict(job=group,name=t['name'],model=t['actor'],passed=t['passed'],
                           lost=bool(b[1].any()),score=float(predict(models[t['actor']],a[None])[0])))
    require(len(public)==80,'incomplete public dry run')
    return dict(training=results,public=public)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    root=cli.parse_args().root
    result=run(root)
    (root/'checks/toe-forecast.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for job,t in result['training'].items():
        print(job,t['loaded_at_start'])
        print([r['name'] for r in result['public'] if r['score']>=.5 and r['model']==job])
