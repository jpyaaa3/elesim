"""Independently reconstruct and compare estimates against the age-10 ms target."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_compound_transitions import write_table
from .go2_compound_variation import variation


def matrix_error(prediction, truth):
    a = Rotation.from_euler('xyz', prediction)
    b = Rotation.from_euler('xyz', truth)
    return np.rad2deg((a.inv()*b).magnitude())


def audit(sensed, rows, result, release, mode):
    if mode not in ('landing','both') or len(sensed)!=len(rows) or result.shape!=(len(rows),21):
        raise ValueError('Invalid lead record')
    k=np.arange(len(rows))
    source=np.maximum(0,k-2)
    applying=(k-source==2)&((mode=='both')|(k>=release+24))
    # Reconstruct from delivered readings alone, without the estimator.
    angles=Rotation.from_euler('xyz',sensed[:,3:6])
    # The simulator delivers float32 encoders and world translation. The
    # recorded concatenation is promoted by the float64 rotation and gyro.
    # Recover the exact operands before the add, keeping angular math in f64.
    physical=sensed.astype(np.float32)
    for start,end in ((0,3),(10,13),(16,40)):
        np.testing.assert_array_equal(physical[:,start:end],sensed[:,start:end])
    pos=physical[:,:3]+physical[:,10:13]*.01*applying[:,None]
    q=physical[:,16:28]+np.clip(physical[:,28:40]*.01,-.1,.1)*applying[:,None]
    turn=angles*Rotation.from_rotvec(sensed[:,13:16]*(.01*applying[:,None]))
    test=np.c_[k,source,applying,pos,turn.as_euler('xyz'),q]
    np.testing.assert_allclose(result,test,rtol=0.,atol=1.e-9)
    metric=dict(max_input_error=abs(result-test).max(),projected_ticks=int(applying.sum()))
    selected=(k>0)&applying
    if selected.any():
        truth=rows[k[selected]-1]
        for what,p,r,joints in [('delayed',sensed[:,:3],sensed[:,3:6],sensed[:,16:28]),
                                ('estimate',result[:,3:6],result[:,6:9],result[:,9:21])]:
            metric[what+'_mm']=1000*np.linalg.norm(p[selected]-truth[:,1:4],axis=1).mean()
            metric[what+'_deg']=matrix_error(r[selected],np.deg2rad(truth[:,4:7])).mean()
            metric[what+'_joint_rad']=np.abs(joints[selected]-truth[:,20:32]).mean()
    return metric


def report(root,validate):
    folder=root/'lead'
    plans=sorted((folder/'plans').glob('lead*.json'))
    data=[]
    for plan in plans:
        if ('Check' in plan.stem)!=validate:
            continue
        for c in json.loads(plan.read_text()):
            if not c.get('observation_lead'):
                continue
            f=folder/'results'/(c['name']+'.npz')
            if c['delay']!=2 or not variation(f,c)['sensed_ok']:
                raise ValueError('Unverified 20ms arrival '+c['name'])
            with np.load(f,allow_pickle=False) as z:
                m=audit(z['domain_sensed'],z['rows'],z['lead_trace'],c['n'],c['observation_lead'])
                data.append(dict(name=c['name'],mode=c['observation_lead'],**m))
    if len(data)!=(16 if validate else 64):
        raise ValueError('Incomplete projection audit')
    write_table(folder/'checks'/('projected-new.csv' if validate else 'projected-development.csv'),data)
    for mode in sorted(set(d['mode'] for d in data)):
        rows=[r for r in data if r['mode']==mode]
        print(mode,len(rows),'max input error',max(r['max_input_error'] for r in rows))
        for key in ('mm','deg','joint_rad'):
            valid=[r for r in rows if r['projected_ticks']]
            print(key, *(np.mean([r[p+'_'+key] for r in valid]) for p in ('delayed','estimate')))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--validate',action='store_true')
    report(**vars(p.parse_args()))
