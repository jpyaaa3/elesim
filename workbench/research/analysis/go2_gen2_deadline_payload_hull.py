"""Offline only. Payload reaction about the base origin, in base coordinates."""
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .go2_gen2_deadline_transfer_pairs import contents, require
from ..experiments.go2_gen2_deadline_training_worker import _verify_inertia


def reaction(base, body, center, grip, mass, inertia, ticks, stride):
    """Centered linear acceleration and angular momentum difference in world frame."""
    dt=.01*stride
    lo,hi=ticks-stride,ticks+stride
    acc=(center[hi]-2*center[ticks]+center[lo])/dt**2
    force=mass*(np.array([0.,0.,-9.81])-acc)
    def momentum(i,j):
        spin=(grip[i].inv()*grip[j]).as_rotvec()
        return (grip[i]*Rotation.from_rotvec(.5*spin)).apply((spin/dt)@inertia.T)
    torque=np.cross(center[ticks]-base[ticks],force)-(momentum(ticks,hi)-momentum(lo,ticks))/dt
    local=body[ticks].inv()
    return np.column_stack((local.apply(force),local.apply(torque)))


def sample(z, mass, stride):
    case=json.loads(str(z['case']))
    _verify_inertia(case['gen2_carry'],z)
    obj=case['gen2_carry']['expected']['payload']
    require(obj['mass_kg']==mass and not z['domain_force'].size and not z['g2_applied'].size,'wrong payload')
    names=z['links'].tolist()
    count=len(names)
    samples=z['held_samples'].astype(float)
    start=int(-z['held_ticks'][0])
    require(np.array_equal(z['held_ticks'],np.arange(len(samples))-start) and start>=22,'bad clock')
    xyz=samples[:,14:14+3*count].reshape(-1,count,3)
    quat=samples[:,14+3*count:].reshape(-1,count,4)
    def pose(name):
        k=names.index(name)
        return xyz[:,k],Rotation.from_quat(quat[:,k][:,[1,2,3,0]])
    base,body=pose('base')
    grip,rotation=pose('gripper_base')
    rows=z['rows'][:180]
    require(np.allclose(base[start:start+180],rows[:,1:4],atol=1e-6) and
            np.allclose(body[start:start+180].as_euler('xyz',degrees=True),rows[:,4:7],atol=1e-3),'base mismatch')
    center=grip+rotation.apply(obj['center_m'])
    ticks=start+np.r_[np.arange(-20,0),np.arange(2,178)]
    wrench=reaction(base,body,center,rotation,mass,np.asarray(obj['inertia_kg_m2']),ticks,stride)
    require(np.isfinite(wrench).all(),'invalid wrench')
    return wrench[:20].mean(axis=0),wrench[20:]


def panels(base,sid,stride):
    high=json.loads((base/f'v2-review1236/rail{sid}.json').read_text())
    low,mid=[json.loads((base/f'v2-review1244/{k}{sid}.json').read_text()) for k in (1244,1245)]
    result={}
    for a,b,row in zip(low,mid,high,strict=True):
        c=row['changed']
        if not (a['passed'] and c['passed']):
            continue
        require(a['name']==b['name']==c['name'] and a['seed']==b['seed']==row['seed']==226100+sid,'wrong paths')
        for mass,r,receipt,raw in [(0.,a,a['receipt'],1244),(.5,b,b['receipt'],1244),(1.,c,row['receipts'][1],1234)]:
            p=base/f'v2-raw{raw}'/('jobs-'+receipt['job'])/'optimized/work/trials/results'/(r['name']+'.npz')
            with np.load(BytesIO(contents(p,receipt['sha256'])),allow_pickle=False) as z:
                result[(a['name'],mass)]=sample(z,mass,stride)
    require(len(result)==6 and all(not np.any(w) for (_,m),(_,w) in result.items() if not m),'zero check')
    return result


def coverage(w,scale,anchor):
    axes=np.vstack((np.eye(6),-np.eye(6)))
    edges=ConvexHull(np.vstack((axes,anchor/scale))).equations
    unit=w/scale
    l1=np.abs(unit).sum(axis=1)
    inside=(unit@edges[:,:6].T+edges[:,6]).max(axis=1)<=1e-9
    return dict(n=len(w),axis=int((l1<=1+1e-9).sum()),plus=int(inside.sum()),median_l1=float(np.median(l1)))


def report(base,stride):
    ref,test=[panels(base,i,stride) for i in (1,2)]
    require(ref.keys()==test.keys(),'unpaired paths')
    hi=[v for (_,m),v in ref.items() if m==1.]
    scale=abs(np.vstack([x[1] for x in hi])).max(axis=0)
    anchor=np.mean([x[0] for x in hi],axis=0)
    return dict(stride=stride,scale=scale.tolist(),anchor=anchor.tolist(),
                cells=[dict(name=name,mass=m,**coverage(w,scale,anchor)) for (name,m),(_,w) in test.items() if m])


if __name__=='__main__':
    import sys
    print(json.dumps([report(Path(sys.argv[1]),s) for s in (1,2)],indent=2,allow_nan=False))
