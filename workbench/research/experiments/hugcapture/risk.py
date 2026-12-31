"""Engineering screening margins, not a probabilistic certificate."""
import json
import numpy as np
from .data import read, records, placements, write, OLD, OUT, REF
from ..mobile_manipulation.d100_offsets import RADII


def margin(f,xy):
    # All terms in mm. Coupled foot criterion: short approach, small closure
    # and a low-end sweep into the FL footprint. Tuned on historical diagnostics.
    z=lambda j:f[...,j]
    forward,left=xy[...,1]-144.5,-xy[...,0]
    foot=np.maximum.reduce((z(9)-3, (z(12)-11)*4, forward-50))
    lateral=np.maximum(75-left,z(19)-40)
    return np.stack([z(5)-3,z(6)-1,z(7)+5,foot,z(10)-2,-lateral,
                     (z(13)-.3*9.81)*.5],axis=-1)


def radii(bad):
    grid=bad[...,1:].reshape(*bad.shape[:-1],6,16)
    passed=np.cumprod(~grid,axis=-2).sum(-2)
    return np.where(bad[...,0,None],-1,np.array([0,*RADII])[passed])


def calibrate(score,fail):
    # Choose the highest recall within a 5% false alarm budget. Tie-break on MAE.
    options=[]
    for t in np.arange(-4.,3.01,.25):
        bad=score<=t
        fp=(bad&~fail).sum()/(~fail).sum()
        if fp<=.05:
            err=abs(radii(bad).min(-1).clip(0)-radii(fail).min(-1).clip(0)).mean()
            options.append(((bad&fail).sum(),-err,-fp,t))
    return max(options)[-1] if options else -4.


def group_cv(score,fail):
    # Leave one whole policy out. Preselected feature families are not blind.
    thresholds=[]
    for i in range(len(score)):
        keep=np.arange(len(score))!=i
        thresholds.append(calibrate(score[keep],fail[keep]))
    return np.array(thresholds)[:,None]


def arrays(rows):
    lanes,_=placements(rows)
    return np.array([a['actual_xy_mm'] for a in lanes]).reshape(len(rows),97,2)


def uncertain(m,threshold):
    # Recheck marginal calls, predicted failures and their radial neighbours.
    s=m.min(-1)-threshold
    near=s<=2
    grid=near[:,1:].reshape(-1,6,16)
    expand=grid.copy()
    expand[:,1:] |= grid[:,:-1]
    expand[:,:-1] |= grid[:,1:]
    return np.column_stack([near[:,0]|grid[:,0].any(1),expand.reshape(-1,96)])


def historical():
    cases,_=read(OLD)
    truth=np.array([r['reason']!='success' for r in records()]).reshape(-1,97)
    m=margin(np.load(OUT/'base.npy'),arrays(cases))
    return m,truth


def freeze():
    old,truth=historical()
    threshold=calibrate(old.min(-1),truth)
    rows,cmd=read(OUT/'dense')
    xy=arrays(rows)
    m=margin(np.load(OUT/'dense.npy'),xy)
    s=m.min(-1)-threshold
    w=np.array([r['weights'] for r in rows])
    new=np.max(abs(w*8-np.rint(w*8)),axis=1)>1e-5
    edge=w.min(1)<1e-7
    # Keep existing nominal points out of the prospective verification.
    selected={}
    def take(label,mask,quality,n):
        for i in np.argsort(-quality,kind='stable'):
            if new[i] and mask[i] and int(i) not in selected:
                selected[int(i)]=label
                n-=1
                if not n:return
        raise ValueError(label)
    targets={}
    for j,r in enumerate(RADII[1:],2):
        worst=s[:,:1+16*j].min(1)
        quality=np.minimum(worst,25)+30*w.min(1)
        best=int(np.argmax(np.where(new&~edge&(worst>0),quality,-np.inf)))
        assert new[best] and worst[best]>0
        selected[best]='aim'
        targets[r]=best
    take('edge',edge,-s.min(1),4)
    take('transition',~edge,-abs(s.min(1)),4)
    take('ablation',~edge,((s<=0)!=(m[:,:,:3].min(-1)<=0)).sum(1),4)
    take('interior',~edge,w.min(1),3)
    take('mid-risk',~edge,-abs((s<=0).sum(1)-6),4)
    idx=list(selected)
    val=OUT/'validation'
    policy=json.loads((OLD/'cases.json').read_text())['policy']
    write(val,[rows[i] for i in idx],policy,cmd[idx])
    spec=dict(threshold=threshold,targets=targets,indices=idx,strata=list(selected.values()),
              predicted=(s[idx]<=0).tolist(),request=uncertain(m[idx],threshold).tolist())
    (OUT/'frozen.json').write_text(json.dumps(spec))
    print('threshold',threshold,'targets',targets,'strata',selected)
    print('flags', (s[idx]<=0).sum(1), 'request',np.sum(spec['request']))


if __name__=='__main__':
    freeze()
