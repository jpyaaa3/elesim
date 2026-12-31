"""Coverage audit. Public offline reconstructions only, not locomotion scores."""
import json
from pathlib import Path
import numpy as np
from .go2_wrench_map_hull import distances, select, SCALE
from .go2_wrench_map_arm import sample_arms

COUNTS=[1,4,8,11,12,13,14,16,20,24,32,37,38,40,48,64,80,95,96,128,160,169,170,192,256]
TOL=(1,2,4,8)


def arm_data(folder,fast):
    rows=[]
    tags=[]
    mapping={}
    for item in (sample_arms(fast=True) if fast else sample_arms()):
        s=item['group_id']
        code=int(s.split('-')[-1])
        # Withhold paths, including every load, from anchor selection.
        part=1 if code in (1,5) else 2 if code in (2,6) else 0
        if mapping.setdefault(item['path_sha256'],part)!=part:
            raise ValueError('shared arm path')
        n=len(item['q'])
        rows.append(dict(wrench=item.pop('wrench'),static=item.pop('static'),q=item.pop('q'),
                         split=np.full(n,part),mode=np.repeat(item['mode'],n),
                         m=np.full(n,float(item['mass_kg'])),run=np.full(n,len(tags)),tick=np.arange(n)))
        tags.append(item)
    (folder/('fast.json' if fast else 'arm.json')).write_text(json.dumps(tags,allow_nan=False,indent=1))
    return {key:np.concatenate([r[key] for r in rows]) for key in rows[0]}


def describe(a):
    return dict(n=len(a),min=a.min(0).tolist(),max=a.max(0).tolist(),mean=a.mean(0).tolist(),
                abs95=np.quantile(abs(a),.95,axis=0).tolist(),abs99=np.quantile(abs(a),.99,axis=0).tolist())


def numbers(y):
    quant=np.quantile(y,[.5,.95,.99,1.])
    return dict(n=len(y),q=quant.tolist(),strict=float(np.mean(y<=1.e-5)),
                within={str(k):float(np.mean(y<=k)) for k in TOL})


def performance(y):
    return {str(n):numbers(v) for n,v in zip(COUNTS,y,strict=True)}


def layer(folder,kind):
    if kind in ('arm','fast'):
        a=arm_data(folder,kind=='fast')
    else:
        with np.load(folder/(kind+'.npz'),allow_pickle=False) as z:
            a={k:z[k] for k in z.files}
    x=a['peak' if kind=='impacts' else 'wrench']
    fit=np.flatnonzero(a['split']==0)
    # Preserve all directions and masses of each trajectory, not every adjacent tick.
    # Include every peak and all end states of the fixed-base mass sweep.
    if kind in ('arm','fast'):
        fit=fit[(a['m'][fit]==0)|((a['mode'][fit]=='G')&(a['m'][fit]==1.))|
                ((a['mode'][fit]=='H')&(a['m'][fit]==3.))]
    if kind=='moving':
        # Do not let a body impact on a failed trajectory define a gait anchor.
        runs=json.loads((folder/'runs.json').read_text())
        safe=np.array([not b['fault'] for b in runs])
        fit=fit[safe[a['run'][fit]] & (a['tilt'][fit]<=15.)]
    indices=fit[select(x[fit],max(COUNTS))]
    anchors=x[indices]
    print(kind,len(x),'selected',len(set(indices)),flush=True)
    info=dict(distribution=describe(x),candidates=len(fit),curve={},breakdown={})
    if kind in ('arm','fast'):
        info['dynamic']=describe(x-a['static'])
        info['per_mode']={mode:describe(x[a['mode']==mode]) for mode in ('0','G','H')}
        info['q_limits']=[a['q'].min(axis=0).tolist(),a['q'].max(axis=0).tolist()]
        groups=a['mode']
    elif kind=='moving':
        info['payload']=describe(a['payload'])
        info['dynamic']=describe(x-a['gravity'])
        info['coarse_change']=describe(x-a['coarse'])
        info['per_phase']={p:describe(x[a['phase']==p]) for p in np.unique(a['phase'])}
        groups=a['phase']
    else:
        groups=a['region']
        info['regions']={p:describe(x[groups==p]) for p in np.unique(groups)}
        info['limits']={k:[float(min(a[k])),float(max(a[k]))] for k in ('ticks','impulse_ns')}
    # Artificial axes are only an optimistic comparison, not deployable samples.
    center=x[fit].mean(0)
    axes=np.diag(abs(x[fit]-center).max(0))
    synthetic=np.vstack([center,center+axes,center-axes])
    info['axis13']={}
    for code,label in enumerate(('fit','validation','test','terrain')):
        mask=a['split']==code
        if not mask.any():
            continue
        errors=distances(x[mask],anchors,COUNTS)
        info['curve'][label]=performance(errors)
        info['axis13'][label]=numbers(distances(x[mask],synthetic,[13])[0])
        info['breakdown'][label]={g:performance(errors[:,groups[mask]==g]) for g in np.unique(groups[mask])}
    if kind=='moving':
        mask=a['split']==2
        info['coarse_test']=performance(distances(a['coarse'][mask],anchors,COUNTS))
    if kind=='impacts':
        obs=json.loads((folder/'runs.json').read_text())
        hits=[np.array(b['incident']) for b in obs if b.get('incident')]
        peaks=np.stack([v[np.argmax(np.linalg.norm(v[:,:3],axis=1))] for v in hits])
        info['actual']=dict(summary=describe(peaks),curve=performance(distances(peaks,anchors,COUNTS)))
    library=[{k:v[i].tolist() for k,v in a.items()} for i in indices]
    (folder/(kind+'-anchors.json')).write_text(json.dumps(library,allow_nan=False))
    (folder/(kind+'-curve.json')).write_text(json.dumps(info,allow_nan=False))
    # Save a deterministic subsample only for display.
    sel=np.arange(0,len(x),max(1,len(x)//2500))
    np.savez_compressed(folder/(kind+'-display.npz'),x=x[sel],group=groups[sel],anchors=anchors)


if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])/'v2-review1255'
    for name in sys.argv[2:]:
        layer(root,name)
