"""Fixtures, explicit inverse validation and matched offset arrays."""
import csv
import json
import time
from pathlib import Path
import numpy as np
from .solver import features, FEATURES
from ..mobile_manipulation.d100_grid import digest
from ..mobile_manipulation.d100_offsets import placements

BASE = Path('workbench/evidence/generated')
OUT = BASE/'hugcapture'
OLD = BASE/'d100-grid-20261213'
REF = BASE/'d100-free-offsets-20261213'
LIB = OUT/'contact.so'


def read(folder):
    spec=json.loads((folder/'cases.json').read_text())
    assert digest(folder/'commands.npy') == spec['commands_sha256']
    keep=[i for i,r in enumerate(spec['cases']) if not r['rank']]
    return [spec['cases'][i] for i in keep],np.load(folder/'commands.npy')[keep]


def write(folder,rows,policy,commands):
    folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/'commands.npy',commands)
    spec=dict(cases=rows,policy=policy,commands_sha256=digest(folder/'commands.npy'))
    (folder/'cases.json').write_text(json.dumps(spec,indent=2))


def dense(n=24):
    from elesim_pilot.reconstruction.hug import HugModel
    model=HugModel(Path('payload/data/policies/hug-d100'))
    choices={}
    raw=model.sample_triangle(n)
    for probe,r in zip(raw,model.solve_many([p['xy_mm'] for p in raw]),strict=True):
        if r is None or np.max(np.abs(np.subtract(probe['q_deg'],r['q_deg'])))>1e-5:
            continue
        k=tuple(np.rint(np.array(r['weights'])*n).astype(int))
        if not np.allclose(k,np.array(r['weights'])*n,rtol=0,atol=1e-6):
            raise ValueError('Inverse mismatch')
        if k not in choices or r['mu_min']<choices[k]['mu_min']:
            choices[k]=r
    rows=[dict(choices[k],point=i+1,rank=0) for i,k in enumerate(sorted(choices))]
    write(OUT/'dense',rows,model.meta,np.stack([model.commands(r) for r in rows]))
    print('valid',len(rows),'of',(n+1)*(n+2)//2)


def batch(folder,**kwargs):
    rows,cmd=read(folder)
    lanes,_=placements(rows)
    xy=np.array([a['actual_xy_mm'] for a in lanes]).reshape(len(rows),97,2)
    start=time.perf_counter()
    x=np.stack([features(LIB,c,z,**kwargs) for c,z in zip(cmd,xy)])
    print(folder.name,kwargs,x.shape,time.perf_counter()-start,flush=True)
    return x


def records(folder=REF):
    with (folder/'trials.csv').open() as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    dense()
    for name,kw in [('base',{}),('arc',dict(arc=True)),('instant',dict(lag=False)),('rigid',dict(rigid=True,lag=False))]:
        np.save(OUT/(name+'.npy'),batch(OLD,**kw))
    np.save(OUT/'dense.npy',batch(OUT/'dense'))


def other_roots():
    """Retain all supported centers even when the same q has numerically tied mu."""
    from elesim_pilot.reconstruction.hug import HugModel
    model=HugModel(Path('payload/data/policies/hug-d100'))
    rows,cmd=read(OUT/'dense')
    old,orig=read(OLD)
    raw=model.sample_triangle(24)
    candidates=model.solve_many([p['xy_mm'] for p in raw])
    all_rows=list(rows)
    paths=list(cmd)
    for r in candidates:
        if r is None or any(np.linalg.norm(np.subtract(r['xy_mm'],v['xy_mm']))<1e-5 for v in all_rows):
            continue
        all_rows.append(dict(r,point=len(all_rows)+1,rank=0))
        paths.append(model.commands(r))
    indices=[]
    for r,c in zip(old,orig,strict=True):
        idx,=[i for i,v in enumerate(all_rows) if np.linalg.norm(np.subtract(r['xy_mm'],v['xy_mm']))<1e-5]
        if np.max(abs(paths[idx]-c))>1e-6:
            raise ValueError('policy mismatch')
        all_rows[idx]=dict(r,point=idx+1)
        paths[idx]=c
        indices.append(idx)
    print('unique roots',len(all_rows))
    write(OUT/'all',all_rows,model.meta,np.stack(paths))
    (OUT/'old_indices.json').write_text(json.dumps(indices))
    x=np.load(OUT/'dense.npy')
    extra=all_rows[len(rows):]
    lanes,_=placements(extra)
    xy=np.array([r['actual_xy_mm'] for r in lanes]).reshape(len(extra),97,2)
    z=np.stack([features(LIB,c,a) for c,a in zip(paths[len(rows):],xy)])
    full=np.concatenate((x,z))
    full[indices]=np.load(OUT/'base.npy')
    np.save(OUT/'all.npy',full)
