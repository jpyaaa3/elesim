"""Resolve bracketed 95% crossings at single-anchor increments."""
import json
from pathlib import Path
import numpy as np
from .go2_wrench_map import select, distances, arm_data
from .go2_wrench_map_shared import PAIRS


def evaluate(x,v,counts,part=None):
    err=distances(x,v,counts)
    ok=err<=2.
    result={'all':ok.mean(axis=1).tolist()}
    if part is not None:
        for k in np.unique(part):
            result[k]=ok[:,part==k].mean(axis=1).tolist()
    return result


def main(folder):
    walking=dict(np.load(folder/'moving.npz',allow_pickle=False))
    impact=dict(np.load(folder/'impacts.npz',allow_pickle=False))
    runs=json.loads((folder/'runs.json').read_text())
    good=np.array([not t['fault'] for t in runs])[walking['run']] & (walking['tilt']<=15.)
    result={}
    for layer in ('arm','fast'):
        d=arm_data(folder,layer=='fast')
        v=np.array([r['wrench'] for r in json.loads((folder/(layer+'-anchors.json')).read_text())])
        ids=d['split']==2
        result[layer]=evaluate(d['wrench'][ids],v[:16],list(range(1,17)),d['mode'][ids])
    result['folds']=[]
    for i in range(4):
        train=PAIRS[i]+PAIRS[(i+1)%4]
        test=PAIRS[(i+3)%4]
        dual={}
        for name,data,key,n in [('moving',walking,'wrench',96),('shock',impact,'peak',192)]:
            ix=np.isin(data['key'],train)
            if name=='moving':
                ix &= good
            x=data[key][ix]
            v=x[select(x,n)]
            ids=np.isin(data['key'],test)
            tags=data['phase' if name=='moving' else 'region'][ids]
            dual[name]=evaluate(data[key][ids],v,list(range(1,n+1)),tags)
        result['folds'].append(dual)
    (folder/'dense.json').write_text(json.dumps(result,allow_nan=False))
    for group in ('arm','fast','moving','shock'):
        blocks=[result[group]] if group in ('arm','fast') else [f[group] for f in result['folds']]
        for detail in (False,True):
            worst=np.min([v for b in blocks for k,v in b.items() if (k!='all')==detail],0)
            hit=np.flatnonzero(worst>=.95)
            print(group,detail,(hit[0]+1,worst[hit[0]-1:hit[0]+1]) if len(hit) else worst[-1])


if __name__=='__main__':
    import sys
    main(Path(sys.argv[1])/'v2-review1255')
