"""Compare the convergence guard to public V3, verifying every preflight decision."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_pair_width import active,audit,checked_path,read,require
from ..experiments.go2_robust_shape_guard import ShapeProbe,geometry,projected_shape


def preview(root):
    out=[]
    for r in read(checked_path(root,'checks/width-preview.json','2714e03f5b1070e6d1efb85914283aa28014cca914a4b734aa0914ad24b4613c')):
        folder=root/r['batch']
        path=checked_path(folder,'results/'+r['name']+'.npz',r['sha'])
        with np.load(path) as raw,np.load(folder/'src/home_gait/loaded_stand.npz') as ref:
            n=json.loads(str(raw['case']))['n']
            clock=raw['rl_clock']
            shape=geometry(raw['robust_feedback'],clock,raw['robust_phase'],ref['feet'],n)
            predicted=projected_shape(shape,clock,n)
            trace=active(raw,ref['feet'],ShapeProbe)
            require([int(k)-n for k in trace[:,0]]==[t for t,_ in predicted],'causal replay mismatch')
        out.append(dict(r,trigger=int(trace[0,0]) if len(trace) else None))
    require(len(out)==80 and sum(r['trigger'] is not None for r in out)==9,'coverage')
    return out


def sources(root,job):
    rows=read(checked_path(root,'checks/shape-preview.json','4fd86a2cd4c279d4013f9c20d15b9a41a3e2ca7791a9493c2ac8c3f207f0b266'))
    group={'sg01':('zv01','zv05'),'sg02':('zv02','zv06'),'sg04':('zv04','zv08')}[job]
    rows=[r for r in rows if r['batch'] in group]
    selected=[r for r in rows if r['trigger'] is not None]
    controls=[r for r in rows if r['trigger'] is None and r['passed']]
    for r in selected+controls[:1]:
        file=checked_path(root/r['batch'],'results/'+r['name']+'.npz',r['sha'])
        with np.load(file) as raw:
            c=json.loads(str(raw['case']))
            require(c['split']=='development' and c['boot'] and c['guarded_landing']
                    and str(raw['rl_checkpoint'])==c['robust']['sha256'],'unexpected source')
        yield dict(c,name=r['batch']+'-'+c['name']),file,r


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    folder=args.folder
    if args.preview:
        rows=preview(folder)
        output=folder/'checks/shape-preview.json'
    else:
        rows=audit(folder,sources,ShapeProbe)
        output=folder/'checks/shape.json'
        print(sum(r['passed_before'] for r in rows),sum(r['after']['passed'] for r in rows),len(rows))
    output.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
