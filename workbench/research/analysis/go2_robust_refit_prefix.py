"""What is the earliest changed target on an existing public development prefix?"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import fingerprint, read, require, checked_path
from .go2_robust_refit_compare import PARENT, TRAINING, compare, records
from .go2_robust_training_audit import replay, observed_outputs, RobustControl
from ..experiments.go2_robust_context import load, DECISIONS


def check_change(before,after,channels,n):
    a,b=before['rl_options'],after['rl_options']
    np.testing.assert_array_equal(a[:,:2],b[:,:2])
    np.testing.assert_array_equal(a[:,7:],b[:,7:])
    changed=a[a[:,2]!=b[:,2]]
    require(np.all(np.isin(changed[:,1],channels)) and np.all(changed[:,0]>=n),
            'unexpected decision change')
    ta,tb=before['robust_targets'],after['robust_targets']
    np.testing.assert_array_equal(ta[:n],tb[:n])
    different=np.flatnonzero((ta[:,38:50]!=tb[:,38:50]).any(axis=1))
    if not len(different):
        return None
    tick=int(different[0])
    require(len(changed)>0 and tick>=changed[0,0]>=n,'target preceding decision')
    return tick


def probe(root,group,kind):
    left=PARENT[group]
    src=TRAINING[left][int(kind=='nominal')]
    dst=TRAINING[group][int(kind=='nominal')]
    prior=compare(root,left)
    old=records(root,left,prior)
    tag=kind+'-'+str(TRAINING[group][-1])
    folder=root/dst
    files={path:sha for sha,path in (s.split() for s in (folder/'logs'/(dst+'.outputs')).read_text().splitlines())}
    def result(name):
        path='results/'+tag+name
        return checked_path(folder,path,files[path])
    reg,=read(result('.json'))
    sha=reg['to_sha256']
    model=result('-v3.npz')
    base=folder/'plans/initial.npz'
    require(reg['from_sha256']==prior['training'][left][kind]['actor'] and
            reg['plan_hash']==fingerprint(folder/'plans'/(dst+'.json')),'different training source')
    a=load(base,reg['from_sha256'])
    b=load(model,sha)
    require(a[2]==2 and b[2]==3,'wrong updates')
    allowed=(5,) if group.startswith('settle') else (3,4)
    other=~np.isin(np.arange(len(a[0]))%len(DECISIONS),allowed)
    for first,last in zip(a[:2],b[:2],strict=True):
        np.testing.assert_array_equal(first[other],last[other])
    rows=[]
    for (name,label),(c,path,score) in sorted(old.items()):
        if label!=kind:
            continue
        require(c['split']=='development' and Path(c['robust']['path']).stem==src,'wrong role')
        with np.load(path,allow_pickle=False) as z:
            raw=dict(z)
        with np.load(path.parents[1]/'src/home_gait/loaded_stand.npz',allow_pickle=False) as z:
            feet=z['feet']
        original=replay(raw,c,base,feet,return_estimate=True)
        policy=RobustControl(dict(mode='context',path=str(model),sha256=sha),feet)
        candidate=observed_outputs(raw,policy,'context')
        n=c.get('n',350)
        tick=check_change(original,candidate,allowed,n)
        rows.append(dict(name=name,sha=fingerprint(path),passed=score['passed'],
                         reason=score['reason'],first_target=tick,
                         age=None if tick is None else tick-n,
                         phase=None if tick is None else str(raw['robust_phase'][tick])))
    require(len(rows)==20,'partial roster')
    return dict(group=group,branch=kind,parent=reg['from_sha256'],actor=sha,rows=rows)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('group',choices=sorted(set(PARENT)-{'refit'}))
    cli.add_argument('kind',choices=('dr','nominal'))
    args=cli.parse_args()
    item=probe(args.root,args.group,args.kind)
    job=TRAINING[args.group][int(args.kind=='nominal')]
    (args.root/job/'checks/target-prefix.json').write_text(json.dumps(item,indent=1,allow_nan=False)+'\n')
    print(job,sum(r['first_target'] is not None for r in item['rows']),
          [(r['name'],r['age']) for r in item['rows'] if not r['passed']])
