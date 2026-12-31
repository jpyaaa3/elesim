"""Opposite-seed action contrasts. No rollouts, selection or held-out evaluation."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .go2_robust_acceptance_registry import require, read, checked_path
from .go2_robust_brake_transfer import REPORTS
from .go2_robust_influence import training, sensitivity


def data(root, job):
    folder=root/job
    read(checked_path(folder,'checks/training.json',REPORTS[job]))
    actor,examples=training(folder)
    walk=read(folder/'checks/short-response.json')['rows']
    brakes=read(root/'checks/brake-outcomes.json')['results'] if job in ('xc01','xc02') else read(root/'checks/brake-second.json')
    outcomes={r['noise']:(r['off_pass'],r['on_pass'],r['key'],r['gap'],'walk') for r in walk}
    for r in brakes[job]['rows']:
        require(r['noise'] not in outcomes,'duplicated trial')
        outcomes[r['noise']]=(r['off']['passed'],r['on']['passed'],r['cmd'],r['gain'],'brake')
    seen=set()
    for rows in examples.values():
        for noise,_,gain in rows:
            require(noise not in seen and abs(gain-outcomes[noise][3])<1e-9,'different paired reward')
            seen.add(noise)
    require(seen==set(outcomes),'missing pairs')
    return actor,examples,outcomes


def predict(train, held):
    # Identical normalized observations can occur at start, even across seeds.
    seen={tuple(x) for _,x,_ in held}
    retained=[row for row in train if tuple(row[1]) not in seen]
    if not retained:
        return None
    x=np.stack([r[1] for r in retained])
    y=np.asarray([r[2] for r in retained])
    values,drop,_=sensitivity(x,y,np.stack([r[1] for r in held]))
    return values,np.minimum(values,drop.min(axis=1)),len(train)-len(retained)


def cross(a,b):
    actor,train,_=a
    other,held,scores=b
    require(actor!=other and train.keys()==held.keys(),'wrong source and target')
    rows=[]
    unsupported=[]
    for head,group in sorted(held.items()):
        result=predict(train[head],group)
        if result is None:
            unsupported.extend(r[0] for r in group)
            continue
        mean,lower,excluded=result
        for (noise,_,gain),v,l in zip(group,mean,lower,strict=True):
            off,on,key,_,stage=scores[noise]
            rows.append(dict(noise=noise,key=key,stage=stage,head=head,excluded=excluded,
                             gain=float(gain),delta=int(on)-int(off),ridge=float(v),stable=float(l)))
    summary={}
    for phase in ('walk','brake'):
        for method in ('ridge','stable'):
            subset=[r for r in rows if r['stage']==phase]
            enabled=[r for r in subset if r[method]>0]
            summary[phase+'_'+method]=dict(scored=len(subset),enabled=len(enabled),
                wins=sum(r['delta']==1 for r in enabled),losses=sum(r['delta']==-1 for r in enabled),
                reward=sum(r['gain'] for r in enabled),worst=min([0.]+[r['gain'] for r in enabled]))
    return dict(source=actor,other=other,unsupported=unsupported,summary=summary,rows=rows)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    root=cli.parse_args().root
    groups={j:data(root,j) for j in ('xc01','xc02','xc03','xc04')}
    out={}
    for src,dst in (('xc01','xc03'),('xc03','xc01'),('xc02','xc04'),('xc04','xc02')):
        report=cross(groups[src],groups[dst])
        out[src+'-to-'+dst]=report
        print(src,dst,len(report['unsupported']),report['summary'])
    (root/'checks/pair-stability.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
