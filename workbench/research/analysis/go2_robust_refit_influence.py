"""Delete one matched V3 training pair at a time, retaining the actual V2 prior."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import read, require, checked_path
from .go2_robust_influence import regress
from ..experiments import go2_robust_context as ctx


def analyze(root,job):
    report=read(root/job/'checks/training.json')
    def path(rel):
        return checked_path(root/job,rel,report['files'][job+'/'+rel])
    plan=read(path('plans/'+job+'.json'))
    w,_,v=ctx.load(path('plans/initial.npz'),report['refit']['from_sha256'])
    weights,_,version=ctx.load(path('results/'+report['role']+'-v3.npz'),report['stats']['actor'])
    require((v,version)==(2,3),'wrong update')
    batch=[]
    for c in plan:
        rel='results/'+c['name']+'.credit.npz'
        if job+'/'+rel not in report['files']:
            break
        with np.load(path(rel),allow_pickle=False) as z:
            batch.append((c,dict(z)))
    require(len(batch)==len(report['trials'])-sum(t['block']<2 for t in report['trials']),'truncated batch')
    examples,reasons=ctx.matched(batch)
    labels={}
    for (c,d),reason in zip(batch,reasons,strict=True):
        if reason or c['robust']['sign']!=1:
            continue
        x=d['options'][int(d['experiment'][0])]
        labels.setdefault(ctx.head(int(x[1]),x[7:]),[]).append(c['train_slot'])
    fitted={}
    for i,data in enumerate(examples):
        if not data:
            continue
        x,y,_=map(np.asarray,zip(*data))
        residual=y-x@w[i]
        np.testing.assert_allclose(w[i]+regress(x,residual),weights[i],rtol=0,atol=1.e-10)
        members=[]
        for drop in range(len(x)):
            keep=np.arange(len(x))!=drop
            members.append(w[i]+regress(x[keep],residual[keep]))
        fitted[i]=np.stack(members)
    rows=[]
    folder=root/'xv05'
    scores=read(folder/'checks/assessment.json')['rows']
    for c in read(folder/'plans/xv05.json'):
        if not c['name'].endswith('-'+job):
            continue
        score,=[r for r in scores if r['role']==report['role'] and r['condition']==c['name'].split('-')[1]]
        with np.load(checked_path(folder,'results/'+c['name']+'.npz',score['sha256']),allow_pickle=False) as z:
            require(str(z['rl_checkpoint'])==report['stats']['actor'],'changed policy')
            for option in z['rl_options']:
                tick,ch,selected=map(int,option[:3])
                if ch not in (3,4,5,6):
                    continue
                f=option[7:]
                i=ctx.head(ch,f)
                prior=float(w[i]@f)
                now=float(weights[i]@f)
                require((now>0)==selected,'wrong selected action')
                dropped=fitted[i]@f
                rows.append(dict(name=c['name'],phase=str(z['robust_phase'][tick]),tick=tick-c['n'],
                                 head=i,prior=prior,now=now,slots=labels[i],dropped=dropped.tolist(),
                                 sensitive=[k for k,d in zip(labels[i],dropped,strict=True) if (d>0)!=selected]))
    require(len({row['name'] for row in rows})==6,'missing result')
    return rows


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    results={j:analyze(root,j) for j in ('xr01','xr02')}
    (root/'xv05/checks/influence.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    for j,rows in results.items():
        print(j,len(rows),sum(bool(r['sensitive']) for r in rows))
        for r in rows:
            if r['name'].split('-')[1] in ('0','3') and (r['prior']>0)!=(r['now']>0):
                print(r['name'],r['tick'],r['phase'],r['sensitive'])
