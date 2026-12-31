"""How often does an update prefer better local choices on the other seed?

These are matched one-option counterfactuals with the recording actor retained
elsewhere, not a rollout of the actor whose decisions we query.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from .go2_robust_phase_generalization import observations, require


def evaluate(query, recorded):
    _,_,old,_,new,source=query
    samples,labels,_,_,_,target=recorded
    require(source.isdisjoint(target),'shared draws')
    out=[]
    for (group,h,x,adv,_),row in zip(samples,labels,strict=True):
        before=bool(old[h]@x>0)
        after=bool(new[h]@x>0)
        delta=int(after)-int(before)
        diff=int(row['on']['passed'])-int(row['off']['passed'])
        out.append(dict(draw=group,cmd=row['cmd'],pair=row['pair'],action=row['action'],
                        before=before,after=after,gain=delta*adv,pass_delta=delta*diff,
                        outcome_sensitive=bool(diff)))
    return out


def summarize(rows):
    groups={}
    for r in rows:
        groups[r['draw']]=groups.get(r['draw'],0.)+r['gain']
    effects=np.array(list(groups.values()))
    require(len(effects)>1,'need independent draws')
    total=float(effects.sum())
    return dict(pairs=len(rows),changes=sum(r['before']!=r['after'] for r in rows),
                sensitive=sum(r['outcome_sensitive'] for r in rows),
                recovered=sum(r['pass_delta']>0 for r in rows),
                lost=sum(r['pass_delta']<0 for r in rows),
                gain=total,leave_one_draw_out=[float(total-effects.max()),float(total-effects.min())])


def audit(root):
    jobs={j:observations(root/j) for j in ('zq01','zq02','zq03','zq04')}
    out={}
    for j,p in jobs.items():
        for k,q in jobs.items():
            if j[3] in ('1','2') and k[3] in ('1','2') or j[3] in ('3','4') and k[3] in ('3','4'):
                continue
            rows=evaluate(p,q)
            by={a:summarize([r for r in rows if r['action']==a]) for a in ('brake','place_2')}
            out[j+'-on-'+k]=dict(rows=rows,by_action=by,total=summarize(rows))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    results=audit(root)
    (root/'checks/phase-transfer.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    for name,result in results.items():
        print(name,result['total'])
