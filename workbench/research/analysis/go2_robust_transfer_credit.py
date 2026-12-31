"""Decompose matched translation returns before and after command release."""
from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
import json

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_acceptance_trials import rescore
from ..experiments.go2_robust_context import matched, head
from ..experiments.go2_robust_reward import reward
from ..experiments.go2_repair_reward import speeds


def measure(z,c,d):
    r=z['rows']
    k=int(d['options'][int(d['experiment'][0]),0])
    n=c['n']
    require(k<n and n>=350 and len(r)>n and c['split']=='train' and
            np.all(r[:n,56:59]==r[0,56:59]) and not r[n:,56:59].any(),'wrong release')
    rt=reward(r,z['knee_z'],z['robust_targets'],fault=str(z['fault']),horizon=n+c['tail'],
              placement_phases=z['robust_phase'])
    np.testing.assert_allclose(rt,d['reward'],rtol=1.e-10,atol=1.e-10)
    total=float(d['returns'][int(d['experiment'][0])])
    np.testing.assert_allclose(total,rt[k:].sum(),rtol=1.e-10,atol=1.e-10)
    u=r[0,56:59]
    v=speeds(r)
    active=u!=0.
    ratios=v[150:350].mean(0)[active]/u[active]
    require(len(ratios)==2 and u[2]!=0.,'not compound')
    support=r[1:n+1,10:14]
    held=np.cumprod(r[n+1:,9][::-1]).sum()
    return dict(passed=z["passed"],reason=z["reason"],name=c['name'],command=c['key'],release=n,decision=k,total=total,
                walk=float(rt[k:n].sum()),stop=float(rt[n:].sum()),
                ratio=ratios.tolist(),tracking=float(abs(ratios-1).max()),
                low_support=int(((support>5).sum(1)<2).sum()),
                release_load=r[n,10:14].tolist(),hold=int(held),
                tilt=float(np.max(abs(r[n:,4:6]))),fault=str(z['fault']))


def pair(items):
    batch=[(c,d) for c,d,z in items]
    effects=[]
    _,reasons=matched(batch,effects=effects)
    require(len(effects)==1 and not any(reasons),'not a matched active choice')
    e=effects[0]
    data={}
    for c,d,z in items:
        j=int(d['experiment'][0])
        data[int(d['options'][j,2])]=measure(z,c,d)
    a,b=data[0],data[1]
    ca,da,za=items[0]
    cb,db,zb=items[1]
    motor=e['motor']
    np.testing.assert_array_equal(za['rows'][:motor+1],zb['rows'][:motor+1])
    np.testing.assert_array_equal(za['write'][:motor,7:],zb['write'][:motor,7:])
    require(np.any(za['write'][motor,7:]!=zb['write'][motor,7:]) and
            np.any(za['rows'][motor+1,1:56]!=zb['rows'][motor+1,1:56]),'no physical effect')
    delta={key:b[key]-a[key] for key in ('walk','stop','total','tracking','low_support','hold','tilt')}
    delta['release_load_max_N']=float(abs(np.subtract(a['release_load'],b['release_load'])).max())
    delta['velocity_rms']=float(np.sqrt(np.mean((speeds(za['rows'])[:ca['n'],:2]-speeds(zb['rows'])[:cb['n'],:2])**2)))
    # State feedback can continue to change the final writes long after
    # the chosen option ends. Count both effects, never conflate them.
    n=ca['n']
    def changed(key,columns):
        difference=za[key][:n,columns]-zb[key][:n,columns]
        return int(np.count_nonzero(np.max(abs(difference),axis=1)>1.e-9))
    opt=da['options'][int(da['experiment'][0])]
    enabled=da if opt[2]==1. else db
    return dict(off=a,on=b,delta=delta,first=motor,draw=e['pair'],
                changed_write_ticks=changed('write',slice(7,None)),
                changed_residual_ticks=changed('robust_targets',slice(14,26)),
                active_ticks=int(enabled['active'].sum()),
                window=ca['robust'].get('window'),head=head(2,opt[7:]),features=opt[7:].tolist())


def analyze(folder):
    job=folder.name
    require(job[:2] in ('xc','ur') and job[2:] in ('01','02','03','04'),'unregistered family')
    reg=read(folder/'checks/training.json')
    with np.load(checked_path(folder,'src/home_gait/loaded_stand.npz',reg['files'][job+'/src/home_gait/loaded_stand.npz'])) as f:
        stand=dict(f)
    groups=defaultdict(list)
    rows=[]
    for trial in reg['trials']:
        if (not trial['used'] or trial['block']!=(2 if job.startswith('ur') else 0)
                or trial['channel']!=2 or trial['occurrence']!=1):
            continue
        def load(suffix):
            rel='results/'+trial['case']+suffix
            with np.load(checked_path(folder,rel,reg['files'][job+'/'+rel])) as z:
                return dict(z) if suffix!='.npz' else {k:z[k] for k in
                       ('case','rows','knee_z','robust_targets','robust_phase','fault','write')}
        z=load('.npz')
        c=json.loads(str(z['case']))
        case=dict(c)
        case.pop('training_limit',None)
        score=rescore(folder/'results'/(trial['case']+'.npz'),case,stand,'training')
        z.update(passed=score['status']=='PASS' and not trial['issues'],reason=score['reason'])
        group=groups[c['robust']['noise']]
        group.append((c,load('.credit.npz'),z))
        if len(group)==2:
            rows.append(pair(group))
            group.clear()
    require(not any(groups.values()) and len(rows)==len(groups),'unmatched residual draws')
    return rows


def summary(rows):
    d={k:np.array([r['delta'][k] for r in rows]) for k in rows[0]['delta']}
    return dict(pairs=len(rows),stop_dominates=int(sum(abs(d['stop'])>abs(d['walk']))),
                walk_sign_changed=int(sum(d['total']*d['walk']<0)),
                better_tracking=int(sum(d['tracking']<0)),
                total_opposes_tracking=int(sum(d['total']*d['tracking']>0)),
                walk_opposes_tracking=int(sum(d['walk']*d['tracking']>0)),
                median_abs={k:float(np.median(abs(x))) for k,x in d.items()})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('folders',type=Path,nargs='+')
    for folder in parser.parse_args().folders:
        rows=analyze(folder)
        report=dict(summary=summary(rows),rows=rows)
        (folder/'checks/transfer-credit.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
        print(folder.name,report['summary'],flush=True)
