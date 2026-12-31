"""Offline cross-seed forecast of a lost support on the first nonzero lift."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from .go2_robust_acceptance_registry import checked_path, require, read
from ..experiments.go2_robust_phase_pair import PINS


def features(loads, stamps, k, leg, done):
    """Index relative to the proposed swing, keeping the newest distinct samples."""
    require(k>=3 and leg in range(4) and done in range(4) and leg!=done, 'bad swing')
    idx = [k]
    for i in range(k-1,max(-1,k-8),-1):
        if stamps[i] != stamps[idx[-1]]:
            idx.append(i)
        if len(idx)==3:
            break
    require(len(idx)==3 and all(0<=i-stamps[i]<=2 for i in idx)
            and np.all(np.diff(stamps[idx])<0), 'insufficient distinct load clocks')
    order = [leg,leg^1,leg^2,leg^3]
    p = np.maximum(0.,loads[idx][:,order])
    require(np.isfinite(p).all(), 'invalid load')
    # The newly landed toe can be the paired diagonal or a different toe.
    margin = np.min(p[:,1:],axis=1)
    return np.r_[(k-stamps[idx])/4.,float(leg<2),float(done<2),float(done==3-leg),
                 np.log1p(p.ravel()/10.), np.log1p(margin/10.),
                 p.ravel()/100., np.min(p[0,1:])/30.]


def sample(z):
    log = z['landing_log']
    for row in log:
        tick,stamp,_,leg,step,mask,_,ok=map(int,row[:8])
        if step!=1 or not ok or mask.bit_count()!=1:
            continue
        clocks=z['rl_clock'][:,1]
        require(stamp==clocks[tick], 'wrong clock')
        x=features(z['robust_feedback'][:,12:16],clocks,tick,leg,mask.bit_length()-1)
        truth=z['rows']
        require(len(truth)>tick+1, 'missing response')
        idx=[10+i for i in range(4) if i!=leg]
        lost=np.min(truth[tick+1,idx])<=5.
        return dict(x=x.tolist(),lost=bool(lost),tick=tick,
                    missing_at_start=bool(np.min(truth[tick,idx])<=5.))
    return None


def training(root, job):
    report=read(checked_path(root/job,'checks/training.json',PINS[job]))
    rows=[]
    for trial in report['trials']:
        key=job+'/results/'+trial['case']+'.npz'
        with np.load(checked_path(root,key,report['files'][key]),allow_pickle=False) as z:
            case=json.loads(str(z['case']))
            require(case['split']=='train' and case['name']==trial['case'],'foreign trial')
            rows.append(sample(z))
    return rows


def fit(x,y):
    require(len(x)==len(y) and 0<y.sum()<len(y), 'missing class')
    mu=x.mean(0)
    scale=np.maximum(x.std(0),.1)
    a=np.column_stack((np.ones(len(x)),(x-mu)/scale))
    w=np.zeros(a.shape[1])
    penalty=np.diag(np.r_[0.,np.full(x.shape[1],4.)])
    for _ in range(40):
        p=expit(a@w)
        step=np.linalg.solve(a.T@((p*(1-p))[:,None]*a)+penalty,a.T@(p-y)+penalty@w)
        w-=step
        if np.linalg.norm(step)<1e-9:
            break
    require(np.isfinite(w).all() and np.linalg.norm(step)<1e-8,'fit did not converge')
    return mu,scale,w


def unpack(rows):
    valid=[s for s in rows if s is not None]
    return np.array([s['x'] for s in valid]),np.asarray([s['lost'] for s in valid],int)


def metrics(y,p):
    positives=int(y.sum())
    count=len(y)
    require(0<positives<count,'no contrast')
    auc=(rankdata(p)[y==1].sum()-positives*(positives+1)/2)/(positives*(count-positives))
    return dict(n=count,lost=positives,auc=float(auc),brier=float(np.mean((y-p)**2)),
                alarm_true=int(y[p>=.5].sum()),alarm_false=int((1-y[p>=.5]).sum()))


def evaluate(train,test):
    x,y=unpack(train)
    z,t=unpack(test)
    mu,scale,w=fit(x,y)
    p=expit(w[0]+((z-mu)/scale)@w[1:])
    return dict(unreached=test.count(None),start_missing=sum(s['missing_at_start'] for s in test if s),
                forecast=metrics(t,p),constant_brier=float(np.mean((t-y.mean())**2)),
                latest_margin_auc=metrics(t, expit(-z[:,-1]))['auc'])


def run(root):
    samples={job:training(root,job) for job in PINS}
    out={}
    for i in (1,3):
        target=f'xc{4-i:02d}'
        for source in (f'xc{i:02d}',f'xc{i+1:02d}'):
            out[source+'-to-'+target]=evaluate(samples[source],samples[target])
    return out


def preview(root):
    tests=read(root/'checks/lift-audit.json')
    examples=[]
    for item in tests:
        if item['branch']!='before':
            continue
        j=int(item['job'][-1])
        parent=('xe01','xf01','xf02','xf03','xe05','xe06','xe07','xe08')[j-1]
        file=checked_path(root/parent,'results/'+item['name']+'.npz',item['sha'])
        with np.load(file,allow_pickle=False) as z:
            s=sample(z)
            require(s is not None,'no lift')
        examples.append(dict(job=parent,name=item['name'],actor=item['actor'],passed=item['passed'],**s))
    require(len(examples)==80,'missing public comparisons')
    for job in PINS:
        mu,scale,w=fit(*unpack(training(root,job)))
        model=root/'checks'/('forecast-'+job+'.npz')
        if not model.exists():
            with model.open('xb') as stream:
                np.savez(stream,mu=mu,scale=scale,w=w,training=PINS[job])
        with np.load(model,allow_pickle=False) as z:
            for key,value in zip(('mu','scale','w'),(mu,scale,w),strict=True):
                np.testing.assert_array_equal(z[key],value)
            require(str(z['training'])==PINS[job],'wrong training set')
        for item in examples:
            item[job]=float(expit(w[0]+((item['x']-mu)/scale)@w[1:]))
    return examples


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--preview',action='store_true')
    args=cli.parse_args()
    root=args.root
    if args.preview:
        rows=preview(root)
        (root/'checks/forecast-preview.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
        print(len(rows))
        raise SystemExit(0)
    result=run(root)
    (root/'checks/support-forecast.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result)
