"""Rank development failures from prefix-only delivered sensor data, offline only."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .go2_robust_first_descent import PARENTS, REVIEW, read, checked_path, require


def features(obs, clocks, t):
    # Symmetric under left-right reflection. Each decision uses only
    # measurements delivered by that instant, including their current age.
    x = obs[t]
    roll,pitch,yaw = x[3:6]
    c,s = np.cos(yaw),np.sin(yaw)
    vx,vy = x[6:8]
    p = np.maximum(x[12:16],0.)
    fore = (p[:2].sum()-p[2:].sum())/200.
    side = (p[0]+p[2]-p[1]-p[3])/200.
    diag = (p[0]+p[3]-p[1]-p[2])/200.
    return np.array([abs(roll),abs(pitch),abs(x[9]),abs(x[10]),abs(x[11]),
                     abs(c*vx+s*vy),abs(c*vy-s*vx),abs(x[8]),
                     abs(fore),abs(side),abs(diag),p.min(),(p>5.).sum(),
                     t-clocks[t,1], np.ptp(x[42:52:3])])


def fit(x, y):
    require(np.isfinite(x).all() and 0<y.sum()<len(y),'invalid risk training data')
    center=x.mean(axis=0)
    scale=x.std(axis=0)
    scale[scale<1.e-8]=1.
    z=(x-center)/scale
    # Unit cost per class, fixed regularizer, no threshold fit on public data.
    weights=np.where(y, .5/y.sum(), .5/(len(y)-y.sum()))
    def objective(w):
        v=z@w
        loss=weights@(np.logaddexp(0.,v)-y*v)+.1*(w@w)
        return loss,z.T@(weights*(expit(v)-y))+.2*w
    sol=minimize(objective,np.zeros(x.shape[1]),jac=True)
    require(sol.success,'risk fit failed')
    return dict(center=center.tolist(),scale=scale.tolist(),weights=sol.x.tolist())


def predict(model, x):
    return ((x-np.asarray(model["center"]))/model["scale"])@model["weights"]


def ranking(scores, labels):
    good=scores[~labels]
    bad=scores[labels]
    require(len(good)>0 and len(bad)>0 and np.isfinite(scores).all(),'bad ranking')
    dif=bad[:,None]-good
    top=np.argsort(-scores,kind='stable')[:len(scores)//4]
    return dict(n=len(labels),failed=int(labels.sum()),top_quarter_failed=int(labels[top].sum()),
                auc=float(np.mean((dif>0)+.5*(dif==0))))


def traces(root):
    for i in range(1,5):
        job=f'zq{i:02d}'
        folder=root/job
        reg=read(folder/'checks/training.json')
        for pair in read(folder/'checks/veto-credit.json')['rows']:
            for label in ('off','on'):
                r=pair[label]
                rel='results/'+r['name']+'.npz'
                require(r['passed'] or r['violation']>r['release']+24,'late diagnostic')
                yield checked_path(folder,rel,reg['files'][job+'/'+rel]),(i-1)//2,r
    for r in read(checked_path(root,'checks/lift-audit.json',REVIEW)):
        if r['branch']=='before':
            job=PARENTS[int(r['job'][-1])-1]
            require(r['passed'] or r['first_violation']>24,'late diagnostic')
            yield checked_path(root/job,'results/'+r['name']+'.npz',r['sha']),2,r


def analyze(root, freeze=None):
    xs,ys,groups=[],[],[]
    for path,g,r in traces(root):
        with np.load(path,allow_pickle=False) as z:
            case=json.loads(str(z['case']))
            n=case['n']
            require(case['name']==r['name'] and case['split']==('development' if g==2 else 'train')
                    and n==r.get('release',n),'wrong trace')
            obs,clocks=z['robust_feedback'],z['rl_clock']
            xs.append([features(obs,clocks,n+t) for t in (0,12,24,12+n%2)])
            ys.append(not r['passed'])
            groups.append(g)
    x,y,g=np.asarray(xs),np.asarray(ys),np.asarray(groups)
    np.testing.assert_array_equal(np.bincount(g),[256,256,80])
    out=[]
    for i,t in enumerate((0,12,24,"first_even_from_12")):
        for train,test in [(0,1),(1,0),(None,2)]:
            mask=g==train if train is not None else g<2
            model=fit(x[mask,i],y[mask])
            out.append(dict(tick=t,train=train,test=test,**ranking(predict(model,x[g==test,i]),y[g==test])))
    # Freeze only the deployable clock. Keep the training population explicit
    # even if the reporting loop above changes order.
    model=fit(x[g<2,-1],y[g<2])
    if freeze is not None:
        artifact=dict(release_offset=12, first_even=True, train_rows=int((g<2).sum()),
                      model=model, threshold=float(np.quantile(predict(model,x[g<2,-1]),.75)))
        serialized=json.dumps(artifact,indent=2,allow_nan=False)+'\n'
        if freeze.exists():
            require(freeze.read_text()==serialized, 'risk model changed')
        else:
            with freeze.open('x') as f:
                f.write(serialized)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--freeze',type=Path)
    args=parser.parse_args()
    print(json.dumps(analyze(args.root,args.freeze),indent=2,allow_nan=False))
