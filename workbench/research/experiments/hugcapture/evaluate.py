"""Blind and cross-fit metrics, censored at the last tested ring."""
from collections import Counter
import csv
import json
import numpy as np
from scipy.stats import beta
from .data import OUT, OLD, REF, records, read, placements
from .risk import historical, calibrate, group_cv, margin, arrays, radii, uncertain


def result(folder):
    path=OUT/folder
    with (path/'run.log').open() as f:
        rows,=[json.loads(s[7:]) for s in f if s.startswith('RESULT ')]
    cases,_=read(path)
    trial,_=placements(cases)
    if (path/'subset.json').exists():
        trial=[trial[i] for i in json.loads((path/'subset.json').read_text())]
    for r,a in zip(rows,trial,strict=True):
        if not all(r[key]==v for key,v in a.items()) or not r['placement_error_mm']<.001:
            raise ValueError('mismatched trial')
        if r['reason']=='success':
            assert r['grasp'] and r['hold_s']>=5 and r['slip_mm']<=10 and r['clearance_mm']>=20
            assert r['contact_fraction']>=.8 and not r['joint_fault']
    return rows


def metrics(pred,y):
    R=radii(pred).min(1)
    true=radii(y).min(1)
    dif=R.clip(0)-true.clip(0)
    tp=int((pred&y).sum())
    n=int(y.sum())
    # Exact binomial interval is descriptive only, as trials in a group correlate.
    interval=[float(beta.ppf(.025,tp,n-tp+1)) if tp else 0.,
              float(beta.ppf(.975,tp+1,n-tp)) if n>tp else 1.]
    idx=np.random.default_rng(19).integers(len(y),size=(4000,len(y)))
    denom=y.sum(1)[idx].sum(1)
    recall=(pred&y).sum(1)[idx].sum(1)/np.maximum(denom,1)
    return dict(n=y.size,fail=n,detected=tp,false_alarm=int((pred&~y).sum()),miss=n-tp,
                recall=tp/max(n,1),success_kept=float((~pred&~y).sum()/(~y).sum()),
                exact95=interval,group95=np.quantile(recall[denom>0],[.025,.975]).tolist(),
                mae=float(abs(dif).mean()),over=int((R>true).sum()),max_over=int(dif.max()),
                zero_false_alarm=int((pred[:,0]&~y[:,0]).sum()))


def review():
    old,truth=historical()
    rows,_=read(OLD)
    xy=arrays(rows)
    scores={}
    for name in ('rigid','instant','arc','base'):
        x=np.load(OUT/(name+'.npy'))
        m=margin(x,xy)
        if name=='rigid':
            # Stationary target, check early camera strike and initial arm overlap.
            # Plate is static, moving wedge/housing are conservative envelopes.
            s=m[:,:,:3].min(-1)
        else:
            s=m.min(-1)
        t=group_cv(s,truth)
        scores[name]=metrics(s<=t,truth)
    y=truth
    s=old.min(-1)
    t=group_cv(s,y)
    mask=uncertain(old,t)
    scores['corrected']=metrics(np.where(mask,y,s<=t),y)
    scores['corrected']['queries']=int(mask.sum())
    spec=json.loads((OUT/'frozen.json').read_text())
    blind=result('validation')
    pred=np.array(spec['predicted'])
    y=np.array([r['reason']!='success' for r in blind]).reshape(pred.shape)
    mask=np.array(spec['request'])
    scores['validation']=metrics(pred,y)
    scores['blind_corrected']=metrics(np.where(mask,y,pred),y)
    scores['blind_corrected']['queries']=int(mask.sum())
    for k,v in scores.items():
        print(k,*(v[a] for a in ('detected','fail','false_alarm','success_kept','mae','over','max_over')))
    print('verification',list(zip(spec['indices'],y.sum(1),radii(y).min(1))))
    (OUT/'metrics.json').write_text(json.dumps(scores,indent=2))


if __name__=='__main__':
    review()
