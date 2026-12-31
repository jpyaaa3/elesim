"""Break measured speed into foot cycles, stance duration, force and excursion."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_compound_score import score, velocity, write_table


def runs(load, threshold):
    support = load > threshold
    splits = np.r_[0, np.flatnonzero(support[1:] != support[:-1])+1, len(load)]
    # A one-sample contact impulse on its own isn't a full stride. Keep
    # total impulse and fractions on the unfiltered signal below.
    for a, b in zip(splits[:-1],splits[1:]):
        if b-a >= 4:
            yield a,b,bool(support[a])


def analyze(file):
    stats=score(file)
    with np.load(file,allow_pickle=False) as raw:
        case=json.loads(str(raw['case']))
        rows=raw['rows'][150:351]
        trace=raw['stride_trace']
        if trace.size:
            q=trace[:,1:13]
            if (np.max(abs(q))>.04000001 or
                    np.max(abs(np.diff(q,axis=0,prepend=np.zeros((1,12)))))>.01000001):
                raise ValueError(file)
    if len(rows)!=201:
        return []
    feet=rows[:,44:56].reshape(-1,4,3)
    sign=np.sign(rows[0,57])
    dy=velocity(rows)[:,1]*sign
    cmd=abs(rows[0,57])
    force=rows[:-1,10:14]
    out=[]
    for j,leg in enumerate(('FL','FR','RL','RR')):
        for threshold in (5.,10.):
            x=force[:,j]
            hit=x>threshold
            ref=dict(name=file.stem,key=case['key'],leg=leg,threshold=threshold,
                     path=case['path'],reflect=bool(case.get('reflect')),mm=case.get('stride_mm'),
                     cmd=cmd,sign_group=int(np.sign(sign*rows[0,58])),
                     speed=dy.mean(),fraction=hit.mean(),mean_on_N=x[hit].mean() if hit.any() else None,
                     impulse_Ns=x.sum()*.01,share=x.sum()/force.sum(),
                     load_max=x.max(),saturation_pct=stats['saturation_pct'],
                     knee_mm=1000*stats['min_knee_m'],roll=stats['roll'],pitch=stats['pitch'],
                     vx=stats['vx'],yaw=stats['wz'],home=stats['home'],passed=stats['strict'])
            starts=[]
            previous=None
            for a,b,on in runs(x,threshold):
                if on and previous is False:
                    starts.append((a,b))
                previous=on
            for (a,b),(c,_) in zip(starts,starts[1:]):
                excursion=np.linalg.norm(feet[a:b,j,:2]-feet[a,j,:2],axis=1)
                out.append(dict(ref,touch=a+150,lift=b+150,period_ms=10*(c-a),
                                contact_ms=10*(b-a),advance_mm=10*dy[a:c].sum(),
                                travel_on_mm=10*dy[a:b].sum(),excursion_mm=1000*excursion.max()))
            if len(starts)<2:
                out.append(dict(ref,touch=None,lift=None,period_ms=None,contact_ms=None,
                                advance_mm=None,travel_on_mm=None,excursion_mm=None))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--prefix',default='s[12]')
    args=p.parse_args()
    files=sorted((args.root/'results').glob(args.prefix+'-*.npz'))
    details=[]
    for file in files:
        details.extend(analyze(file))
    write_table(args.root/'stride_cycles.csv',details)
    summary=[]
    for file in files:
        r=[d for d in details if d['name']==file.stem and d['threshold']==5.]
        if not r:
            continue
        row={k:v for k,v in r[0].items() if k not in ('leg','touch','lift','fraction','mean_on_N','impulse_Ns','load_max','share')}
        for field in ('period_ms','contact_ms','advance_mm','travel_on_mm','excursion_mm'):
            values=[d[field] for d in r if d[field] is not None]
            row[field]=np.mean(values) if values else None
        for d in r:
            row[d['leg']+'_share']=d['share']
            row[d['leg']+'_duty']=d['fraction']
        summary.append(row)
    write_table(args.root/'stride_summary.csv',summary)


if __name__=='__main__':
    main()
