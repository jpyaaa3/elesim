"""Offline authority diagnostic, not a scored physical intervention."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import fingerprint, read, require
from .go2_robust_refit_compare import records
from .go2_robust_lift_audit import lifts
from .go2_robust_lift_margin import margin
from ..experiments.go2_robust_support_couple import couple


def inspect(z, case, score, horizontal):
    n = case['n']
    rows, obs, phase = z['rows'],z['robust_feedback'],z['robust_phase']
    stamps = z['rl_clock'][:,1]
    delta = z['robust_targets'][:,14:26]
    raw = z['robust_policy_raw']
    crossed = np.flatnonzero((abs(rows[:,4:6])>10.).any(axis=1))
    stop = int(crossed[0]) if len(crossed) else None
    require((stop is None or stop>n) and (score['reason']!='tilt' or stop is not None),
            'unexpected approach failure')
    events = lifts(z,case)
    start = next((x for x in events if x['approved'] and x['step']==1 and len(x['done'])==1),None)
    if start:
        start['projection'] = margin(rows[n+start['tick']],start['done'][0],start['leg'])
    end = stop if stop is not None else min(n+100,len(phase))
    samples = []
    for k in range(n+24,end):
        if k%2 or not z['robust_targets'][k,1]:
            continue
        result = couple(k,phase[k],obs[k],obs[k-1],stamps[k],stamps[k-1],horizontal=horizontal)
        if result is None:
            continue
        dq,f,m,d = result
        if np.max(abs(dq))<=1.e-10:
            continue
        require(abs(f[:,2].sum() if horizontal else f.sum())<1.e-8 and m@d>=-1.e-9 and np.max(abs(dq))<=.00500001,
                'unbalanced or misdirected correction')
        used = (np.linalg.norm(f,axis=1) if horizontal else abs(f))>1.e-8
        # Simultaneous and next-tick truth only enter retrospective diagnostics.
        lost = np.any(rows[k:k+2,10:14][:,used]<=5.)
        samples.append(dict(age=k-n, phase=str(phase[k]), support=int(used.sum()),
                            baseline_zero=bool(not delta[k].any()), lost=bool(lost),
                            max_rad=float(abs(dq).max()), moment_nm=m.tolist(),
                            demand_nm=d.tolist(), effectiveness=float(m@d/(d@d))))
    final = [x for x in samples if x['age']>=end-n-12]
    return dict(reason=score['reason'],passed=score['passed'],start=start,
                first_tilt=stop-n if stop is not None else None,
                last_raw_zero=bool(not raw[end-1].any()),last_applied_zero=bool(not delta[end-1].any()),
                last12_candidates=len(final),last12_lost=sum(x['lost'] for x in final),
                last12_two=sum(x['support']==2 for x in final),
                samples=samples)


def audit(root, horizontal):
    out=[]
    for group in ('aligned','second'):
        report=read(root/'checks'/('replication-'+group+'.json'))
        for (name,label),(case,path,score) in records(root,group,report).items():
            require(case['split']=='development','not public')
            with np.load(path,allow_pickle=False) as z:
                item=inspect(dict(z),case,score,horizontal)
            out.append(dict(group=group,name=name,label=label,sha256=fingerprint(path),**item))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--horizontal',action='store_true')
    args=parser.parse_args()
    data=audit(args.root,args.horizontal)
    name='support-tilt.json' if args.horizontal else 'support-couple.json'
    (args.root/'checks'/name).write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    for r in data:
        if r['first_tilt'] is not None:
            print(r['group'],r['name'],r['label'],r['first_tilt'],r['last_applied_zero'],
                  r['last12_candidates'],r['last12_lost'],r['last12_two'])
