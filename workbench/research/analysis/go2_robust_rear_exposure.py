"""First hind touchdown and eligibility of opposite forefoot, from paired public data."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .go2_robust_early_risk import traces
from .go2_robust_fore_edge import settlement
from .go2_robust_rear_clock import reconstruct
from .go2_robust_acceptance_registry import require, fingerprint


def second(z,n):
    # The step-zero selection still has zero swing weight. Count only a
    # confirmed step-one release, then measure the previously moved toe.
    log=[row for row in z['landing_log'] if int(row[5]).bit_count()==1]
    moves=[row for row in log if row[4]==1 and row[7]==1]
    if not moves:
        return None
    item,=moves
    k,stamp,prior,leg,_,mask,fresh=map(int,item[:7])
    foot=mask.bit_length()-1
    require(fresh and prior<stamp<=k and item[10]>5. and z['rl_clock'][k,1]==stamp
            and z['robust_phase'][k-1]==z['robust_phase'][k]=='place_'+('FL','FR','RL','RR')[leg],
            'unconfirmed lift')
    phase=z['robust_phase']
    end=k
    while end<len(phase) and phase[end]==phase[k] and end<k+8:
        end+=1
    support=[i for i in range(4) if i!=leg]
    loads=z['rows'][k:end+1,10:14][:,support]
    seen=z['robust_feedback'][k,12:16][support]
    require(len(loads)>=2 and np.isfinite(loads).all(),'missing support response')
    actual=z['rows'][k:end+1,10+foot]
    weak=actual<=5.
    longest=0
    run=0
    for lost in weak[1:]:
        run=run+1 if lost else 0
        longest=max(run,longest)
    return dict(tick=k-n,first=foot,second=leg,diagonal=leg==3-foot,
                support=support,seen=seen.tolist(),loads=loads.tolist(),
                prior_vetoes=sum(1 for row in log if row[0]<k and not row[7]),
                observed=float(z['robust_feedback'][k,12+foot]),physical=float(actual[0]),
                lost_at_lift=bool(weak[0]),after_ticks=len(actual)-1,
                longest=longest,minimum=float(actual[1:].min()))


def analyze(path,stage,passed):
    with np.load(path) as raw:
        c=json.loads(str(raw['case']))
        if c['key'] not in ('WE','WQ'):
            return None
        require(c['guarded_landing'] and c['event_stop']['mode']=='transfer','different finish')
        z=dict(raw)
    with np.load(path.parents[1]/'src/home_gait/loaded_stand.npz') as ref:
        effect,history=reconstruct(z,dict(ref),True)
    last=history[-1] if history else None
    eligible=bool(last and last['margin'] and min(last['margin'].values())>=0.)
    return dict(name=c['name'],sha=fingerprint(path),key=c['key'],stage=stage,passed=passed,
                history=history,eligible=eligible,move=second(z,c["n"]),
                changed_at=None if not effect else effect['tick']-c['n'])


def audit(root):
    rows=[analyze(path,'public' if g==2 else 'phase',r['passed']) for path,g,r in traces(root)]
    for job in ('zt01','zt02','zt03','zt04'):
        for r in settlement(root,job):
            if r['passed'] is not None or r['fault']:
                rows.append(analyze(root/r['path'],job,r['passed']))
    return [r for r in rows if r]


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    root=cli.parse_args().root
    rows=audit(root)
    (root/'checks/rear-exposure.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    for stage in sorted({r['stage'] for r in rows}):
        print(stage,Counter((r['passed'],r['eligible'],r['changed_at'] is not None)
                            for r in rows if r['stage']==stage))
