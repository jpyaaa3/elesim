"""Separate measured support loss from controller vetoes on public paired traces."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_stable_trials import parents, models
from ..experiments.go2_robust_routes import LandingLoads


def lifts(raw, case):
    """Only the audit sees synchronous contact truth, never the lift decision."""
    n = case['n']
    recorded = raw['landing_log']
    clock = raw['rl_clock'][:,1]
    feedback = raw['robust_feedback'][:,12:16]
    truth = raw['rows'][:,10:14]
    require(len(feedback)==len(clock) and len(truth)==len(clock)+1, 'incomplete samples')
    decisions = {int(r[0]):r for r in recorded}
    require(len(decisions)==len(recorded), 'duplicate decision')
    guard = LandingLoads(impact_decay=case.get('impact_decay',False))
    audit = []
    for k in range(n+24, len(clock)):
        stamp = int(clock[k])
        guard.observe(k,stamp,feedback[k])
        if k not in decisions:
            continue
        r = decisions[k]
        leg,step,mask=map(int,r[3:6])
        done=[i for i in range(4) if mask & (1<<i)]
        require(done and leg in range(4) and leg not in done and step in (0,1),'unknown lift')
        allowed = guard.allow(done,leg,step)
        np.testing.assert_allclose(guard.log[-1],r,atol=1.e-8,rtol=0.)
        support = [i for i in range(4) if i!=leg]
        missing = [i for i in support if truth[k,i]<=5.]
        # Stop before the next placement. This is a retrospective timing
        # diagnostic; truth must never enter the guard or feature vector.
        drop = np.flatnonzero(np.min(truth[k:k+7,support],axis=1)<=5.)
        audit.append(dict(tick=k-n, first_loss=int(drop[0]) if len(drop) else None, delay=k-stamp, done=done, leg=leg, step=step,
                          approved=allowed, missing=missing,
                          sensed_N=feedback[k,support].tolist(), actual_N=truth[k,support].tolist()))
    require(len(audit)==len(recorded),'unreplayed decision')
    return audit


def scan(root, indices):
    out=[]
    for index in indices:
        folder=root/f'zc{index:02d}'
        reports=read(folder/'checks/stable.json')
        trials=list(parents(folder))
        require(len(reports)==len(trials),'missing public pairs')
        for row,(case,source,before) in zip(reports,trials,strict=True):
            name=case['name']
            require(row['name']==name and before['sha']==row['before']['sha'] and
                    row['actor']==before['job'],'swapped source')
            path=checked_path(folder,'results/'+name+'.npz',row['after']['sha'])
            for label,file in [('before',source),('after',path)]:
                result=row[label]
                with np.load(file,allow_pickle=False) as z:
                    require(str(z['rl_checkpoint'])==(case['robust']['sha256'] if label=='before'
                            else models(folder)[row['actor']]),'wrong policy')
                    events=lifts(z,case)
                    force=z['domain_force'] if 'domain_force' in z else []
                starts=[e for e in events if e['step']==1 and e['approved']]
                veto=[e for e in events if e['step']==1 and not e['approved']]
                counts=Counter(e['leg'] for e in veto)
                first = min((int(v[0]) for v in result['motion']['violations']), default=None)
                prior = [e for e in starts if e['missing'] and
                         (first is None or case['n']+e['tick']<first)]
                out.append(dict(first_violation=None if first is None else first-case['n'],
                                lost_before_violation=len(prior),job=folder.name,name=name,actor=row['actor'],branch=label,
                                sha=result['sha'],passed=result['passed'],key=case['key'],
                                push_tick=int(force[0,0]) if len(force) else None,
                                violations=result['motion']['violations'], stable=result['motion'].get('stable_tick'),
                                starts=len(starts), lost=sum(bool(e['missing']) for e in starts),
                                retries=max(counts.values(),default=0), events=events))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    rows=scan(args.root,range(1,9))
    require(len(rows)==160, 'incomplete study')
    (args.root/'checks/lift-audit.json').write_text(json.dumps(rows,indent=1,allow_nan=False)+'\n')
    for label in ('before','after'):
        for passed in (True,False):
            selected=[r for r in rows if r['branch']==label and r['passed']==passed]
            print(label,passed,len(selected),sum(r['starts'] for r in selected),
                  sum(r['lost'] for r in selected),sum(r['retries']>=2 for r in selected))
