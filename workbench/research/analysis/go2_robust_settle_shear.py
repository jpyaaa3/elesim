"""Offline timing and direction of proposed forces, without simulating dynamics."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_veto_credit import PINS
from ..experiments.go2_robust_settle_shear import proposal


def inspect(feedback,phases,clocks,rows,n):
    work=[]
    for k in np.flatnonzero(phases=='settle'):
        if k%2 or k<n:
            continue
        force,delta=proposal(feedback,phases,clocks,k)
        if not delta.any():
            continue
        # The second tick holds the requested command. Synchronous velocity
        # is used only here as a retrospective sign check.
        demand=force.sum(0)
        power=rows[k:k+2,14:17]@demand
        work.append(dict(age=int(k-n),force=float(np.linalg.norm(demand)),
                         peak=float(abs(delta).max()),power=power.tolist()))
    return work


def audit(root):
    roster=read(root/'checks/stand-branches.json')
    out=[]
    for job,pin in PINS.items():
        report=read(checked_path(root/job,'checks/training.json',pin))
        group=[r for r in roster if r['job']==job]
        require(sorted(r['name'] for r in group)==sorted(t['case'] for t in report['trials'] if t['used']),
                'missing trained sample')
        for x in group:
            file=job+'/results/'+x['name']+'.npz'
            with np.load(checked_path(root,file,report['files'][file]),allow_pickle=False) as z:
                case=json.loads(str(z['case']))
                require(case['split']=='train' and case['name']==x['name'],'not training')
                work=inspect(z['robust_feedback'],z['robust_phase'],z['rl_clock'],z['rows'],case['n'])
            label=next(iter(x['issues']),'ok') if x['full'] else 'partial'
            out.append(dict(job=job,name=x['name'],label=label,work=work))
    return out


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    args=cli.parse_args()
    data=audit(args.root)
    (args.root/'checks/settle-shear.json').write_text(json.dumps(data,allow_nan=False)+'\n')
    for group in sorted(set(x['label'] for x in data)):
        rows=[x for x in data if x['label']==group]
        calls=[r for x in rows for r in x['work']]
        sign=[v for r in calls for v in r['power']]
        print(group,len(rows),sum(bool(x['work']) for x in rows),len(calls),len(sign),sum(p<=0 for p in sign))
