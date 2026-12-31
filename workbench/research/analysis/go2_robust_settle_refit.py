"""Independent replay and decision coverage for the terminal-only branch."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, require
from .go2_robust_brake_refit import _one
from .go2_robust_compare import matched_pair
from .go2_robust_rebound_credit import detect
from .go2_robust_veto_credit import scan,summary
from ..experiments.go2_robust_settle_plan import registered, SEEDS, jobs
from ..experiments.go2_robust_context import DECISIONS, load


def unchanged(old,new):
    locked=np.arange(len(old[0]))%len(DECISIONS)!=5
    for a,b in zip(old[:2],new[:2],strict=True):
        require(np.array_equal(a[locked],b[locked]),'updated an unrelated decision')


def analyze(root,job,report):
    folder=root/job
    old=load(folder/'plans/initial.npz',report['refit']['from_sha256'])
    new=load(folder/'results'/(report['role']+'-v3.npz'),report['stats']['actor'])
    unchanged(old,new)
    rows=scan(root,job,report)
    for row in rows:
        require(row['action']=='settle','wrong option')
        observations=[]
        for label in ('off','on'):
            path=job+'/results/'+row[label]['name']+'.npz'
            with np.load(checked_path(root,path,report['files'][path]),allow_pickle=False) as z:
                choices=z['rl_options']
                choice,=choices[choices[:,1]==5]
                k=int(choice[0])
                require(k<=row['motor'] and choice[2]==int(label=='on') and choice[4]==.5,
                        'not the probed settle choice')
                observations.append(z['robust_feedback'][k])
        np.testing.assert_array_equal(*observations)
        row['trigger']=detect(observations[0])
    groups={k:summary([r for r in rows if r['trigger']==v]) for k,v in [('screened',True),('other',False)]}
    total=summary(rows)
    require(total['credit']['changed']==report['refit']['training_shadow']['changed'],
            'wrong shadow decisions')
    return dict(rows=rows,total=total,groups=groups)


def audit(root,seed):
    plans,parents=registered(root,seed)
    names=jobs(seed,'zt')
    results=[_one(root/job,plan,parent,prior,phase=True)
             for job,plan,parent,prior in zip(names,plans,jobs(seed,'xc'),parents,strict=True)]
    require(matched_pair(*results)==seed,'different settlement budgets')
    for job,result in zip(names,results,strict=True):
        details=analyze(root,job,result)
        for name,data in [('settlement',details),('training',result)]:
            (root/job/'checks'/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        print(job,details['total']['credit'],details['groups']['screened']['credit'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('seed',type=int,choices=SEEDS)
    args=parser.parse_args()
    audit(args.root,args.seed)
