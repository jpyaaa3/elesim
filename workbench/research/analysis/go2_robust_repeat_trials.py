"""Validate the sustained transfer experiment separately from conventional refits."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_brake_refit import _one, jobs, matched_pair, require, SEEDS, audit
from ..experiments.go2_robust_repeat_plan import registered


def run(root,seed,preview):
    plans, prior = registered(root,seed)
    reports = []
    for j, cases, parent, base in zip(jobs(seed,'ur'),plans,jobs(seed,'xc'),prior,strict=True):
        folder = root/j
        path = folder/'plans'/(j+'.json')
        require(json.loads(path.read_text())==cases and all(
            x['robust']['explore']==2 and x['robust']['occurrence']==1 and x['split']=='train'
            for x in cases), 'expected full transfer pairs')
        if preview:
            _, arch = audit._inputs(folder,path,{},repeat=True)
            print(j, arch, len(cases))
            continue
        report = _one(folder,cases,parent,base,phase=True,repeat=True)
        records = [t for t in report['trials'] if t['block']==2 and t['used']]
        enabled = [t['enabled_ticks'] for t in records if t['enabled_ticks']]
        require(enabled and len(enabled)*2==len(records), 'missing repeated action')
        report['repeat'] = dict(pairs=len(enabled), longer_than_previous=sum(n>34 for n in enabled),
                                median_ticks=float(np.median(enabled)),maximum_ticks=max(enabled))
        reports.append(report)
    if preview:
        return
    require(matched_pair(*reports)==seed,'unmatched branches')
    for j,data in zip(jobs(seed,'ur'),reports,strict=True):
        (root/j/'checks/training.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        print(j,data['repeat'],data['refit']['training_shadow']['changed'],flush=True)
    from .go2_robust_repeat_prefix import run as check_prefix
    check_prefix(root, jobs(seed,'ur'),refit=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('seed',type=int,choices=SEEDS)
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    run(args.root,args.seed,args.preview)
