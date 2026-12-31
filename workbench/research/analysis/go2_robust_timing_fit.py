"""Constrained translation refit on paired train-only decisions, using the same actor."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from .go2_robust_transfer_refit import inputs, evaluate, require, fit, load, read, checked_path
from .go2_robust_repeat_timing import audit


def solve(x, walk, outcomes, prior):
    """Only two passes contribute a walking target. A unique pass constrains the sign."""
    x,walk,outcomes,prior = map(np.asarray,(x,walk,outcomes,prior))
    require(x.shape==(len(walk),len(prior)) and outcomes.shape==(len(x),2)
            and outcomes.dtype==bool and np.isfinite(x).all() and np.isfinite(walk).all(),
            'invalid translation credit')
    success = outcomes.all(axis=1)
    sign = outcomes[:,1].astype(int)-outcomes[:,0].astype(int)
    A = x[success]
    b = walk[success]
    gram = A.T@A + .5*np.eye(len(prior))
    rhs = A.T@b + .5*prior
    base = np.linalg.solve(gram,rhs)
    active = sign!=0
    if not active.any():
        return base
    # Each distinct success must survive the update, even when the same observed
    # decision has two different terminal rewards. No future input at inference.
    C = x[active]*sign[active,None]
    def objective(w):
        d = w-base
        return .5*d@gram@d,gram@d
    result = minimize(objective,base,jac=True,method='SLSQP',
                      constraints=LinearConstraint(C,.01,np.inf),
                      options={'ftol':1.e-12,'maxiter':500})
    require(result.success and np.all(C@result.x >= .01-1.e-8),
            'training pass constraints incompatible or unresolved')
    return result.x


def refit(rows, parent):
    w = parent.copy()
    for h in sorted({r['head'] for r in rows}):
        group = [r for r in rows if r['head']==h]
        w[h] = solve([r['features'] for r in group],
                     [r['on']['walk']-r['off']['walk'] for r in group],
                     [[r['off']['passed'],r['on']['passed']] for r in group],parent[h])
    return w


def grouped(folder, prefixes):
    timing = audit(folder,prefixes)
    plan = read(folder/'plans'/(folder.name+'.json'))
    groups = {c['robust']['noise']:(c['seed'],c['noise_seed'],c['key']) for c in plan}
    sha = plan[0]['robust']['sha256']
    initial = load(checked_path(folder,'plans/initial.npz',sha),sha)[:2]
    rows = [r for stem in prefixes for r in read(folder/f'checks/{stem}.json')['rows']]
    predictions = []
    for group in sorted({groups[r['draw']] for r in rows}):
        train = [r for r in rows if groups[r['draw']]!=group]
        test = [r for r in rows if groups[r['draw']]==group]
        models = dict(parent=initial[0],recorded=fit(train,initial,False)[0],
                      walk_ties=fit(train,initial,True)[0],constrained=refit(train,initial[0]))
        predictions.extend(evaluate(models,test)['rows'])
    stats = {}
    for key in models:
        choices = [r['outcome'][key] for r in predictions]
        stats[key] = dict(passed=sum(x['passed'] for x in choices),
                          tracking=float(np.mean([x['tracking'] for x in choices])),
                          walking=sum(x['walk'] for x in choices),total=sum(x['total'] for x in choices))
    return dict(summary=stats,timing=timing['summary'],rows=predictions)


def run(root):
    jobs = {}
    for i in range(1,5):
        folder = root/f'ur{i:02d}'
        timing = audit(folder,[])
        (folder/'checks/timing.json').write_text(json.dumps(timing,indent=1,allow_nan=False)+'\n')
        rows,models = inputs(folder)
        models['constrained'] = refit(rows,models['parent'])
        require(evaluate(models,rows)['summary']['constrained']['losses']==0,
                'lost a known feasible translation decision')
        jobs[i] = rows,models
    report = {}
    for i,(source,models) in jobs.items():
        other = i+2 if i<=2 else i-2
        target = jobs[other][0]
        require({r['draw'] for r in source}.isdisjoint(r['draw'] for r in target),'shared draw')
        report[f'{i}-on-{other}'] = evaluate(models,target)
    return report


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--prefixes',nargs='+')
    args=parser.parse_args()
    if args.prefixes:
        folder=args.root/'ur01'
        result=grouped(folder,args.prefixes)
        (folder/'checks/timing-fit-prefix.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
        print(result['summary'])
        raise SystemExit(0)
    report=run(args.root)
    (args.root/'checks/timing-transfer.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    for k,v in report.items():
        print(k,v['summary'])
