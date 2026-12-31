"""Compare recorded credit to walking credit on ties, across independent train seeds."""
import argparse
from pathlib import Path
import json

import numpy as np

from .go2_robust_acceptance_registry import require, read, checked_path
from ..experiments.go2_robust_context import fit_examples, load


def fit(rows,initial,walk_ties):
    w,v=initial
    samples=[[] for _ in w]
    for r in rows:
        a,b=r['off'],r['on']
        key='walk' if walk_ties and a['passed'] and b['passed'] else 'total'
        samples[r['head']].append((np.array(r['features']),b[key]-a[key],.5*(a[key]+b[key])))
    return fit_examples(samples,w,v)[:2]


def inputs(folder):
    job=folder.name
    reg=read(folder/'checks/training.json')
    def model(rel):
        sha=reg['files'][job+'/'+rel]
        return load(checked_path(folder,rel,sha),sha)
    initial=model('plans/initial.npz')
    version=1 if job.startswith('xc') else 3
    actual=model('results/'+reg['role']+f'-v{version}.npz')
    require(initial[2]+1==actual[2]==version,'not the recorded update')
    rows=read(folder/'checks/transfer-credit.json')['rows']
    require(len({r['draw'] for r in rows})==len(rows),'duplicate pair')
    heads=sorted({r['head'] for r in rows})
    full=fit(rows,initial[:2],False)
    for i in (0,1):
        np.testing.assert_allclose(actual[i][heads],full[i][heads],atol=1.e-9,rtol=0.)
    alternative=fit(rows,initial[:2],True)
    return rows,dict(parent=initial[0],recorded=full[0],walk_ties=alternative[0])


def evaluate(models,rows):
    result=[]
    for r in rows:
        h,x=r['head'],np.array(r['features'])
        decisions={k:int(v[h]@x>0.) for k,v in models.items()}
        outcome={k:r['on' if v else 'off'] for k,v in decisions.items()}
        result.append(dict(draw=r['draw'],command=r['off']['command'],decisions=decisions,
                           outcome=outcome,delta=r['delta']))
    report={}
    for key in models:
        choices=[r['outcome'][key] for r in result]
        reference=[r['outcome']['parent'] for r in result]
        report[key]=dict(enabled=sum(r['decisions'][key] for r in result),
                         wins=sum(x['passed'] and not y['passed'] for x,y in zip(choices,reference)),
                         losses=sum(not x['passed'] and y['passed'] for x,y in zip(choices,reference)),
                         passed=sum(x['passed'] for x in choices),
                         tracking=float(np.mean([x['tracking'] for x in choices])),
                         walking=float(sum(x['walk'] for x in choices)),
                         total=float(sum(x['total'] for x in choices)))
    return dict(rows=result,summary=report)


def analyze(root,prefix):
    data={i:inputs(root/f'{prefix}{i:02d}') for i in range(1,5)}
    out={}
    for i,(train,models) in data.items():
        other=i+2 if i<=2 else i-2
        target=data[other][0]
        require({r['draw'] for r in train}.isdisjoint(r['draw'] for r in target),'overlapping seed')
        out[f'{i}-on-{other}']=evaluate(models,target)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('prefix',choices=('xc','ur'))
    args=parser.parse_args()
    report=analyze(args.root,args.prefix)
    (args.root/'checks'/('transfer-refit-'+args.prefix+'.json')).write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    for name,value in report.items():
        print(name,[(k,s['enabled'],s['passed'],round(s['tracking']*100,4),round(s['total'],3)) for k,s in value['summary'].items()])
