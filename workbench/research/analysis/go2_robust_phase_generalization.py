"""Leave out both stopping times of one training draw before predicting either choice."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from ..experiments.go2_robust_context import load, head, fit_examples
from .go2_robust_acceptance_registry import checked_path, read, require


def predict(observations, old, critic, actual):
    def fit(omit):
        examples = [[] for _ in old]
        for group, h, x, gain, mean in observations:
            if group != omit:
                examples[h].append((x, gain, mean))
        return fit_examples(examples, old, critic)[0]
    np.testing.assert_allclose(fit(None), actual, atol=1.e-10, rtol=0.)
    held = {g:fit(g) for g, *_ in observations}
    return [dict(group=g, head=h, gain=gain, parent=bool(old[h]@x>0),
                 fitted=bool(actual[h]@x>0), excluded=bool(held[g][h]@x>0))
            for g,h,x,gain,_ in observations]


def summary(rows):
    out = {}
    for name in ('parent','fitted','excluded'):
        selected = [r for r in rows if r[name]]
        out[name] = dict(changed=sum(r[name]!=r['parent'] for r in rows),
                         agrees=sum((2*int(r[name])-1)*r['gain']>0 for r in rows),
                         gain_sum=sum(r['gain'] for r in selected),
                         delta_vs_parent=sum((int(r[name])-int(r['parent']))*r['gain'] for r in rows),
                         outcome_delta=sum((int(r[name])-int(r['parent']))*r['pass_diff'] for r in rows))
    return out


def observations(folder):
    job = folder.name
    require(job in ('zq01','zq02','zq03','zq04'), 'public phase training only')
    reg = read(folder/'checks/training.json')
    def source(rel):
        return checked_path(folder, rel, reg['files'][job+'/'+rel])
    old, critic, step = load(folder/'plans/initial.npz',reg['refit']['from_sha256'])
    actual, _, end = load(folder/'results'/(reg['role']+'-v3.npz'),reg['stats']['actor'])
    require((step,end)==(2,3), 'wrong update')
    plan = read(source('plans/'+job+'.json'))
    ledger = read(folder/'checks/veto-credit.json')['rows']
    outcomes = {r['pair']:r for r in ledger}
    require(len(ledger)==len(outcomes)==len(reg['refit']['effects']), 'missing event')
    data, labels, used = [], [], set()
    for i in range(0,len(plan),2):
        a,b = plan[i:i+2]
        pair = a['robust']['noise']
        if pair not in outcomes:
            continue
        item = outcomes[pair]
        require(a['split']==b['split']=='train' and a['seed']==b['seed']==plan[i//4*4]['seed']
                and b['robust']['noise']==pair and pair not in used, 'unmatched world')
        used.add(pair)
        samples = {}
        for c in (a,b):
            with np.load(source('results/'+c['name']+'.credit.npz'), allow_pickle=False) as z:
                k = int(z['experiment'][0])
                option = z['options'][k]
                branch = 'on' if option[2] else 'off'
                value = float(z['returns'][k])
                require(item[branch]['name']==c['name'] and item[branch]['value']==value,
                        'outcome ledger mismatch')
                samples[branch] = (option,value)
        (on,p),(off,q) = samples['on'],samples['off']
        np.testing.assert_array_equal(on[7:],off[7:])
        h = head(int(on[1]),on[7:])
        require(item['head']==h and item['gain']==p-q, 'wrong gain')
        data.append((i//4,h,on[7:],p-q,.5*(p+q)))
        labels.append(item)
    require(used==set(outcomes), 'unseen event')
    return data,labels,old,critic,actual,{c['seed'] for c in plan}


def audit(folder):
    data,labels,old,critic,actual,_ = observations(folder)
    rows = predict(data,old,critic,actual)
    for r,item in zip(rows,labels,strict=True):
        require(r['parent']==item['v2'] and r['fitted']==item['v3'], 'wrong original prediction')
        r.update(action=item['action'], pair=item['pair'], cmd=item['cmd'],
                 pass_diff=int(item['on']['passed'])-int(item['off']['passed']))
    return dict(rows=rows, total=summary(rows),
                by_action={a:summary([r for r in rows if r['action']==a])
                           for a in sorted({r['action'] for r in rows})})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    for folder in parser.parse_args().folders:
        report = audit(folder)
        (folder/'checks/phase-generalization.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(folder.name, report['total'])
