"""Recompute the V2 brake update using only measured, directionally aligned credit."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from ..experiments import go2_robust_context as ctx

PREFIX = {
    'xr01': '1795ba9ba2e6759703de26a5f592857d7d870487d83a6c86b61cbbf2de4bbc61',
    'xr02': '66ff0327e217c552df5d15c49cff11c7d880c5e32fb10ef5bac85bbdaaca8d63',
}


def classify(off, on, gain):
    """A tie can inform the prior but cannot independently reverse it."""
    require(np.isfinite(gain), "invalid paired return")
    if off['passed'] != on['passed']:
        direction = 1 if on['passed'] else -1
        return 'outcome' if direction*gain > 0 else 'conflict'
    if not on['passed']:
        return 'both_failed'
    delta = off['stand']['stable_tick'] - on['stand']['stable_tick']
    if abs(delta) < 2:  # One 50 Hz control interval.
        return 'tie'
    return 'settling' if delta*gain > 0 else 'conflict'


def fit(root, job, dest):
    folder = root/job
    report = read(folder/'checks/training.json')
    def path(rel):
        return checked_path(folder,rel,report['files'][job+'/'+rel])
    prefix = read(checked_path(folder,'checks/prefix-64.json',PREFIX[job]))
    plan = read(path('plans/'+job+'.json'))
    require(prefix['steps']==76064 and len(prefix['pairs'])==64 and not report['refit']['discarded'],
            'requires all 64 matched primary pairs')
    w,v,k = ctx.load(path('plans/initial.npz'),report['refit']['from_sha256'])
    require(k==2, 'incorrect prior')
    batch = []
    for c in plan[:128]:
        require(c['split']=='train' and not c['train_reserve'],'outside primary training')
        with np.load(path('results/'+c['name']+'.credit.npz'), allow_pickle=False) as z:
            batch.append((c,dict(z)))
    original,reasons = ctx.matched(batch)
    require(not any(reasons), 'unpaired credit')
    observed,critic,_ = ctx.fit_examples(original,w,v)
    previous,old_v,stage = ctx.load(path('results/'+report['role']+'-v3.npz'),report['stats']['actor'])
    require(stage==3, 'wrong update')
    for x,y in ((previous,observed),(old_v,critic)):
        np.testing.assert_allclose(x,y,rtol=0,atol=1e-10)
    updated = [[] for _ in original]
    records = []
    for slot,pair in enumerate(prefix['pairs']):
        rows = pair['rows']
        require(slot==pair['slot'] and len(rows)==2 and not any(pair['excluded']), 'incomplete slot')
        for (case,credit),row in zip(batch[2*slot:2*slot+2],rows,strict=True):
            require(case['name']==row['name'] and case['train_slot']==slot and
                    report['files'][job+'/results/'+case['name']+'.npz']==row['sha256'], 'case mismatch')
            option=credit['options'][int(credit['experiment'][0])]
            require(option[2]==row['selected'] and option[0]>=case['n'],'non-brake selection')
        head=ctx.head(int(option[1]),option[7:])
        x,gain,mean=original[head][len(updated[head])]
        np.testing.assert_array_equal(x,option[7:])
        off,on=sorted(rows,key=lambda z:z['selected'])
        require(abs(gain-(on['value']-off['value']))<1e-9,'return mismatch')
        reason=classify(off,on,gain)
        # Keep the local V2 score as the regression target at ambiguous inputs.
        # The critic still learns the actual return on both actions.
        target = gain if reason in ('outcome','settling') else float(x@w[head])
        updated[head].append((x,target,mean))
        records.append(dict(slot=slot,head=head,reason=reason,channel=int(option[1]),
                            old=float(x@w[head]),gain=float(gain),target=float(target)))
    actor,predicted,stats=ctx.fit_examples(updated,w,v)
    np.testing.assert_array_equal(predicted,critic)
    for h in range(len(w)):
        if not any(r['head']==h and r['reason'] in ('outcome','settling') for r in records):
            np.testing.assert_allclose(actor[h],w[h],atol=1e-10,rtol=0)
            actor[h]=w[h]
    out=dest/(job+'.npz')
    if not out.exists():
        ctx.save(out,actor,predicted,3)
    a,b,version=ctx.load(out,fingerprint(out))
    require(version==3,'checkpoint version')
    np.testing.assert_array_equal(a,actor)
    np.testing.assert_array_equal(b,predicted)
    return dict(actor=fingerprint(out),source=report['refit']['from_sha256'],training=PREFIX[job],
                counts=dict(Counter(r['reason'] for r in records)),
                changed=np.flatnonzero(np.any(w!=actor,axis=1)).tolist(),records=records)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    dest=root/'checks/outcome'
    dest.mkdir(exist_ok=True)
    runs={job:fit(root,job,dest) for job in PREFIX}
    (dest/'updates.json').write_text(json.dumps(runs,indent=2,allow_nan=False)+'\n')
    for job,r in runs.items():
        print(job,r['counts'],r['changed'])
