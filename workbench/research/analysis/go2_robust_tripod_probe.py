"""Recompute the second-toe order decision using delivered sample timestamps."""
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import require, read, fingerprint
from .go2_robust_acceptance_trials import rescore
from .go2_robust_training_audit import delivered, replay
from ..experiments.go2_robust_tripod_order import margins, select


def order_events(raw, enabled):
    feedback = raw['robust_feedback']
    entry = int(raw['entry'])
    events = [row for row in raw['landing_log'] if row[4]==0 and int(row[5]).bit_count()==1]
    require(len(events)==len(raw['order_log']), 'order count')
    changes = []
    for event, record in zip(events,raw['order_log']):
        k,t,_,actual,_,done = map(int,event[:6])
        age, first, old, new = map(int,record[:4])
        require(done == 1<<first and k == entry+age, 'bad handover instant')
        sample = feedback[k]
        feet = sample[40:].reshape(4,3)
        origin = raw['rows'][t,1:4]
        height = origin[2] - np.median(feet[:,2])
        m = margins(feet,origin,sample[6:9])
        loads = sample[12:16]
        np.testing.assert_allclose(record[4:], np.r_[height,m,loads],atol=1.e-6,rtol=1.e-6)
        require(select(old,[first],loads,m,height) == new and actual == (new if enabled else old),
                'different foot selection')
        if new != old:
            changes.append(dict(tick=k,from_leg=old,to_leg=new,old_mm=float(1000*m[old]),
                                new_mm=float(1000*m[new]),approved=bool(event[7])))
    return changes


def audit(folder):
    prior = folder.parent/'ca01'
    plan = folder/'plans'/'aq04.json'
    sha = fingerprint(plan)
    require(sha == 'ff678a314625de799c54976c51ea7d3ba30888828e214c8df7f55c2f83b16efb',
            'changed order diagnostic')
    parents = {p['name']:p for p in read(prior/'plans/ca01.json') if p['key'] in ('AQ','DE')}
    original = {r['sha256'] for r in read(prior/'checks/assessment.json')['rows']}
    with np.load(folder/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        stand = dict(z)
    expected = {(key,True) for key in parents}|{(key,False) for key,p in parents.items() if p['n']==365}
    result = []
    for case in read(plan):
        name = case['name']
        parent = name.rsplit('-',1)[0]
        enabled = case['tripod_order_probe']
        expected.remove((parent,enabled))
        p = parents[parent]
        require(case==dict(p,name=name,tripod_order_probe=enabled), 'changed condition')
        actor = folder/'plans'/Path(p['robust']['path']).name
        require(fingerprint(actor)==p['robust']['sha256'], 'changed actor')
        path = folder/'results'/(name+'.npz')
        control = prior/'results'/(parent+'.npz')
        require(fingerprint(control) in original, 'unverified baseline')
        with np.load(path,allow_pickle=False) as z, np.load(control,allow_pickle=False) as old:
            raw = dict(z)
            require(json.loads(str(raw['case']))==dict(case,boot=True)
                    and str(raw['plan_hash'])==sha, 'input mismatch')
            delivered(raw,case)
            err = replay(raw,case,actor,stand['feet'])
            changes = order_events(raw,enabled)
            size = min(len(raw['write']),len(old['write']))
            write = np.flatnonzero((raw['write'][:size,7:]!=old['write'][:size,7:]).any(axis=1))
            motion = np.flatnonzero((raw['rows'][:size+1,1:56]!=old['rows'][:size+1,1:56]).any(axis=1))
            if not enabled or not changes:
                for field in ('write','rows','stages','landing_log','trace','fault','robust_targets'):
                    np.testing.assert_array_equal(raw[field],old[field])
            if write.size:
                require(changes and enabled and changes[0]['tick'] <= write[0]
                        and motion.size and motion[0]==write[0]+1,'noncausal motor change')
            else:
                np.testing.assert_array_equal(raw['rows'],old['rows'])
        role = 'off' if 'ablate' in p else ('dr-' if parent.endswith('ct01') else 'nominal-')+'1216201'
        score = rescore(path,p,stand,role)
        result.append(dict(name=name,sha256=fingerprint(path),replay_error=err,proposals=changes,
                           first_motor=int(write[0]) if write.size else None,score=score))
    require(not expected, 'missing order cases')
    return result


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    folder = parser.parse_args().folder
    result = audit(folder)
    (folder/'checks/order.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for r in result:
        s = r['score']
        print(r['name'],len(r['proposals']),r['first_motor'],round(s['roll'],2),
              s.get('final_hold','aborted'),s['status'],s['reason'])
