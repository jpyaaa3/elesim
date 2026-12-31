"""Recheck zero-speed CTS retention against the existing public forward-turn cohort."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import checked_path, require, read, fingerprint
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_decel_balance import sources as cohort
from .go2_robust_fore_edge import inspect
from .go2_robust_training_audit import replay
from .go2_robust_stable_trials import score


def sources(root, job):
    for c, path, row in cohort(root, job):
        if c['key'] in ('WQ','WE'):
            require(c['cmd'][0] > 0 and not c['event_stop'].get('catch_limit'), 'wrong handoff')
            yield c, path, row


def audit(folder, preview):
    plan = folder/'plans'/(folder.name+'.json')
    pairs = list(sources(folder.parent, folder.name))
    require(pairs and read(plan)==[c for c,_,_ in pairs], 'different cohort')
    with np.load(folder/'src/home_gait/loaded_stand.npz') as s:
        stand = dict(s)
    out = []
    for c, path, row in pairs:
        actor = checked_path(folder,'plans/'+row['actor']+'.npz',c['robust']['sha256'])
        with np.load(path) as old:
            before = dict(old)
        prior = inspect(before)
        age = prior['handoff']
        expected = prior['trigger'] and 24 <= age < 36
        item = dict(name=c['name'], trigger=expected, before=row['passed'], sha=row['sha'], age=age)
        if not preview:
            file = folder/'results'/(c['name']+'.npz')
            with np.load(file) as data:
                z = dict(data)
            require(json.loads(str(z['case']))==c and str(z['plan_hash'])==fingerprint(plan)
                    and str(z['rl_checkpoint'])==fingerprint(actor), 'unregistered result')
            replay(z, c, actor, stand['feet'])
            effect = contrast(before, z, role='edge')
            first = effect['first_write']
            after = inspect(z)
            if expected:
                require(first==c['n']+age and effect['next_tick'] and after['handoff']>age
                        and z['robust_phase'][first]=='decel', 'unexpected transition')
                np.testing.assert_array_equal(z['robust_feedback'][:first+1],
                                              before['robust_feedback'][:first+1])
            else:
                require(first is None, 'unrequested motor change')
                np.testing.assert_array_equal(z['rows'],before['rows'])
            item.update(after=score(file,c,z,stand), effect=effect, new_age=after['handoff'],
                        order=after['order'], tilt=np.max(abs(z['rows'][c['n']:,4:6]),axis=0).tolist())
        out.append(item)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    result = audit(args.folder,args.preview)
    target = args.folder/'checks'/('preview.json' if args.preview else 'edge.json')
    target.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(len(result),sum(r['trigger'] for r in result))
