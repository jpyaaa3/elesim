"""Score each controller and verify direct side-force effects on the H4 plant."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import fingerprint
from .go2_compound_transitions import write_table
from .go2_lateral_validation import rate, compare_pair
from .go2_repair_sensing import force_effect
from ..experiments.go2_payload_push import draws, paired, read_choices


REGISTERED = 'd976e8ffb3d72f65f4d98f6a6e1441f794f56aa7b474b85d9893bb4d9773672e'


def first_change(c):
    if c['joint_response'].get('trim_yaw'):
        return 0
    return c['n'] if c['event_stop'].get('front_pair') else c['n']+24


def pulse(off, on):
    # Audited runs can terminate early. The noise sequence must agree up to
    # the shorter run. Keep failures in the denominator in either case.
    if min(len(off['rows']), len(on['rows'])) <= 110:
        return dict(response_in_requested_direction=None)
    length = min(len(off['domain_gyro_noise']), len(on['domain_gyro_noise']))
    def prefix(z):
        return {k: z[k][:length] if k=='domain_gyro_noise' else z[k] for k in
                ('domain_gyro_noise', 'stand', 'mu', 'history0', 'arm0', 'servo_gain',
                 'domain_force', 'rows', 'write')}
    return force_effect(prefix(off), prefix(on))


def audit(root):
    out = root/'payload'
    plan = out/'plans/payloadH4.json'
    choice = read_choices(root)
    expected = [c for d in draws() for c in paired(d, choice)]
    if (fingerprint(out/'checks/reserved.json') != REGISTERED or
            json.loads(plan.read_text()) != expected):
        raise ValueError('Modified paired study')
    with np.load(out/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        ref = {k: z[k] for k in ('body', 'feet', 'joints', 'rpy')}
    records, results, paths = [], {}, {}
    for c in expected:
        path = out/'results'/(c['name']+'.npz')
        key = c['key']
        active = bool(c['push'])
        policy = c['name'].rsplit('-', 1)[1]
        index = key, policy, active
        if index in results:
            raise ValueError('Duplicate physical trial')
        d = rate(path, c, plan.stem, fingerprint(plan), ref, policy)
        if policy != 'base':
            compare_pair(paths[key, 'base', active], path, first_change(c))
        prior = results.get((key, 'base', active), d)
        d.update(lost=bool(prior['task_pass'] and not d['task_pass']),
                 gained=bool(d['task_pass'] and not prior['task_pass']))
        records.append(d)
        results[index] = d
        paths[index] = path
    effects = []
    for key, policy, active in results:
        if not active:
            continue
        before = results[key, policy, False]
        after = results[key, policy, True]
        with (np.load(paths[key, policy, False], allow_pickle=False) as off,
              np.load(paths[key, policy, True], allow_pickle=False) as on):
            effect = pulse(off, on)
        effects.append(dict(key=key, policy=policy, unforced=before['task_pass'],
                            forced=after['task_pass'], unforced_ticks=before['final_ticks'],
                            forced_ticks=after['final_ticks'], forced_violation=after['first_cause'],
                            **effect))
    write_table(out/'checks/scores.csv', records)
    write_table(out/'checks/force.csv', effects)
    for active in (False, True):
        for policy in ('base', 'combined'):
            rows = [r for r in records if bool(r['push']) == active and r['policy']==policy]
            print('force', active, policy, sum(r['task_pass'] for r in rows), '/', len(rows),
                  'lost', sum(r['lost'] for r in rows), 'new', sum(r['gained'] for r in rows))
    print('Matched force responses', sum(bool(r['response_in_requested_direction']) for r in effects),
          '/', len(effects))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    audit(**vars(parser.parse_args()))
