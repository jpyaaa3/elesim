"""Independent rerun of the stance-height-aware brake and its held-out pairs."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np

from ..analysis.go2_precision_trials import save_table
from ..analysis.go2_tripod_trials import compare, score, verify_inputs
from .go2_precision_trials import digest, immutable
from .go2_tripod_trials import register, variant

RECEIVE = 'f7d35d804fff995c715d861875e2f97b597830d568335834806af8e6de2afe48'
PARENT_DECISION = '06983604fc8436755639b23a1501e775054081434518ac772843a167437e9037'
RESERVED = 'a9183e4d2237502d03ae27ad42e68e2545e396ff0daa1379afb3bf0c208701dc'


def receive(case):
    d = variant(case)
    d['event_stop']['three_axis'] = 'receive'
    d['name'] = case['condition']+'-receive'
    return d


def controls(root):
    refs, _, draws = register(root)
    folder = root/'capture'
    verify_inputs(folder)
    checks = folder/'checks'
    if (digest(checks/'candidate.json') != PARENT_DECISION or
            (folder/'plans/captureTest.json').exists() or digest(checks/'reserved.json') != RESERVED):
        raise ValueError('Missing independent evaluation set')
    table = checks/'development.csv'
    if digest(table) != json.loads((checks/'candidate.json').read_text())['measurements']:
        raise ValueError('Changed parent measurements')
    with table.open(newline='') as stream:
        prior = {d['condition']: d for d in csv.DictReader(stream) if d['mode']=='capture'}
    if len(prior) != 16 or sum(d['task_pass']=='True' for d in prior.values()) != 15:
        raise ValueError('Incomplete comparison')
    return refs, prior, draws


def eligible(rows):
    if len(rows)!=16 or len({r['condition'] for r in rows})!=16:
        raise ValueError('Expected all development conditions')
    # Preserve the successes of both D2 and the intervening capture study.
    return (all(r['safe'] and r['verified'] and not r['lost'] for r in rows)
            and any(r['gained'] for r in rows))


def pairs(root, refs, prior, draws, *, validate=False, submit=False):
    out = root/'receive'
    checks = out/'checks'
    lane = 'receiveTest' if validate else 'receiveDev'
    if validate:
        cases = draws
        schedule = []
        for j, c in enumerate(draws):
            seq = [c, receive(c)]
            schedule.extend(seq[::-1] if (j+j//4)%2 else seq)
    else:
        cases = [r.case for r in refs]
        schedule = list(map(receive, cases))
    if len(schedule) != 16 or len({c['name'] for c in schedule}) != 16:
        raise ValueError('Incomplete registration')
    plan = immutable(out/'plans'/(lane+'.json'), schedule, create=submit)
    if immutable(checks/'reserved.json', draws, create=submit) != RESERVED:
        raise ValueError('Original held-out inputs changed')
    immutable(checks/(lane+'.json'), dict(parent=PARENT_DECISION, inputs=plan, reserved=RESERVED),
              create=submit)
    if submit:
        print(lane, len(schedule), plan)
        return
    rows, trials = [], []
    with np.load(root/'src/home_gait/loaded_stand.npz', allow_pickle=False) as z:
        stand = {k:z[k] for k in ('body','feet','joints','rpy')}
    for j, c in enumerate(cases):
        proposal = receive(c)
        after = out/'results'/(proposal['name']+'.npz')
        d = score(after, proposal, lane, plan, stand, 'receive')
        if validate:
            before = out/'results'/(c['name']+'.npz')
            b = score(before, c, lane, plan, stand, 'base')
            passed = b['task_pass']
        else:
            ref = refs[j]
            before = ref.file
            b = score(before, c, ref.lane, ref.plan, stand, 'base', ref.freeze)
            if b['sha256'] != ref.sha256 or b['task_pass'] != ref.passed:
                raise ValueError('Original score mismatch')
            p = prior[d['condition']]
            previous = root/'capture/results'/(p['name']+'.npz')
            if digest(previous) != p['sha256']:
                raise ValueError('Changed prior trajectory')
            changes = compare(previous, after, proposal)
            if changes['first_request_change'] is not None:
                raise ValueError('Stance selection changed the CTS request')
            d['motor_change_vs_capture'] = changes['first_motor_change']
            d['capture_pass'] = p['task_pass']=='True'
            passed = b['task_pass'] or d['capture_pass']
        if not b['verified'] or not d['verified']:
            raise ValueError('Unverified pair')
        d.update(compare(before, after, proposal))
        d.update(lost=bool(passed and not d['task_pass']),
                 gained=bool(not b['task_pass'] and d['task_pass']))
        rows.extend((b,d))
        trials.append(d)
    label = 'validation' if validate else 'development'
    table = checks/(label+'.csv')
    save_table(table, rows)
    print(label, 'D2', sum(r['task_pass'] for r in rows[::2]),
          'receive', sum(r['task_pass'] for r in trials), '/', len(trials),
          'safe', sum(r['safe'] for r in trials), 'lost', sum(r['lost'] for r in trials))
    if not validate:
        accepted = eligible(trials)
        immutable(checks/'decision.json', dict(accepted=accepted, measurements=digest(table),
                   plan=plan, inputs=digest(checks/'inputs.sha256')), create=True)
        return accepted


def run(root, submit=False, validate=False):
    args = controls(root)
    if submit and not validate:
        return pairs(root, *args, submit=True)
    folder = root/'receive'
    index = folder/'checks/inputs.sha256'
    if digest(index) != RECEIVE:
        raise ValueError('New controller input fingerprint')
    for line in index.read_text().splitlines():
        value, path = line.split('  ', 1)
        if digest(folder/path) != value:
            raise ValueError('Changed input '+path)
    accepted = pairs(root, *args)
    print('Eligible', accepted)
    if validate and accepted:
        pairs(root, *args, validate=True, submit=submit)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--submit', action='store_true', help='Write registered plan without running physics')
    p.add_argument('--validate', action='store_true')
    run(**vars(p.parse_args()))
