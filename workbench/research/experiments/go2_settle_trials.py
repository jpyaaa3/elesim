"""Register one post-landing correction on the 32 former admission holdouts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .go2_lead_trials import DOMAINS, KEYS, LANES, Reference
from .go2_precision_trials import digest, immutable


VALIDATION = 'afcfb0c231879c3fb012573afbb5b21b1b5342e37f8f9682935a1a046f6c6052'
PLANS = '9bcf98a28179f49afab3b9150ae4953e3f71b78f99afc3a32c74b374ed2e8c4c'
SEED = 1216317


def corrected(case):
    if (case.get('observation_lead') != 'admit' or case.get('path') != 'D2'
            or case.get('group') != 'X' or case.get('delay') != 2
            or set(case).intersection(('timed_settle', 'arm_settle', 'correction', 'switch'))):
        raise ValueError('Expected the original 20 ms admission controller')
    return dict(case, name='settle-'+case['name'], timed_settle=True)


def controls(root):
    out = root/'scope'
    table = out/'checks/validation.csv'
    manifest = out/'checks/validation-plans.json'
    if digest(table) != VALIDATION or digest(manifest) != PLANS:
        raise ValueError('Changed admission reference')
    with table.open(newline='') as stream:
        data = {d['name']: d for d in csv.DictReader(stream) if d['policy'] == 'admit'}
    refs = []
    for lane, sha in json.loads(manifest.read_text())['plans'].items():
        plan = out/'plans'/(lane+'.json')
        if digest(plan) != sha:
            raise ValueError('Changed admission plan')
        for c in json.loads(plan.read_text()):
            if c.get('observation_lead') != 'admit':
                continue
            row = data.pop(c['name'])
            path = out/'results'/(c['name']+'.npz')
            if (row['plan_hash'] != sha or row['condition'] != c['condition']
                    or row['verified'] != 'True' or row['safe'] != 'True' or digest(path) != row['sha256']):
                raise ValueError('Changed admission evidence '+c['name'])
            refs.append(Reference(c, path, lane, sha, dict(id='', boot=[lane]),
                                  row['task_pass'] == 'True', row['sha256']))
    counts = Counter((r.case['domain'], r.case['key']) for r in refs)
    if (data or counts != {(d, k): 1 for d in DOMAINS for k in KEYS}
            or sum(r.passed for r in refs) != 30):
        raise ValueError('Incomplete admission references')
    return refs


def historical(root):
    """Collect prior physical draws, including sealed cases and unused reservations."""
    previous = defaultdict(set)

    def collect(node):
        if isinstance(node, list):
            for item in node:
                collect(item)
        elif isinstance(node, dict):
            for k in ('mu', 'seed', 'noise_seed', 'gain', 'gyro_sigma'):
                if isinstance(node.get(k), (int, float)):
                    previous[k].add(node[k])
            if node.get('domain') in DOMAINS and node.get('key') in KEYS and isinstance(node.get('n'), int):
                previous[node['domain']+'-'+node['key']].add(node['n'])
            for value in node.values():
                collect(value)

    for pattern in ('**/plans/*.json', '**/checks/reserv*.json', 'sealed/*.json', 'checks/*.json'):
        for path in root.glob(pattern):
            if root/'settle' not in path.parents:
                collect(json.loads(path.read_text()))
    return {k: sorted(v) for k, v in previous.items()}


def reserve(cases, previous):
    """Draw new releases for each command and keep the exact plant-specific controller."""
    table = {(c['domain'], c['key']): c for c in cases}
    if len(table) != 32 or len(cases) != 32:
        raise ValueError('Missing development conditions')
    rng = np.random.default_rng(SEED)
    fresh = []
    times = set(range(352, 396))
    used = {np.float32(.8*m) for m in previous.get('mu', [])}
    used.update(np.float32(.8*c['mu']) for c in cases)
    for i, domain in enumerate(DOMAINS):
        if not i % 2:
            turns = rng.permutation(list('QQEE'))
        for axis, turn in zip('WSAD', turns, strict=True):
            key = axis+(turn if not i % 2 else 'E' if turn == 'Q' else 'Q')
            old = table[domain, key]
            label = domain+'-'+key
            n = int(rng.choice(sorted(times - set(previous.get(label, [])) - {old['n']})))
            times.remove(n)
            condition = 'N-settle-'+label
            c = dict(old, condition=condition, name=condition+'-admit', n=n,
                     mu=float(rng.uniform(.93, 1.07)), gain=float(rng.uniform(.95, 1.025)),
                     gyro_sigma=float(rng.uniform(.004, .012)), seed=int(rng.integers(4100000, 4200000)),
                     noise_seed=int(rng.integers(4200000, 4300000)),
                     push=float(rng.uniform(.24, .5)) if domain.startswith('X') else 0.)
            applied = np.float32(.8*c['mu'])
            if applied in used:
                raise ValueError('Repeated friction at simulator precision')
            used.add(applied)
            fresh.append(c)
    for k in ('seed', 'noise_seed', 'gain', 'gyro_sigma'):
        if len({c[k] for c in fresh} - set(previous.get(k, [])) - {c[k] for c in cases}) != 16:
            raise ValueError('Repeated random draw '+k)
    if Counter(c['key'] for c in fresh) != {k: 2 for k in KEYS}:
        raise ValueError('Expected two trials per command')
    return fresh


def plans(cases, validate=False):
    for lane in LANES:
        items = []
        for i, c in enumerate(x for x in cases if x['domain'].startswith(lane)):
            if validate:
                trial = [c, corrected(c)]
                items.extend(trial[::-1] if i % 2 else trial)
            else:
                items.append(corrected(c))
        yield ('settleCheck' if validate else 'settle')+lane, items


def lock(out, batches, create):
    return {name: immutable(out/'plans'/(name+'.json'), batch, create=create)
            for name, batch in batches.items()}


def register(root, *, create=False):
    out = root/'settle'
    checks = out/'checks'
    refs = controls(root)
    if create:
        checks.mkdir(parents=True, exist_ok=True)
        (out/'plans').mkdir(exist_ok=True)
    prior = checks/'prior.json'
    previous = json.loads(prior.read_text()) if prior.exists() else historical(root)
    cases = [r.case for r in refs]
    fresh = reserve(cases, previous)
    batches = dict(plans(cases))
    fixed = dict(seed=SEED, parent=PLANS, scores=VALIDATION,
                 prior=immutable(prior, previous, create=create),
                 reserved=immutable(checks/'reserved.json', fresh, create=create),
                 originals={r.case['name']: r.sha256 for r in refs},
                 development=lock(out, batches, create))
    immutable(checks/'registration.json', fixed, create=create)
    return refs, batches, fresh


def validation(root, fresh, *, create=False):
    out = root/'settle'
    checks = out/'checks'
    decision = checks/'candidate.json'
    verdict = json.loads(decision.read_text())
    if (verdict['chosen'] != 'timed_settle'
            or verdict['registration'] != digest(checks/'registration.json')
            or verdict['measurements'] != digest(checks/'development.csv')
            or verdict['pairs'] != digest(checks/'development-pairs.csv')
            or fresh != json.loads((checks/'reserved.json').read_text())):
        raise ValueError('No verified timed settle controller')
    batches = dict(plans(fresh, validate=True))
    immutable(checks/'validation-plans.json',
              dict(candidate=digest(decision), plans=lock(out, batches, create)), create=create)
    return batches


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path)
    args = parser.parse_args()
    refs, batches, fresh = register(args.root, create=not args.validate)
    if args.validate:
        from ..analysis.go2_settle_trials import development
        if not development(args.root, refs, batches, args.results):
            print('Development gate failed. Validation remains sealed.')
            return
        batches = validation(args.root, fresh, create=True)
    for lane, items in batches.items():
        print(lane, len(items), digest(args.root/'settle/plans'/(lane+'.json')))
    print('Reserved', len(fresh), digest(args.root/'settle/checks/reserved.json'))


if __name__ == '__main__':
    main()
