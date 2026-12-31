"""Register the floor return comparison against the 24 original X references."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .go2_lead_trials import KEYS, Reference
from .go2_precision_trials import digest, immutable

SEED = 1216341
DOMAINS = ('X1', 'X2')
LATERAL = ('AQ', 'AE', 'DQ', 'DE')
PRIOR = (
    ('settleX', 'development', 'fcb12844243c5712e93d845d5a266b38de68797954f31f3594121541cd715d93',
     '0c6cd6c9ee96c88fa73ba57198b81153d4bdff917d0833eec49336245a3b372d'),
    ('settleCheckX', 'validation', '4cd63b9dadff5df2c74babf28dce102f18621fd98d7f8bcce61d95e462c3de0d',
     '80a48c981fcf81d3bb84a3cbdd3d6050c7ec2d9d20d7c7d8b3f7c7e9216c2cff'),
)


def corrected(c):
    if (c.get('timed_settle') is not True or 'floor_return' in c or c.get('delay') != 2
            or c.get('domain') not in DOMAINS or c.get('key') not in KEYS
            or c.get('group') != 'X' or c.get('observation_lead') != 'admit' or c.get('path') != 'D2'):
        raise ValueError('Expected a timed 20 ms X reference')
    return dict(c, name='floor-'+c['name'], floor_return=True)


def controls(root):
    out = root/'settle'
    refs = []
    for lane, cohort, plan_sha, table_sha in PRIOR:
        plan, table = out/'plans'/(lane+'.json'), out/'checks'/(cohort+'.csv')
        if digest(plan) != plan_sha or digest(table) != table_sha:
            raise ValueError('Changed timed settling source '+lane)
        with table.open(newline='') as f:
            rows = {d['name']: d for d in csv.DictReader(f)
                    if d['domain'] in DOMAINS and d['policy'] == 'timed_settle'}
        for c in json.loads(plan.read_text()):
            if not c.get('timed_settle'):
                continue
            d = rows.pop(c['name'])
            path = out/'results'/(c['name']+'.npz')
            if (d['condition'] != c['condition'] or d['plan_hash'] != plan_sha
                    or d['verified'] != 'True' or digest(path) != d['sha256']):
                raise ValueError('Unverified reference '+c['name'])
            refs.append(Reference(c, path, lane, plan_sha, dict(id='', boot=[lane]),
                                  d['task_pass'] == 'True', d['sha256']))
        if rows:
            raise ValueError('Incomplete timed results')
    if (len(refs) != 24 or len({r.case['condition'] for r in refs}) != 24
            or [r.case['condition'] for r in refs if not r.passed] != ['N-settle-X1-AQ']):
        raise ValueError('Unexpected 23/24 development set')
    return refs


def historical(root):
    used = defaultdict(set)

    def collect(item):
        if isinstance(item, list):
            for v in item:
                collect(v)
        elif isinstance(item, dict):
            for k in ('seed', 'noise_seed', 'mu', 'gain', 'gyro_sigma', 'push'):
                if isinstance(item.get(k), (int, float)):
                    used[k].add(item[k])
            if (item.get('domain') in DOMAINS and item.get('key') in LATERAL
                    and isinstance(item.get('n'), int)):
                used[item['domain']+'-'+item['key']].add(item['n'])
            for v in item.values():
                collect(v)

    for glob in ('**/plans/*.json', '**/checks/reserv*.json', 'sealed/*.json', 'checks/*.json'):
        for file in root.glob(glob):
            if root/'floor' not in file.parents:
                collect(json.loads(file.read_text()))
    return {key: sorted(values) for key, values in used.items()}


def reserve(cases, previous):
    """Keep the same plant and rate commands. Reserve eight unseen lateral draws."""
    rng = np.random.default_rng(SEED)
    free = set(range(352, 396))
    templates = {}
    for c in cases:
        templates.setdefault((c['domain'], c['key']), c)
    fresh = []
    for domain in DOMAINS:
        for key in LATERAL:
            old = templates[domain, key]
            label = domain+'-'+key
            used = {c['n'] for c in cases if c['domain'] == domain and c['key'] == key}
            n = int(rng.choice(sorted(free - set(previous.get(label, [])) - used)))
            free.remove(n)
            condition = 'N-floor-'+label
            fresh.append(dict(old, condition=condition, name=condition+'-settle', n=n,
                              mu=float(rng.uniform(.93, 1.07)), gain=float(rng.uniform(.95, 1.025)),
                              gyro_sigma=float(rng.uniform(.004, .012)), push=float(rng.uniform(.24, .5)),
                              seed=int(rng.integers(4300000, 4400000)),
                              noise_seed=int(rng.integers(4400000, 4500000))))
    for key in ('seed', 'noise_seed', 'mu', 'gain', 'gyro_sigma', 'push'):
        def stored(value):
            if key in ('seed', 'noise_seed'):
                return value
            return np.float32(value * (.8 if key == 'mu' else 1.))
        prior = {stored(v) for v in previous.get(key, [])} | {stored(c[key]) for c in cases}
        if len({stored(c[key]) for c in fresh} - prior) != 8:
            raise ValueError('Repeated draw '+key)
    return fresh


def paired(fresh):
    for i, c in enumerate(fresh):
        yield from ((corrected(c), c) if i % 2 else (c, corrected(c)))


def register(root, *, create=False):
    refs = controls(root)
    out = root/'floor'
    checks = out/'checks'
    if create:
        checks.mkdir(parents=True, exist_ok=True)
        (out/'plans').mkdir(exist_ok=True)
    prior = checks/'prior.json'
    previous = json.loads(prior.read_text()) if prior.is_file() else historical(root)
    cases = [r.case for r in refs]
    fresh = reserve(cases, previous)
    development = [corrected(c) for c in cases]
    record = dict(seed=SEED, prior=immutable(prior, previous, create=create),
                  parents=PRIOR, originals={r.case['name']: r.sha256 for r in refs},
                  reserved=immutable(checks/'reserved.json', list(paired(fresh)), create=create),
                  development=immutable(out/'plans/floorDev.json', development, create=create))
    immutable(checks/'registration.json', record, create=create)
    return refs, development, fresh


def validation(root, fresh, *, create=False):
    out = root/'floor'
    checks = out/'checks'
    selection = checks/'candidate.json'
    decision = json.loads(selection.read_text())
    batch = list(paired(fresh))
    sha = digest(checks/'reserved.json')
    if (decision['chosen'] != 'floor_return' or decision['registration'] != digest(checks/'registration.json')
            or decision['pairs'] != digest(checks/'development-pairs.csv')
            or decision['measurements'] != digest(checks/'development.csv')
            or batch != json.loads((checks/'reserved.json').read_text())):
        raise ValueError('No eligible floor candidate')
    if immutable(out/'plans/floorTest.json', batch, create=create) != sha:
        raise ValueError('Changed validation pair order')
    immutable(checks/'validation-plans.json', dict(candidate=digest(selection), plans={'floorTest': sha}),
              create=create)
    return batch


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--validate', action='store_true')
    p.add_argument('--results', type=Path)
    a = p.parse_args()
    refs, batch, fresh = register(a.root, create=not a.validate)
    lane = 'floorDev'
    if a.validate:
        from ..analysis.go2_floor_trials import development
        if not development(a.root, refs, batch, a.results):
            print('Development gate failed. Validation remains sealed.')
            return
        batch, lane = validation(a.root, fresh, create=True), 'floorTest'
    print(lane, len(batch), digest(a.root/'floor/plans'/(lane+'.json')))
    print('Reserved', len(fresh), digest(a.root/'floor/checks/reserved.json'))


if __name__ == '__main__':
    main()
