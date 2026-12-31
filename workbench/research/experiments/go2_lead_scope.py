"""Register a measured-arm admission rule separately from the earlier lead screen."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import go2_lead_trials as lead
from .go2_precision_trials import digest, immutable
from .go2_repair_evaluation import controller


RESERVED = '726771f35ce7313b992983ab92ed4fbe33c38c1e0b0c5f1dad310b6f9621a72d'
MEASUREMENTS = 'cc312660fe8bb9a40476477d3bbf610322fa5e04c8fb4267033cebad9d80ba74'
PARITY = ('X1-AE', 'X2-SQ', 'H3-WE', 'H4-AQ')
SEED = 1216227


def admit(c):
    if (c.get('path') != 'D2' or c.get('delay') != 2 or c.get('group') != 'X'
            or any(k in c for k in ('correction', 'observation_lead', 'diagnostic'))):
        raise ValueError('Need an unmodified 20 ms D2 reference')
    return dict(c, name='scope-'+c['name'], observation_lead='admit')


def parity_cases(cases):
    table = {c['domain']+'-'+c['key']: c for c in cases}
    if len(table) != 32 or len(cases) != 32:
        raise ValueError('Incomplete historical screen')
    return {'scopeDev'+lane: [admit(table[key]) for key in PARITY if key.startswith(lane)]
            for lane in lead.LANES}


def complement(original, previous, development):
    """Reverse only the turn to cover each domain × command exactly once."""
    if len(original) != 16:
        raise ValueError('Missing original draws')
    rng = np.random.default_rng(SEED)
    used = {np.float32(.8*m) for m in previous}
    used.update(np.float32(.8*c['mu']) for c in original)
    releases = set(range(352, 396)) - {c['n'] for c in original}
    fresh = []
    for case in original:
        domain = case['domain']
        key = case['key'][0]+{'Q': 'E', 'E': 'Q'}[case['key'][1]]
        candidates = sorted(releases - {c['n'] for c in development
                                        if c['key'] == key and c['domain'] == domain})
        n = int(rng.choice(candidates))
        releases.remove(n)
        condition = f'N-scope-{domain}-{key}'
        c = dict(group='X', split='blind', key=key, domain=domain, condition=condition,
                 name=condition+'-D2', delay=2, mu=float(rng.uniform(.93, 1.07)),
                 gain=float(rng.uniform(.95, 1.025)), gyro_sigma=float(rng.uniform(.004, .012)),
                 seed=int(rng.integers(3500000, 3600000)),
                 noise_seed=int(rng.integers(3600000, 3700000)),
                 n=n, push=0., dynamic=domain == 'X2', pose='capture' if domain == 'X1' else 'home')
        if domain.startswith('X'):
            c.update(push=float(rng.uniform(.24, .5)), arm_certificate=case['arm_certificate'])
        applied = np.float32(.8*c['mu'])
        if applied in used:
            raise ValueError('Repeated friction at simulator precision')
        used.add(applied)
        fresh.append(controller(c, 'D2'))
    counts = Counter((c['domain'], c['key']) for c in original+fresh)
    if counts != {(d, k): 1 for d in lead.DOMAINS for k in lead.KEYS}:
        raise ValueError('Expected all eight commands on each plant')
    for key in ('seed', 'noise_seed', 'mu', 'gain', 'gyro_sigma'):
        prior = {c[key] for c in original+development}
        if len({c[key] for c in fresh}-prior) != len(fresh):
            raise ValueError('Repeated draw '+key)
    return fresh


def register(root, *, create=False):
    refs, _, original = lead.register(root)
    parent = root/'lead/checks'
    if (digest(parent/'reserved.json') != RESERVED
            or digest(parent/'development.csv') != MEASUREMENTS):
        raise ValueError('Unexpected prior registration or development evidence')
    out = root/'scope'
    checks = out/'checks'
    plans = out/'plans'
    if create:
        checks.mkdir(parents=True, exist_ok=True)
        plans.mkdir(exist_ok=True)
    prior = checks/'prior.json'
    factors = json.loads(prior.read_text()) if prior.exists() else lead.previous_mu(root)
    previous = [r.case for r in refs]
    extra = complement(original, factors, previous)
    probes = parity_cases(previous)
    registration = dict(seed=SEED, parent=lead.PARENT, original=RESERVED, measurements=MEASUREMENTS,
                        prior=immutable(prior, factors, create=create),
                        extra=immutable(checks/'reserved.json', extra, create=create),
                        parity={k: immutable(plans/(k+'.json'), v, create=create)
                                for k, v in probes.items()})
    immutable(checks/'registration.json', registration, create=create)
    return refs, probes, original, extra


def pairs(original, extra):
    for lane in lead.LANES:
        batch = []
        for cohort in (original, extra):
            selected = [c for c in cohort if c['domain'].startswith(lane)]
            for index, case in enumerate(selected):
                pair = [case, admit(case)]
                batch.extend(pair[::-1] if index % 2 else pair)
        yield 'scopeCheck'+lane, batch


def validation(root, original, extra, *, create=False):
    out = root/'scope'
    checks = out/'checks'
    selection = checks/'candidate.json'
    decision = json.loads(selection.read_text())
    if (decision['chosen'] != 'admit'
            or decision['registration'] != digest(checks/'registration.json')
            or decision['pairs'] != digest(checks/'development-pairs.csv')
            or decision['parity'] != digest(checks/'equivalence.csv')):
        raise ValueError('No verified admission rule')
    batches = dict(pairs(original, extra))
    lock = dict(candidate=digest(selection), plans={
        k: immutable(out/'plans'/(k+'.json'), v, create=create) for k, v in batches.items()})
    immutable(checks/'validation-plans.json', lock, create=create)
    return batches


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path)
    args = parser.parse_args()
    refs, probes, original, extra = register(args.root, create=not args.validate)
    batches = probes
    if args.validate:
        from ..analysis.go2_lead_scope import development
        if not development(args.root, refs, probes, args.results):
            print('No eligible rule. Validation remains sealed.')
            return
        batches = validation(args.root, original, extra, create=True)
    for lane, items in batches.items():
        print(lane, len(items), digest(args.root/'scope/plans'/(lane+'.json')))
    print('Prior and additional reservations', RESERVED, digest(args.root/'scope/checks/reserved.json'))


if __name__ == '__main__':
    main()
