"""Register post-freeze, matched D2 trials with 20 ms delivery throughout."""
from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from ..analysis.go2_compound_audit import verify_registry
from ..analysis.go2_delay_pairs import verify
from .go2_compound_domains import KEYS
from .go2_precision_trials import PARENT, digest, immutable
from .go2_repair_evaluation import controller


BASELINE = '5a9e5d65b9898ecebe4aa87edebb040557d12a50aec4265d5bfb1a98292c89b5'
DOMAINS = ('X1', 'X2', 'H3', 'H4')
MODES = ('landing', 'both')
LANES = ('X', 'H3', 'H4')
SEED = 1216219


@dataclass(frozen=True)
class Reference:
    case: dict
    file: Path
    lane: str
    plan: str
    freeze: dict
    passed: bool
    sha256: str


def controls(root):
    """Read exactly one 20 ms trace per condition from the two previous runs."""
    freeze, queue = verify_registry(root)
    original, opposite = verify(root, freeze)
    evidence = root/'delay/checks/delay-trials.csv'
    if freeze['id'] != PARENT or digest(evidence) != BASELINE:
        raise ValueError('Changed baseline')
    with evidence.open(newline='') as stream:
        previous = {d['name']: d for d in csv.DictReader(stream) if d['delay_ms'] == '20'}
    refs = []
    for tag, items in opposite.items():
        for alternate in items:
            primary = original[alternate['condition']]
            if primary['delay'] == 2:
                c, lane, sha = queue[primary['name']]
                path, manifest, source = root, freeze, 'frozen'
            else:
                c, lane, path = alternate, tag, root/'delay'
                manifest, source = dict(id='', boot=[lane]), 'opposite'
                sha = digest(path/'plans'/(lane+'.json'))
            f = path/'results'/(c['name']+'.npz')
            record = previous.pop(c['name'])
            if (record['condition'] != c['condition'] or record['source'] != source
                    or record['plan_hash'] != sha or record['sha256'] != digest(f)
                    or record['variation_ok'] != 'True' or c['delay'] != 2):
                raise ValueError('Changed control '+c['name'])
            refs.append(Reference(c, f, lane, sha, manifest, record['passed'] == 'True', record['sha256']))
    if previous or len(refs) != 32 or sum(r.passed for r in refs) != 25:
        raise ValueError('Incomplete 20 ms control group')
    return refs


def variant(c, mode):
    if (mode not in MODES or c['delay'] != 2 or c['path'] != 'D2'
            or any(k in c for k in ('correction', 'diagnostic', 'observation_lead'))):
        raise ValueError('Expected the fixed 20 ms controller')
    return dict(c, name='lead-'+mode+'-'+c['name'], observation_lead=mode)


def previous_mu(root):
    """Include sequestered inputs as well as trials already evaluated."""
    files = set(root.glob('**/plans/*.json')) | set(root.glob('**/checks/reserv*.json'))
    files.update((root/'sealed').glob('*.json'))
    files.update((root/'checks').glob('*.json'))
    coefficients = set()

    def collect(data):
        if isinstance(data, list):
            for item in data:
                collect(item)
        elif isinstance(data, dict):
            if isinstance(data.get('mu'), (int, float)):
                coefficients.add(data['mu'])
            for item in data.values():
                collect(item)

    for f in sorted(files):
        if root/'lead' not in f.parents:
            collect(json.loads(f.read_text()))
    return sorted(coefficients)


def reserve(certificate, previous):
    # One command per translation axis per domain. Each complementary pair of
    # arm and mass domains covers all eight turns. Randomize the turn allocation.
    rng = np.random.default_rng(SEED)
    used = {np.float32(.8*m) for m in previous}
    fresh = []
    for i, domain in enumerate(DOMAINS):
        if not i % 2:
            turns = rng.permutation(list('QQEE'))
        for axis, turn in zip('WSAD', turns, strict=True):
            key = axis + (turn if not i % 2 else 'E' if turn == 'Q' else 'Q')
            condition = f'N-lead-{domain}-{key}'
            c = dict(group='X', split='blind', key=key, domain=domain, condition=condition,
                     name=condition+'-D2', delay=2, mu=float(rng.uniform(.93, 1.07)),
                     gain=float(rng.uniform(.95, 1.025)), gyro_sigma=float(rng.uniform(.004, .012)),
                     seed=int(rng.integers(3100000, 3200000)),
                     noise_seed=int(rng.integers(3200000, 3300000)),
                     n=int(rng.integers(352, 396)), push=0., dynamic=domain == 'X2',
                     pose='capture' if domain == 'X1' else 'home')
            if domain.startswith('X'):
                c.update(push=float(rng.uniform(.24, .5)), arm_certificate=certificate)
            applied = np.float32(.8*c['mu'])
            if applied in used:
                raise ValueError('Repeated friction at simulator precision')
            used.add(applied)
            fresh.append(controller(c, 'D2'))
    if (Counter(c['key'] for c in fresh) != {k: 2 for k in KEYS}
            or any(len({c[k] for c in fresh}) != 16 for k in ('seed', 'noise_seed'))):
        raise ValueError('Unbalanced or duplicated reserved conditions')
    return fresh


def plans(cases, chosen=None):
    if chosen is not None and chosen not in MODES:
        raise ValueError('Unknown observation profile')
    label = 'leadCheck' if chosen else 'lead'
    for lane in LANES:
        inputs = [c for c in cases if c['domain'].startswith(lane)]
        items = []
        for j, c in enumerate(inputs):
            pair = [c, variant(c, chosen)] if chosen else [variant(c, m) for m in MODES]
            items.extend(pair[::-1] if j % 2 else pair)
        yield label+lane, items


def register(root, *, create=False):
    out = root/'lead'
    checks = out/'checks'
    location = out/'plans'
    refs = controls(root)
    if create:
        checks.mkdir(parents=True, exist_ok=True)
        location.mkdir(exist_ok=True)
    prior = checks/'prior.json'
    mu = json.loads(prior.read_text()) if prior.exists() else previous_mu(root)
    fresh = reserve(next(r.case['arm_certificate'] for r in refs if r.case['domain'] == 'X1'), mu)
    dev = dict(plans([r.case for r in refs]))
    fixed = dict(parent=PARENT, seed=SEED, baseline=BASELINE, modes=list(MODES),
                 prior=immutable(prior, mu, create=create),
                 reserved=immutable(checks/'reserved.json', fresh, create=create),
                 originals={r.case['name']: r.sha256 for r in refs},
                 development={k: immutable(location/(k+'.json'), v, create=create)
                              for k, v in dev.items()})
    immutable(checks/'registration.json', fixed, create=create)
    return refs, dev, fresh


def validation(root, fresh, chosen, *, create=False):
    if chosen not in MODES:
        raise ValueError('No eligible 20 ms observation profile')
    out = root/'lead'
    checks = out/'checks'
    selection = checks/'candidate.json'
    record = json.loads(selection.read_text())
    if (record['registration'] != digest(checks/'registration.json')
            or record['measurements'] != digest(checks/'development.csv')
            or record['chosen'] != chosen):
        raise ValueError('Unmatched development verdict')
    batches = dict(plans(fresh, chosen))
    evidence = dict(candidate=digest(selection), plans={
        k: immutable(out/'plans'/(k+'.json'), v, create=create) for k, v in batches.items()})
    immutable(checks/'validation-plans.json', evidence, create=create)
    return batches


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path, help='Alternate directory for the 64 profile NPZs')
    args = parser.parse_args()
    refs, batches, fresh = register(args.root, create=not args.validate)
    if args.validate:
        from ..analysis.go2_lead_trials import development
        chosen = development(args.root, refs, batches, args.results)
        if not chosen:
            print('No eligible profile. Validation remains sealed.')
            return
        batches = validation(args.root, fresh, chosen, create=True)
    for lane, items in batches.items():
        print(lane, len(items), digest(args.root/'lead/plans'/(lane+'.json')))
    print('Reserved', len(fresh), digest(args.root/'lead/checks/reserved.json'))


if __name__ == '__main__':
    main()
