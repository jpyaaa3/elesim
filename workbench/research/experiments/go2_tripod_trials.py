"""Register a single three-axis brake against 16 exposed D2 trials and 8 fresh pairs."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np

from ..analysis.go2_compound_audit import verify_registry
from ..analysis.go2_stability_followup import plans as previous_plans, rate
from .go2_lead_trials import Reference
from .go2_precision_trials import PARENT, digest, immutable
from .go2_stability_followup import family


KEYS = ('WAQ', 'WAE', 'WDQ', 'WDE')
SEED = 1216337
PREVIOUS = 'da78740e7410c6598cc98f2e9186ed17156df5c8119e30951ab770322d8f98fe'
OUTPUTS = 'd23c15f03debe3ac63c3c0990e41dcaeaf7202a8642840b655a882f5f36561e0'
CONFIRM = '1d43b4c25c88142fa2366bf9c7b1abd58a4a65be775cf377632e9d69f9a7de06'


def controls(root):
    """Resolve the earlier D2 controls from their two original storage locations."""
    freeze, queue = verify_registry(root)
    previous = root/'followup'
    outputs = previous/'logs/confirmLegs.outputs'
    if (freeze['id'] != PARENT or digest(previous/'checks/selection.json') != PREVIOUS
            or digest(outputs) != OUTPUTS or digest(previous/'plans/confirmLegs.json') != CONFIRM):
        raise ValueError('Different original or follow-up registry')
    confirmed, development, _ = previous_plans(root, True)
    refs = []
    with (previous/'checks/development.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['family'] != 'tripod' or row['mode'] != 'base':
                continue
            c, lane, sha = queue[row['name']]
            path = root/'results'/(c['name']+'.npz')
            if (c != development[row['condition']] or digest(path) != row['sha256']
                    or row['lane'] != lane or row['verified'] != 'True'):
                raise ValueError('Changed original D2 trial '+row['name'])
            refs.append(Reference(c, path, lane, sha, freeze, row['task_pass'] == 'True', row['sha256']))
    if len(refs) != 8 or sum(r.passed for r in refs) != 7:
        raise ValueError('Expected the original 7/8 D2 controls')
    hashes = {name: h for h, name in (line.split('  ', 1) for line in outputs.read_text().splitlines())}
    with np.load(previous/'src/home_gait/loaded_stand.npz', allow_pickle=False) as archive:
        stand = {k: archive[k] for k in ('body', 'feet', 'joints', 'rpy')}
    for name, (c, lane, sha) in confirmed.items():
        if family(c) != 'tripod' or not name.endswith('-base'):
            continue
        path = previous/'results'/(name+'.npz')
        if lane != 'confirmLegs' or sha != CONFIRM or digest(path) != hashes['results/'+path.name]:
            raise ValueError('Changed follow-up D2 trial '+name)
        # The old confirmation files are pinned, but the score is recomputed
        # from the raw states rather than accepted from a mutable report.
        base = rate(path, c, lane, sha, stand, 'base')
        refs.append(Reference(c, path, lane, sha, dict(id='', boot=[lane]),
                              base['task_pass'], base['sha256']))
    if (Counter(r.case['key'] for r in refs) != {k: 4 for k in KEYS}
            or len({r.case['condition'] for r in refs}) != 16 or sum(r.passed for r in refs) != 12):
        raise ValueError('Missing or duplicated three-axis controls')
    return refs


def variant(c):
    if (c['key'] not in KEYS or c['path'] != 'D2' or c['group'] != 'V'
            or not c.get('finish') or not c.get('event_stop') or c.get('tail', 220) != 220
            or 'three_axis' in c['event_stop']
            or any(key in c for key in ('switch', 'correction', 'diagnostic', 'observation_lead'))):
        raise ValueError('Expected an unchanged D2 three-axis control')
    candidate = deepcopy(c)
    candidate['name'] = c['condition']+'-capture'
    candidate['event_stop']['three_axis'] = 'capture'
    return candidate


def reserve(cases):
    """Keep both tested speed vectors but change friction and release on every draw."""
    originals = {c['condition']: c for c in cases}
    if len(cases) != 16 or len(originals) != 16:
        raise ValueError('Need all 16 exposed controls')
    occupied = {c.get('n', 350) for c in cases}
    friction = {np.float32(.8*c.get('mu', 1.)) for c in cases}
    rng = np.random.default_rng(SEED)
    by_parity = [list(rng.permutation([i for i in range(352, 396) if i%2 == j and i not in occupied]))
                 for j in (0, 1)]
    draws = []
    for group in range(2):
        for j, key in enumerate(KEYS):
            c = originals[f'N-fresh-{group}-{key}']
            # Alternate release between inference and hold ticks for each key.
            release = int(by_parity[(group+j)%2].pop())
            mu = float(rng.uniform(.935, 1.065))
            actual = np.float32(.8*mu)
            if actual in friction:
                raise ValueError('Friction repeats at physical precision')
            friction.add(actual)
            condition = f'N-capture-{group}-{key}'
            draws.append(dict(deepcopy(c), name=condition+'-base', condition=condition,
                              n=release, mu=mu, seed=int(rng.integers(3310000, 3360000))))
    if len({c['seed'] for c in draws}) != 8:
        raise ValueError('Duplicate three-axis seed')
    return draws


def register(root, *, create=False):
    refs = controls(root)
    cases = [r.case for r in refs]
    development = [variant(c) for c in cases]
    fresh = reserve(cases)
    out = root/'capture'
    checks = out/'checks'
    if create:
        checks.mkdir(parents=True, exist_ok=True)
        (out/'plans').mkdir(exist_ok=True)
    registration = dict(parent=PARENT, previous=PREVIOUS, outputs=OUTPUTS, seed=SEED,
                        originals={r.case['name']: r.sha256 for r in refs},
                        development=immutable(out/'plans/captureDev.json', development, create=create),
                        reserved=immutable(checks/'reserved.json', fresh, create=create))
    immutable(checks/'registration.json', registration, create=create)
    return refs, development, fresh


def validation(root, fresh, chosen, *, create=False):
    out = root/'capture'
    checks = out/'checks'
    candidate = checks/'candidate.json'
    decision = json.loads(candidate.read_text())
    registration = json.loads((checks/'registration.json').read_text())
    if (chosen != 'capture' or decision['chosen'] != chosen
            or decision['measurements'] != digest(checks/'development.csv')
            or decision['registration'] != digest(checks/'registration.json')
            or immutable(checks/'reserved.json', fresh, create=False) != registration['reserved']):
        raise ValueError('No matching eligible candidate')
    rows = []
    for j, base in enumerate(fresh):
        pair = [base, variant(base)]
        rows.extend(pair[::-1] if (j+j//4)%2 else pair)
    launch = immutable(out/'plans/captureTest.json', rows, create=create)
    immutable(checks/'validation-plans.json', dict(candidate=digest(candidate), captureTest=launch),
              create=create)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path, help='Alternate development NPZ directory')
    args = parser.parse_args()
    refs, items, fresh = register(args.root, create=not args.validate)
    if args.validate:
        from ..analysis.go2_tripod_trials import development
        chosen = development(args.root, refs, items, args.results)
        if not chosen:
            print('No eligible capture. Validation remains sealed.')
            return
        items = validation(args.root, fresh, chosen, create=True)
    lane = 'captureTest' if args.validate else 'captureDev'
    print(lane, len(items), digest(args.root/'capture/plans'/(lane+'.json')))
    print('Reserved', len(fresh), digest(args.root/'capture/checks/reserved.json'))


if __name__ == '__main__':
    main()
