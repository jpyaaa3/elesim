"""Register two 20 ms follow-ups against D2 without opening another holdout."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from . import go2_lead_trials as lead
from .go2_precision_trials import digest, immutable


MODES = ('actor', 'brace')
REJECTED = 'db5d4d6ef99c7bf8494e41e5a3887cb0c50b4f237532c53962cae3cae4fe1f6d'
RESERVED = '726771f35ce7313b992983ab92ed4fbe33c38c1e0b0c5f1dad310b6f9621a72d'


def variant(c, mode):
    if mode not in MODES:
        raise ValueError('Unknown support trial')
    # This applies the same exclusion of corrections, diagnostics and forecasts
    # as the original registration, without introducing any new controller keys.
    lead.variant(c, 'both')
    return dict(c, name='brace-'+mode+'-'+c['name'], observation_lead=mode)


def plans(cases, chosen=None):
    if chosen is not None and chosen not in MODES:
        raise ValueError('Unknown confirmation profile')
    size = 8 if chosen is None else 4
    if (Counter(c['domain'] for c in cases) != {d: size for d in lead.DOMAINS}
            or len({c['condition'] for c in cases}) != len(cases)
            or len({c['name'] for c in cases}) != len(cases)):
        raise ValueError('Missing or duplicate support conditions')
    label = 'braceCheck' if chosen else 'brace'
    for lane in lead.LANES:
        inputs = [c for c in cases if c['domain'].startswith(lane)]
        items = []
        for j, c in enumerate(inputs):
            pair = [c, variant(c, chosen)] if chosen else [variant(c, m) for m in MODES]
            items.extend(pair[::-1] if j % 2 else pair)
        yield label+lane, items


def register(root, *, create=False):
    # lead.register validates its original controls(), plans and reserved draw
    # in read-only mode. Its two profiles never advanced to confirmation.
    old = root/'lead/checks'
    if (digest(old/'candidate.json') != REJECTED or digest(old/'reserved.json') != RESERVED):
        raise ValueError('Previous verdict or reserved conditions changed')
    previous = json.loads((old/'candidate.json').read_text())
    if (previous['chosen'] is not None
            or previous['measurements'] != digest(old/'development.csv')
            or previous['registration'] != digest(old/'registration.json')):
        raise ValueError('Invalid prior development evidence')
    refs, _, fresh = lead.register(root)
    out = root/'brace'
    checks = out/'checks'
    if create:
        checks.mkdir(parents=True, exist_ok=True)
        (out/'plans').mkdir(exist_ok=True)
    batches = dict(plans([r.case for r in refs]))
    fixed = dict(parent=lead.PARENT, baseline=lead.BASELINE, previous=REJECTED,
                 modes=list(MODES), originals={r.case['name']: r.sha256 for r in refs},
                 reserved=immutable(checks/'reserved.json', fresh, create=create),
                 development={k: immutable(out/'plans'/(k+'.json'), rows, create=create)
                              for k, rows in batches.items()})
    if fixed['reserved'] != RESERVED:
        raise ValueError('Original holdout was not preserved')
    immutable(checks/'registration.json', fixed, create=create)
    return refs, batches, fresh


def validation(root, fresh, chosen, *, create=False):
    if chosen not in MODES:
        raise ValueError('No eligible confirmation profile')
    out = root/'brace'
    checks = out/'checks'
    selection = checks/'candidate.json'
    record = json.loads(selection.read_text())
    if (record['registration'] != digest(checks/'registration.json')
            or record['measurements'] != digest(checks/'development.csv')
            or record['chosen'] != chosen
            or immutable(checks/'reserved.json', fresh, create=False) != RESERVED):
        raise ValueError('Unmatched decision or reserved draw')
    batches = dict(plans(fresh, chosen))
    evidence = dict(candidate=digest(selection), plans={
        k: immutable(out/'plans'/(k+'.json'), v, create=create) for k, v in batches.items()})
    immutable(checks/'validation-plans.json', evidence, create=create)
    return batches


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--results', type=Path, help='Alternate directory for development NPZs')
    args = parser.parse_args()
    refs, batches, fresh = register(args.root, create=not args.validate)
    if args.validate:
        from ..analysis.go2_support_lead_trials import development
        chosen = development(args.root, refs, batches, args.results)
        if not chosen:
            print('No eligible profile. Validation remains sealed.')
            return
        batches = validation(args.root, fresh, chosen, create=True)
    for lane, items in batches.items():
        print(lane, len(items), digest(args.root/'brace/plans'/(lane+'.json')))
    print('Reserved', len(fresh), RESERVED)


if __name__ == '__main__':
    main()
