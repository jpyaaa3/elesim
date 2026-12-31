"""Lock the eight exposed W inputs and two zero-write controls."""
from argparse import ArgumentParser
from pathlib import Path

from .go2_precision_trials import immutable
from .go2_robust_vertical_trials import registered as vertical


def plans(cases, *, compact):
    out = []
    for original in cases:
        case = dict(original)
        role = 'zero' if case.pop('r_robust_vertical') == 'zero' else 'reach'
        _, _, base = case['name'].split('-', 2)
        if compact and role == 'zero' and not base.endswith(('-W-138', '-W-000')):
            continue
        out.append(dict(case, name='foothold-'+role+'-'+base, r_robust_foothold=role))
    if len(out) != (10 if compact else 16) or len({c['name'] for c in out}) != len(out):
        raise ValueError('incomplete first touchdown comparison')
    return out


def registered(prior, *, compact):
    return plans(vertical(prior), compact=compact)


def recheck_pairs(cases):
    """The off arm is full jg17 reach, including its original timed release."""
    selected = ('138', '150', '009', '041', '000')
    controls = {c['name'][-3:]: c for c in cases if c['r_robust_foothold'] == 'reach'}
    out = []
    for key in selected:
        c = controls[key]
        base = c['name'].removeprefix('foothold-reach-')
        out.extend((dict(c), dict(c, name='foothold-guard-'+base, r_robust_foothold='guard')))
    return out


def pressure_cases(cases):
    out = []
    for guard in recheck_pairs(cases)[1::2]:
        for role in ('guard', 'rear', 'damp'):
            base = guard['name'].removeprefix('foothold-guard-')
            out.append(dict(guard, name=f'foothold-{role}-{base}', r_robust_foothold=role))
    return out


def register(folder, prior, *, compact, recheck=False, pressure=False):
    path = folder/'plans'/(folder.name+'.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    cases = registered(prior, compact=compact)
    if pressure:
        cases = pressure_cases(cases)
    elif recheck:
        cases = recheck_pairs(cases)
    return immutable(path, cases, create=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prior', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compact', action='store_true')
    mode.add_argument('--recheck', action='store_true')
    mode.add_argument('--pressure', action='store_true')
    args = parser.parse_args()
    print(register(args.folder, args.prior, compact=args.compact, recheck=args.recheck,
                   pressure=args.pressure))
