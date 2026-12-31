"""Register all five published fixed-arm reverse starts in paired order."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from .go2_robust_reverse_phase import ROLES
from .go2_robust_straight_trials import PARENT, immutable


def phase_trials(old):
    fixed = [c for c in old if c['path'] == 'RFixed' and c['key'] == 'S']
    if len(fixed) != 5 or {c['name'] for c in fixed} != {
            f'full-R-RFixed-S-{i:03}' for i in range(5)}:
        raise ValueError('incomplete reverse start set')
    cases = []
    for i, c in enumerate(fixed):
        if (c['r_research_arm'] or c['r_research_samples'] or not c['boot']
                or c['cmd'] != [-.8, 0., 0.] or not c['repair_home'] or not c['r_home']
                or c['n'] % 2 or c['tail'] != 220 or 'r_robust_straight' in c):
            raise ValueError('different RFixed reverse reference')
        offset = i % len(ROLES)
        for role in ROLES[offset:]+ROLES[:offset]:
            cases.append(dict(c, name='phase-'+role+'-'+c['name'],
                              r_robust_straight=dict(mode='reverse_phase', role=role)))
    return cases


def registered(prior):
    ref = prior/'sealed'
    lock = json.loads((ref/'freeze.json').read_bytes())
    raw = (ref/'oldR.json').read_bytes()
    if lock['id'] != PARENT or sha256(raw).hexdigest() != lock['files']['sealed/oldR.json']:
        raise ValueError('changed RFixed source')
    return phase_trials(json.loads(raw))


def register(prior, folder):
    cases = registered(prior)
    path = folder/'plans'/(folder.name+'.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    return immutable(path, cases, create=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prior', type=Path)
    args = parser.parse_args()
    print(register(args.prior, args.folder))
