"""Register only the eight exposed phase-six W stops, keeping the fixed arm."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from .go2_robust_straight_trials import PARENT, immutable
from .go2_robust_vertical import ROLES, validate


STARTS = (138, 150, 61, 145, 120, 41, 9, 0)


def vertical_trials(records):
    fixed = [r for r in records if r['path'] == 'RFixed' and r['key'] == 'W']
    index = {c['name']: c for c in fixed}
    if len(fixed) != 160 or set(index) != {f'full-R-RFixed-W-{i:03d}' for i in range(160)}:
        raise ValueError('incomplete RFixed W references')
    result = []
    for seq, i in enumerate(STARTS):
        old = index[f'full-R-RFixed-W-{i:03d}']
        if (old['r_research_arm'] or old['r_research_samples'] or not old['boot']
                or old['cmd'] != [.8, 0., 0.] or old['phase'] != 6 or old['n'] != 1452
                or old['tail'] != 220 or 'r_robust_vertical' in old):
            raise ValueError('changed W reference')
        for role in (ROLES if seq % 2 == 0 else ROLES[::-1]):
            case = dict(old, name=f'vertical-{role}-'+old['name'], r_robust_vertical=role)
            validate(case)
            result.append(case)
    return result


def registered(prior):
    freeze = prior/'sealed'
    meta = json.loads((freeze/'freeze.json').read_bytes())
    raw = (freeze/'oldR.json').read_bytes()
    if meta['id'] != PARENT or sha256(raw).hexdigest() != meta['files']['sealed/oldR.json']:
        raise ValueError('unexpected RFixed manifest')
    return vertical_trials(json.loads(raw))


def register(folder, prior):
    path = folder/'plans'/(folder.name+'.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    return immutable(path, registered(prior), create=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prior', type=Path)
    args = parser.parse_args()
    print(register(args.folder, args.prior))
