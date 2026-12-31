"""Register signed, identical-input braking probes over the frozen RFixed runs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .go2_lateral_validation import PARENT
from .go2_precision_trials import immutable


STARTS = ('W-138', 'S-004', 'W-120', 'S-002', 'W-150')
PROBES = (('zero', 0), ('plus', 1), ('minus', -1))


def probes(old):
    fixed = {c['name']: c for c in old if c['path'] == 'RFixed' and c['key'] in ('W', 'S')}
    if Counter(c['key'] for c in fixed.values()) != {'W': 160, 'S': 5}:
        raise ValueError('missing paired RFixed source')
    out = []
    for i, suffix in enumerate(STARTS):
        c = fixed['full-R-RFixed-' + suffix]
        if (not c['boot'] or not c['repair_home'] or not c['r_home']
                or c['r_research_arm'] or c['r_research_samples'] or c['n'] % 2
                or 'r_robust_straight' in c or c['r_receive_mm'] != 40.):
            raise ValueError('mismatched baseline ' + suffix)
        order = PROBES if i % 2 == 0 else (PROBES[0], PROBES[2], PROBES[1])
        for name, gain in order:
            out.append(dict(c, name='straight-' + name + '-' + c['name'], r_robust_straight=gain))
    return out


def register(source, dest):
    lock = json.loads((source / 'sealed/freeze.json').read_bytes())
    raw = (source / 'sealed/oldR.json').read_bytes()
    if lock['id'] != PARENT or sha256(raw).hexdigest() != lock['files']['sealed/oldR.json']:
        raise ValueError('original RFixed registration changed')
    plan = probes(json.loads(raw))
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / 'straightDev.json'
    checksum = immutable(path, plan, create=True)
    return path, checksum


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(*register(args.source, args.out))
