"""Pair the original five diagnostic starts with a sixth early rear slip."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .go2_robust_straight_trials import PARENT, PROBES, immutable, probes


def tangent(old):
    out = []
    for row in probes(old):
        gain = row.pop('r_robust_straight')
        row['name'] = row['name'].replace('straight-', 'tangent-', 1)
        out.append(dict(row, r_robust_tangent=gain))
    rear, = [p for p in old if p['name'] == 'full-R-RFixed-W-041']
    if (not rear['repair_home'] or not rear['r_home'] or not rear['boot'] or rear['r_research_arm']
            or rear['r_research_samples'] or rear['n']%2 or rear['r_receive_mm'] != 40.):
        raise ValueError('invalid additional rear slip control')
    for lane, gain in PROBES:
        out.append(dict(rear, name='tangent-'+lane+'-'+rear['name'], r_robust_tangent=gain))
    return out


def register(source, dest):
    lock = json.loads((source / 'sealed/freeze.json').read_bytes())
    raw = (source / 'sealed/oldR.json').read_bytes()
    if lock['id'] != PARENT or sha256(raw).hexdigest() != lock['files']['sealed/oldR.json']:
        raise ValueError('original RFixed registration changed')
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / 'tangentDev.json'
    return path, immutable(path, tangent(json.loads(raw)), create=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(*register(args.source, args.out))
