"""Isolate the new airborne landing correction from the jg06 stance probe."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .go2_robust_straight_trials import PARENT, immutable, probes


def landing(old):
    out = []
    for row in probes(old):
        gain = row.pop('r_robust_straight')
        row['name'] = row['name'].replace('straight-', 'landing-', 1)
        out.append(dict(row, r_robust_landing=gain))
    return out


def register(source, dest):
    lock = json.loads((source / 'sealed/freeze.json').read_bytes())
    raw = (source / 'sealed/oldR.json').read_bytes()
    if lock['id'] != PARENT or sha256(raw).hexdigest() != lock['files']['sealed/oldR.json']:
        raise ValueError('original RFixed registration changed')
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / 'landingDev.json'
    return path, immutable(path, landing(json.loads(raw)), create=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(*register(args.source, args.out))
