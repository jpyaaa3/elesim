"""Register the same 18 physical starts for a common matrix allocation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .go2_robust_straight_tangent_trials import PARENT, immutable, tangent


def predictive(old):
    out = []
    for row in tangent(old):
        gain = row.pop('r_robust_tangent')
        row['name'] = row['name'].replace('tangent-', 'predictive-', 1)
        out.append(dict(row, r_robust_predictive=gain))
    return out


def register(source, dest):
    lock = json.loads((source / 'sealed/freeze.json').read_bytes())
    raw = (source / 'sealed/oldR.json').read_bytes()
    if lock['id'] != PARENT or sha256(raw).hexdigest() != lock['files']['sealed/oldR.json']:
        raise ValueError('original RFixed registration changed')
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / 'predictiveDev.json'
    return path, immutable(path, predictive(json.loads(raw)), create=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(*register(args.source, args.out))
