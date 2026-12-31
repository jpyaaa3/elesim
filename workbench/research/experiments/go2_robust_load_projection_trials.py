"""Matched guard, vertical force and combined pitch trials on exposed W entries."""
from argparse import ArgumentParser
from pathlib import Path

from .go2_precision_trials import immutable
from .go2_robust_foothold_trials import recheck_pairs, registered


def trials(cases):
    return [dict(c, name=c['name'].replace('-guard-', f'-{role}-'), r_robust_foothold=role)
            for c in recheck_pairs(cases)[1::2] for role in ('guard', 'total', 'pitch')]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prior', type=Path)
    args = parser.parse_args()
    path = args.folder/'plans'/(args.folder.name+'.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    print(immutable(path, trials(registered(args.prior, compact=True)), create=True))
