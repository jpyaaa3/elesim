"""Compare each return with fresh solves in the same uninterrupted MPPI interval."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from . import go2_robust_handover_submit as submit
from .go2_repair_transfer import load, stats
from .go2_robust_acceptance_registry import fingerprint, require

COLD = {'SE': 'bb2c39f22a47ed7470fc4f9da41d5fc788fcd31a2901bb4c22ff231fad2c5ac3',
        'WQ': '4e72ee6b6b17b7014cd150ba2f812b404417b3ab96d9952d4a7948f04b13a26a'}
PRIME = {'SE': 'c8ebf504b25c01fbc1917fc9f1ba09ee3de87713cf5a3956833c092fa3361f74',
         'WQ': '7a73fdc7c31a49539014b78d349486c7c6176f6ec0c2ba0988842eba6b1f33ce'}


def intervals(a):
    ticks = np.arange(a['k'])
    live = ticks < a['case']['n']
    mppi = a['owner'] == 1
    starts = np.flatnonzero(live & mppi & a['change'])
    np.testing.assert_array_equal(starts, a['handover_received'])
    fresh = np.diff(a['write'][:, 5], prepend=0) > 0
    accepted = np.diff(a['source'][:, 3], prepend=-1) > 0
    for i in starts:
        end = int(np.flatnonzero((ticks > i) & (~mppi | ~live))[0])
        window = (ticks >= i) & (ticks < end)
        np.testing.assert_array_equal(fresh[window], accepted[window])
        np.testing.assert_array_equal(fresh[window], a['t']['solver'][window] > 0)
        solve = fresh & window
        require(solve[i] and solve.sum() >= 2 and np.all(a['write'][window, 1] == 0)
                and np.all(a['source'][solve, 4] == ticks[solve]), 'missing fresh measured solve')
        yield int(i), end, solve & (ticks > i), window & ~fresh


def profile(a):
    rows = []
    h = dict(zip(a['handover_fields'], a['handover_ms'].T, strict=True))
    for i, end, following, held in intervals(a):
        # Dispatch and receive are disjoint host calls. Pending spans can
        # overlap host work and must never be subtracted a second time.
        calls = float(h['dispatch'][i]+h['receive'][i])
        require(0 < calls <= h['_torques'][i] <= a['control'][i], 'invalid timer nesting')
        full = float(a['tick'][i])
        row = dict(tick=i, end=end, full_ms=full, control_ms=float(a['control'][i]),
                   physics_ms=float(a['t']['physics'][i]), dispatch_receive_ms=calls,
                   residual_without_calls_ms=full-calls,
                   excess_ms=max(0., full-10.),
                   delta_vs_next_solves_ms=full-float(np.median(a['tick'][following])))
        for label, mask in [('subsequent_solve', following), ('hold', held)]:
            row[label] = {name: stats(series, mask) for name, series in
                          [('full', a['tick']), ('control', a['control']),
                           ('physics', a['t']['physics']), ('solver', a['t']['solver'])]}
            row[label]['excess_ms'] = float(np.maximum(a['tick'][mask]-10., 0.).sum())
        rows.append(row)
    return rows


def audit(root, include_submit):
    cohorts = {'gh17': COLD, 'gh18': PRIME, 'gh19': submit.BASE}
    if include_submit:
        cohorts['gh21'] = {c['key']: c['sha256'] for c in submit.audit(root)['cases']}
    report = {}
    for job, pins in cohorts.items():
        report[job] = {}
        for key, digest in pins.items():
            path, = (root/job/'results').glob(f'*-{key}-*.npz')
            require(fingerprint(path) == digest, 'changed measurement')
            a = load(path)
            submit.prime.metrics(a, key)
            report[job][key] = dict(sha256=digest, intervals=profile(a))
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--include-submit', action='store_true')
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.include_submit), indent=2, allow_nan=False))
