"""Inspect first force-mode support in the 160 already public W releases."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import require, fingerprint
from .go2_robust_straight import contact_travel, first
from ..experiments.go2_home_phase import feet_of


def equivalent(q, rpy_deg, torque, leg):
    """Static motor effort mapped at the padded center, not a force sensor."""
    axes = np.eye(12)[leg::4] * 1.e-6
    jac = np.column_stack([(feet_of(q + a)[leg] - feet_of(q - a)[leg]) / 2.e-6 for a in axes])
    return Rotation.from_euler('xyz', rpy_deg, degrees=True).apply(np.linalg.solve(jac.T, torque))


def window(rows, write):
    require(len(rows) == 21 and len(write) == 20 and np.all(write[:, 0] == 1)
            and np.all(write[:, 1] == 0), "expected twenty unique force writes")
    feet = rows[:, 44:56].reshape(-1, 4, 3)
    loads = rows[:, 10:14]
    slip = contact_travel(loads, feet)
    breach = first((slip > 10.).any(axis=1))
    # Preserve the original threshold. Also measure motion without resetting
    # the reference when contact is lost, for diagnosis only.
    path = feet[:, 2, :2] - feet[0, 2, :2]
    travel = np.linalg.norm(path, axis=1) * 1000
    record = dict(first=breach, leg=None if breach is None else int(slip[breach].argmax()),
                  contact_mm=float(slip[:13, 2].max()), unreset_mm=float(travel[:13].max()),
                  released=first(loads[:13, 2] <= 1.))
    ticks = []
    for k in range(7, 13):
        row = rows[k]
        force = equivalent(row[20:32], row[4:7], write[k, 13:16], 2)
        ticks.append(dict(k=k, load=float(row[12]), support_mm=float(slip[k, 2]),
                          movement_mm=((path[k+1]-path[k])*1000).tolist(),
                          tangent_n=float(np.linalg.norm(force[:2])), down_n=float(-force[2])))
    return dict(record, ticks=ticks)


def inspect(root):
    with (root/'inputs.csv').open() as stream:
        inputs = {Path(r['file']).name: r for r in csv.DictReader(stream)
                  if Path(r['file']).name.startswith('full-R-RFixed-W-')}
    with (root/'straight.csv').open() as stream:
        bank = [r for r in csv.DictReader(stream) if r['key'] == 'W']
    require(len(bank) == len(inputs) == len({r['name'] for r in bank}) == 160, "incomplete W")
    reports = []
    for c in bank:
        source = inputs[c['name']+'.npz']
        path = Path(source['file'])
        require(fingerprint(path) == source['sha256'], "changed W input")
        n = int(c['release'])
        with np.load(path, allow_pickle=False) as z:
            report = window(z['rows'][n:n+21], z['write'][n:n+20])
        expected = int(c['first_slip_tick'] or 999)
        require(report['first'] == (expected if expected <= 20 else None), "slip replay mismatch")
        reports.append(dict(name=c['name'], **report))
    return reports


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    folder = parser.parse_args().root
    reports = inspect(folder)
    (folder/'first-support.json').write_text(json.dumps(reports, indent=1, allow_nan=False)+'\n')
    for key in ('early', 'released', 'maintained'):
        rows = [r for r in reports if ('early' if r['first'] is not None else
                 'released' if r['released'] is not None else 'maintained') == key]
        if rows:
            print(key, len(rows), 'peak >10 without reset', sum(r['unreset_mm'] > 10 for r in rows),
                  'median [peak, raw peak, +9 tangential, +9 downward, +9 load]',
                  np.median([[r['contact_mm'], r['unreset_mm'], *[r['ticks'][2][f] for f in
                             ('tangent_n', 'down_n', 'load')]] for r in rows], axis=0))
