"""Diagnose post-lift axial drift on matched bridge trajectories."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .reuse import digest
from .wide_lift_audit import _rot


def describe(poses, samples, roll, hits, names):
    """Track the center along the roll frame's Y and the true cylinder axis.

    The threshold of -44 mm marks the nominal proximal bar edge. Other
    contacts, including the offset gripper, can carry additional moments.
    """
    delta = 1000.*(samples[:, :3]-poses[:, :3])
    local_y = np.cos(roll)*delta[:, 1]+np.sin(roll)*delta[:, 2]
    axis = _rot(samples)[:, :, 2]
    axis_angles = np.rad2deg(np.arcsin(np.clip(axis[:, [0, 2]], -1., 1.)))
    edge = np.flatnonzero((np.arange(len(roll)) >= 1000) & (local_y < -44.))
    snapshots = []
    for t in [990, *range(1000, 1500, 50), 1480]:
        if t+5 > len(samples):
            break
        window = hits[(hits[:, 0] >= t) & (hits[:, 0] < t+5)]
        label = [names[str(int(link))] for link in window[:, 1]]
        lower = np.array([s in ('node0', 'node1', 'node2', 'node3', 'node4') for s in label], dtype=bool)
        gripper = np.array([s.startswith('gripper_') for s in label], dtype=bool)

        def contact(values):
            if not len(values):
                return None
            return dict(normal_N=float(values[:, 11].sum()/5),
                        vertical_N=float(values[:, 10].sum()/5),
                        weighted_y_mm=float(np.average(values[:, 3], weights=values[:, 11])))

        snapshots.append(dict(tick=t, relative_world_mm=delta[t].tolist(),
                              roll_local_y_mm=float(local_y[t]), roll_deg=float(np.rad2deg(roll[t])),
                              axis_xz_angles_deg=axis_angles[t].tolist(),
                              streak_ticks=int(samples[t, 14]), streak_slip_mm=float(1000.*samples[t, 18]),
                              lower=contact(window[lower]), gripper=contact(window[gripper])))
    return dict(first_late_edge_tick=int(edge[0]) if len(edge) else None, snapshots=snapshots)


def run(root, key):
    src = root/'out'/f'{key}.npz'
    archive = root/'lift'/src.name
    audit = archive.with_suffix('.json')
    report = root/'lift'/f'{key}-axial.json'
    meta = json.loads(audit.read_text())
    if report.exists():
        raise FileExistsError(report)
    if digest(src) != meta['trace_sha256']:
        raise ValueError('Trace changed since audit')
    rows = []
    with np.load(src, allow_pickle=False) as z, np.load(archive, allow_pickle=False) as data:
        wedge = z['poses'][:, :, z['links'].tolist().index('wedge')].astype(float)
        samples, roll = z['samples'].astype(float), z['joints'][:, :, 1].astype(float)
        for row in meta['rows']:
            i = row['lane']
            end = row['events']['tick']['tick']
            info = describe(wedge[i, :end], samples[i, :end], roll[i, :end],
                            data[f'{i}_contacts'], meta['link_ids'])
            rows.append(dict(lane=i, point=row['point'], method=row['method'], **info))
    result = dict(key=key, audit_sha256=digest(audit), archive_sha256=digest(archive),
                  source_sha256=digest(Path(__file__)), rows=rows)
    with report.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('keys', nargs='+')
    args = p.parse_args()
    for key in args.keys:
        run(args.root, key)
