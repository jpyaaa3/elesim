"""Infer the local rolling relation at a measured pair of contact points.

Resolve one degree of total bend per second into link velocities, then find
the cylinder translation that preserves both normal gaps. Equal required
spin at both supports gives one linear condition on the two rates. This
uses measured geometry for analysis only. It does not predict contact loads
or ensure that the assumed supports remain active.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .reuse import digest
from .wide_lift_velocity import _dot, _pairs, center_velocity, velocity


def tangent_law(normal, v3, v4):
    """Planar arrays have shape (ticks, two contacts, two coordinates)."""
    n = normal/np.linalg.norm(normal, axis=2, keepdims=True)
    tangent = n[:,:,::-1]*[-1.,1.]

    def derivative(link):
        center, _ = center_velocity(n, link)
        spin = _dot(center[:,None]-link, tangent)
        return center[:,0], spin[:,0]-spin[:,1]

    x3, t3 = derivative(v3)
    x4, t4 = derivative(v4)
    slope = np.divide(-t3, t4, out=np.full_like(t3, np.nan), where=abs(t4)>1e-6)
    return dict(dx_dq3=x3, dx_dq4=x4, ds_dq3=t3, ds_dq4=t4, dq4_dq3=slope, rolling_dx_dq3=x3+x4*slope)


def slopes(hits, names, poses, links, joints, stop):
    pairs, node = _pairs(hits, names, stop)
    if not len(pairs):
        return {}
    t = pairs[:,0].astype(int)
    ids = [links.index('wedge')]+[links.index(f'node{i}') for i in range(10)]
    pivots = poses[:,ids,:3][t]*1000.
    roll = joints[t,1]
    radial = np.column_stack((np.zeros(len(t)), -np.sin(roll), np.cos(roll)))

    def project(x):
        return np.column_stack((x[:,0], _dot(radial, x))).reshape(-1,2,2)

    def basis(begin):
        rates = np.zeros((len(t),12))
        rates[:,begin:begin+5] = np.pi/900.
        _, bend = velocity(pairs[:,2:5], pivots, roll, rates, node)
        return project(bend)

    return dict(tick=t[::2], **tangent_law(project(pairs[:,5:8]), basis(2), basis(7)))


def run(root, key):
    src = root/'out'/f'{key}.npz'
    audit = root/'lift'/f'{key}.json'
    previous = root/'lift'/f'{key}-velocity.json'
    dst = root/'lift'/f'{key}-slope.json'
    info = json.loads(audit.read_text())
    velocities = json.loads(previous.read_text())
    if (digest(src) != info['trace_sha256'] or dst.exists() or velocities['audit_sha256'] != digest(audit)):
        raise ValueError('Require matching original trace, audit, velocity analysis and a new output path')
    rows = []
    with np.load(src, allow_pickle=False) as z, np.load(audit.with_suffix('.npz'), allow_pickle=False) as a:
        links = z['links'].tolist()
        poses, joints = z['poses'].astype(float), z['joints'].astype(float)
        for row, profile in zip(info['rows'], velocities['rows'], strict=True):
            i = row['lane']
            if profile['lane'] != i:
                raise ValueError('Lane mismatch')
            data = slopes(a[f'{i}_contacts'], info['link_ids'], poses[i], links, joints[i],
                          row['events']['tick']['tick'])
            windows = []
            for period in profile['windows']:
                l, r = period['begin'], period['end_exclusive']
                mask = (data['tick'] >= l) & (data['tick'] < r) & np.isfinite(data['dq4_dq3'])
                if mask.any():
                    medians = {k: float(np.median(v[mask])) for k,v in data.items() if k!='tick'}
                    windows.append(dict(begin=l, end_exclusive=r, ticks=int(mask.sum()), **medians))
            rows.append(dict(lane=i, point=row['point'], method=row['method'], windows=windows))
    result = dict(key=key, velocity_sha256=digest(previous), source_sha256=digest(Path(__file__)),
                  units='median local derivatives, mm and total degrees', rows=rows)
    with dst.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('keys', nargs='+')
    args = parser.parse_args()
    for key in args.keys:
        run(args.root, key)
