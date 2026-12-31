"""Check edge engagement and available static friction in the stress traces.

Run after wide_lift_audit. Use only the measured contact points and load
fractions, without attempting to run physics at a different pressure. The
friction bound ignores all but two scalar equilibrium equations and assumes
the object is supported solely by the arm. It never classifies a replay.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .reuse import digest
from .wide_lift_audit import _local, _rot


def station(grip, cylinder, point_mm):
    """Closest point of the cylinder axis to a local rail through the hit.

    The contact rail runs along local -Z. Project both the point and the
    cylinder axis into local XY, solve for the closest axial parameter, then
    recover the abscissa on the unbounded rail. Locations beyond the claw
    tip are projections, not physical points on the claw.
    """
    c = 1000.*_local(grip, cylinder[:, :3])
    p = 1000.*_local(grip, point_mm/1000.)
    axis = np.einsum('nji,nj->ni', _rot(grip), _rot(cylinder)[:, :, 2])
    norm = np.sum(axis[:, :2]**2, axis=1)
    if np.min(norm) < 1e-6:
        raise ValueError('Cylinder axis parallel to the contact rail')
    along = np.sum((p-c)[:, :2]*axis[:, :2], axis=1)/norm
    return -p[:, 2], -c[:, 2]-axis[:, 2]*along


def friction_floor(records, proximal, center_mm, scale=1.):
    """Necessary coefficient for zero X force and moment about the chord.

    The chord runs from one center of pressure to the other. Each equation
    is divided by its signed residual after normal forces. Any convex
    combination has right side one. For each contact project its coefficient
    onto the tangent plane and sum the available contributions at unit mu.
    Sampling these combinations keeps the result a lower bound. A singular
    combination with nonzero demand gives infinity, even at high pressure.
    """
    fn = records[:, 11]*scale
    n = records[:, 5:8]
    p = records[:, 2:5]-center_mm
    if np.min(fn) <= 0. or not proximal.any() or proximal.all():
        raise ValueError('Expected positive normal force on both sides')
    a, b = (np.average(p[mask], weights=fn[mask], axis=0) for mask in (proximal, ~proximal))
    axis = (b-a)/np.linalg.norm(b-a)
    # Weight acts at the cylinder center. Required robot contact forces
    # sum to W, so their moment about the line through a is (-a) x W.
    w = np.array([0., 0., .3*9.81])
    lever = np.cross(axis, p-a)
    moment = -axis @ np.cross(a, w)-fn @ np.sum(lever*n, axis=1)
    forward = -fn @ n[:, 0]
    if abs(moment) > 1e-9 and abs(forward) > 1e-9:
        mix = np.linspace(0., 1., 101)[:, None, None]
        test = (1.-mix)*lever/moment+mix*[1., 0., 0.]/forward
    elif abs(moment) > 1e-9:
        test = lever[None]/moment
    elif abs(forward) > 1e-9:
        test = np.array([[[1., 0., 0.]]])/forward
    else:
        return 0.
    available = np.min(np.linalg.norm(np.cross(test, n), axis=2) @ fn)
    return float(1./available) if available > 1e-10 else np.inf


def examine(grip, samples, contacts, roll, names):
    """Paired observations in the pressure surge and early loaded roll."""
    stops = min(len(roll)-1, 981)
    groups = {}
    for hit in contacts:
        tick = int(hit[0])
        if 755 <= tick < stops:
            groups.setdefault(tick, []).append(hit)
    records = []
    for t, hits in sorted(groups.items()):
        hits = np.array(hits)
        links = [names[str(int(i))] for i in hits[:, 1]]
        near = np.array([name in ('node0', 'node1', 'node2', 'node3', 'node4') for name in links])
        claw = np.array([name.startswith('gripper_claw') for name in links])
        if not near.any() or not claw.any():
            continue
        j = int(np.argmax(np.where(claw, hits[:, 11], -np.inf)))
        contact, projection = station(grip[t:t+1], samples[t:t+1], hits[j:j+1, 2:5])
        row = dict(tick=t, rotation_deg=float(90.+roll[t]), ground=bool(samples[t, 11]),
                   contact_mm=float(contact[0]), projection_mm=float(projection[0]),
                   points=[int(near.sum()), int((~near).sum())], normal_N=float(hits[:, 11].sum()))
        if not row['ground']:
            bounds = [friction_floor(hits, near, samples[t, :3]*1000., k) for k in (.5, 1., 2.)]
            row['mu_lower'] = [float(x) if np.isfinite(x) else None for x in bounds]
        records.append(row)
    return records


def run(root, key):
    folder = root/'lift'
    audit = folder/f'{key}.json'
    data = audit.with_suffix('.npz')
    output = folder/f'{key}-edge.json'
    trace = root/'out'/data.name
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads(audit.read_text())
    if meta['trace_sha256'] != digest(trace):
        raise ValueError('Trace changed since audit')
    rows = []
    with np.load(data, allow_pickle=False) as derived, np.load(trace, allow_pickle=False) as raw:
        grip = raw['poses'][:, :, raw['links'].tolist().index('gripper_base')].astype(float)
        samples = raw['samples'].astype(float)
        for source in meta['rows']:
            i = source['lane']
            records = examine(grip[i], samples[i], derived[f'{i}_contacts'],
                              derived[f'{i}_roll_deg'], meta['link_ids'])
            crossing = next((r for r in records if r['projection_mm'] >= 89.), None)
            rows.append(dict(lane=i, point=source['point'], method=source['method'],
                             first_edge=crossing, paired=records))
    result = dict(key=key, audit_sha256=digest(audit), archive_sha256=digest(data),
                  source_sha256=digest(Path(__file__)), pressure_scales=[.5, 1., 2.],
                  singular_mu_lower='null', rows=rows)
    with output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('keys', nargs='+')
    args = p.parse_args()
    for key in args.keys:
        run(args.root, key)
