"""Separate measured contact motion, joint kinematics and cylinder motion.

Each tick uses the largest active normal on each side. The robot Jacobian
is evaluated at the measured link poses with two alternative rates: solved
joint differences or command differences. A two-contact translation estimate
holds both normal gaps fixed in the rolling plane. The difference of the two
required tangential velocities cancels ideal cylinder spin. Its magnitude
estimates the combined planar slip required on that assumed contact branch.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .physics import DT
from .reuse import digest
from .wide_lift_audit import _past


def velocity(contacts, pivots, roll, rates, node):
    """World material velocity in mm/s from the 12 measured joint rates.

    Inputs are contact and pivot coordinates in mm, roll in radians,
    linear rate in m/s and angular rates in rad/s.
    """
    direction = np.zeros_like(contacts)
    direction[:,1] = np.cos(roll)
    direction[:,2] = np.sin(roll)
    # Wedge is pivot 0. Node i's origin is the pivot of its bend.
    levers = contacts[:,None]-pivots
    translating = np.column_stack((1000*rates[:,0], np.zeros((len(rates),2))))
    rotating = rates[:,1,None]*np.cross([1.,0.,0.], levers[:,0])
    bent = np.cross(direction[:,None], levers[:,1:])
    mask = np.arange(10) <= node[:,None]
    bend = np.einsum('nik,ni->nk', bent, rates[:,2:]*mask)
    return translating+rotating+bend, bend


def _dot(x, y):
    return np.sum(x*y, axis=-1)


def center_velocity(normals, contact_velocity):
    """Solve n_i·v_center = n_i·v_link per contact in the rolling plane.

    Suppress near-collinear pairs. Velocity fields include both components
    of each link's planar velocity in the rotating frame.
    """
    n = normals/np.linalg.norm(normals, axis=2, keepdims=True)
    good = np.abs(np.linalg.det(n)) > .1
    center = np.full_like(n[:,0], np.nan)
    rhs = _dot(n, contact_velocity)
    center[good] = np.linalg.solve(n[good], rhs[good,:,None])[:,:,0]
    tangent = n[:,:,::-1]*[-1.,1.]
    surface = _dot(tangent, center[:,None]-contact_velocity)
    return center, abs(surface[:,0]-surface[:,1])


def _pairs(hits, names, stop):
    index = np.full((stop,2), -1, dtype=int)
    nodes = np.full(len(hits), -1, dtype=int)
    for k in np.argsort(hits[:,11]):
        tick, link = hits[k,:2].astype(int)
        name = names[str(link)]
        if name.startswith('node'):
            nodes[k] = int(name[4:])
        elif name.startswith('gripper_'):
            nodes[k] = 9
        if 0 < tick < stop and nodes[k] >= 0:
            index[tick,int(nodes[k] >= 5)] = k
    select = index[np.all(index>=0, axis=1)].flatten()
    return hits[select], nodes[select]


def analyze(hits, names, states, poses, links, joints, commands, stop):
    """Return arrays for the paired ticks before the first final verdict."""
    pairs, node = _pairs(hits, names, stop)
    if not len(pairs):
        return {}
    t = pairs[:,0].astype(int)
    xyz = pairs[:,2:5]
    link = pairs[:,1].astype(int)
    previous = np.empty_like(xyz)
    for k in np.unique(link):
        mask = link == k
        body = poses[:,links.index(names[str(k)])]
        previous[mask] = 1000*_past(body, t[mask], xyz[mask]/1000.)
    pivot_ids = [links.index('wedge')]+[links.index(f'node{i}') for i in range(10)]
    pivots = poses[:,pivot_ids,:3]*1000
    roll = joints[:,1]
    x = (xyz+previous)/2.
    p = (pivots[t]+pivots[t-1])/2.
    r = (roll[t]+roll[t-1])/2.
    measured = (xyz-previous)/DT
    qdot = (joints[t,:12]-joints[t-1,:12])/DT
    udot = (commands[t]-commands[t-1])/DT
    u = np.column_stack((udot[:,:2], np.repeat(udot[:,2:],5,axis=1)))
    actual, solved_bend = velocity(x, p, r, qdot, node)
    target, command_bend = velocity(x, p, r, u, node)
    # The gripper base and the contact on its rigid claw have different
    # lever arms. Compare them at the same instants on the same geometry.
    base = poses[:,links.index('gripper_base'),:3]*1000.
    base_world = (base[t]-base[t-1])/DT
    base_cmd, _ = velocity((base[t]+base[t-1])/2., p, r, u, np.full_like(node, 9))
    radial = np.column_stack((np.zeros(len(r)), -np.sin(r), np.cos(r)))

    def project(v):
        return np.column_stack((v[:,0], _dot(radial,v))).reshape(-1,2,2)

    normals = project(pairs[:,5:8])
    com_actual, slip_actual = center_velocity(normals, project(solved_bend))
    com_target, slip_target = center_velocity(normals, project(command_bend))
    ticks = t[::2]
    relative = states[:,:3]*1000-pivots[:,0]
    rolling = np.column_stack((relative[:,0], -np.sin(roll)*relative[:,1]+np.cos(roll)*relative[:,2]))
    center = (rolling[ticks]-rolling[ticks-1])/DT
    return dict(tick=ticks, link=link.reshape(-1,2), normal_N=pairs[:,11].reshape(-1,2),
                gripper_world=base_world[1::2], gripper_cmd=base_cmd[1::2],
                distal_world=measured[1::2], distal_cmd=target[1::2],
                jacobian_error=np.linalg.norm(actual-measured, axis=1).reshape(-1,2),
                center_measured=center, center_solved=com_actual, center_cmd=com_target,
                slip_solved=slip_actual, slip_cmd=slip_target,
                slip_measured=pairs[:,16].reshape(-1,2).sum(1))


def summarize(data, begin, end):
    if not data:
        return None
    mask = (data['tick'] >= begin) & (data['tick'] < end)
    if not mask.any():
        return None
    used = mask & np.isfinite(data['slip_solved'])
    result = dict(begin=begin, end_exclusive=end, paired_ticks=int(mask.sum()), used=int(used.sum()))
    if not used.any():
        return result
    for name, values in data.items():
        if name not in ('tick','link'):
            result[name] = np.round(values[used].mean(axis=0), 5).tolist()
    return result


def run(root, key):
    src = root/'out'/f'{key}.npz'
    folder = root/'lift'
    audit = folder/f'{key}.json'
    dst = folder/f'{key}-velocity.json'
    info = json.loads(audit.read_text())
    if digest(src) != info['trace_sha256'] or dst.exists() or dst.with_suffix('.npz').exists():
        raise ValueError('Require an unchanged trace and new output paths')
    rows, arrays = [], {}
    with np.load(src, allow_pickle=False) as z, np.load(audit.with_suffix('.npz'), allow_pickle=False) as a:
        links = z['links'].tolist()
        states, poses, joints, cmds = [z[n].astype(float) for n in ('samples','poses','joints','commands')]
        for row in info['rows']:
            i = row['lane']
            stop = row['events']['tick']['tick']
            values = analyze(a[f'{i}_contacts'], info['link_ids'], states[i], poses[i], links,
                             joints[i], cmds[i], stop)
            windows = [summarize(values, l, min(r, stop)) for l,r in
                       [(720,755), (755,785), (785,817), (817,850), (850,900), (900,970), (970,1150)]]
            rows.append(dict(lane=i, point=row['point'], method=row['method'], reason=row['reason'],
                             windows=[x for x in windows if x]))
            arrays.update({f'{i}_{name}': v for name,v in values.items()})
    with dst.with_suffix('.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    report = dict(key=key, audit_sha256=digest(audit), source_sha256=digest(Path(__file__)),
                  units='mm/s except newtons and tick numbers', rows=rows)
    with dst.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('keys', nargs='+')
    args = parser.parse_args()
    for key in args.keys:
        run(args.root, key)
