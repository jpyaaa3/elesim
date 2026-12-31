"""Decompose motion of a grasped cylinder in the rolling frame.

Run after wide_lift_audit. The reference is the first confirmed grasp.
Rigid carriage and restoring just X are geometric counterfactuals at the
recorded robot poses. Neither is a physical alternative trajectory.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import first
from .reuse import digest
from .roll_clearance import Assembly, BUNDLE, collision_parts
from .wide_lift_audit import housing


def carriage(arm_xyz, roll, cylinder):
    """Return coordinates along X, radial and axial directions in mm.

    Inputs in metres and radians start at confirmed grasp. Axial and radial
    directions refer to ideal progress from upright. The rigid case preserves
    the actual cylinder orientation offset and COM at the reference tick.
    """
    rotation = Rotation.from_rotvec((roll+np.pi/2)[:, None]*[1., 0., 0.])
    xyz = cylinder[:, :3]
    orientation = Rotation.from_quat(np.roll(cylinder[:, 3:7], -1, axis=1))
    uvw = rotation.inv().apply(xyz-arm_xyz)
    rigid = cylinder[:, :7].copy()
    rigid[:, :3] = arm_xyz + rotation.apply(uvw[0])
    aligned = rotation*rotation[0].inv()*orientation[0]
    rigid[:, 3:7] = np.roll(aligned.as_quat(), 1, axis=1)
    cosine = (orientation.apply([0.,0.,1.])*aligned.apply([0.,0.,1.])).sum(axis=1)
    return 1000*uvw, np.rad2deg(np.arccos(np.clip(cosine, -1., 1.))), rigid


def analyze(row, states, poses, roll, links, shapes, radius):
    if 'grasp_tick' not in row['events']:
        return dict(grasp=False)
    start, end = [row['events'][k]['tick'] for k in ('grasp_tick','tick')]
    window = slice(start, end+1)
    angle = roll[window]
    actual = states[window, :7]
    origin = poses[window, links.index('wedge'), :3]
    uvw, tilt, rigid = carriage(origin, angle, actual)
    events = dict(grasp=0, terminal=end-start)
    for a in (15,30,45,60,75,88):
        events[f'roll_{a}'] = first(angle >= np.deg2rad(a-90.))
    for j, key in enumerate(('forward', 'radial', 'axial')):
        events[f'{key}_5mm'] = first(abs(uvw[:, j]-uvw[0,j]) > 5)
    events = {name: int(t) for name, t in events.items() if t is not None}
    idx = np.array(list(events.values()))
    restored = actual.copy()
    restored[:,0] = rigid[:,0]
    data = dict(tick=start+idx, roll_deg=np.rad2deg(angle[idx]), uvw_mm=uvw[idx],
                shift_mm=uvw[idx]-uvw[0], axis_error_deg=tilt[idx], floor_mm=states[start+idx,13]*1000)
    for link, vertices in shapes.items():
        for mode, target in [('actual', actual), ('restore_x', restored), ('rigid', rigid)]:
            body = poses[start+idx,links.index(link)]
            gap, extent = housing(vertices, body, target[idx], radius)
            # Beyond the end planes, a projected overlap alone is inconclusive.
            data[f'{link}_{mode}_mm'] = np.where(extent < 550., gap, np.nan)
    records = {}
    for j, name in enumerate(events):
        records[name] = {k: np.round(v[j], 5).tolist() if np.isfinite(v[j]).all() else None
                         for k,v in data.items()}
    return dict(grasp=True, events=records)


def run(root, key):
    trace = root/'out'/f'{key}.npz'
    audit = root/'lift'/f'{key}.json'
    dst = root/'lift'/f'{key}-motion.json'
    if dst.exists():
        raise FileExistsError(dst)
    info = json.loads(audit.read_text())
    if digest(trace) != info['trace_sha256']:
        raise ValueError('Trace changed after audit')
    parts = collision_parts(Assembly().root, BUNDLE)
    shapes = {p['name']: p['vertices'] for p in parts if p['name'] in ('plate', 'housing')}
    rows = []
    with np.load(trace, allow_pickle=False) as z:
        poses = z['poses'].astype(float)
        links = z['links'].tolist()
        roll = z['joints'][:,:,1].astype(float)
        samples = z['samples'].astype(float)
        for row in info['rows']:
            i = row['lane']
            values = analyze(row, samples[i], poses[i], roll[i], links, shapes, info['diameter_mm']/2)
            rows.append(dict(method=row['method'], point=row['point'], reason=row['reason'], **values))
    result = dict(key=key, diameter_mm=info['diameter_mm'], audit_sha256=digest(audit),
                  source_sha256=digest(Path(__file__)), rows=rows)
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
