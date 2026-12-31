"""Offline virtual load design check. Only public geometry, no dynamics."""
import json
import hashlib
from xml.etree import ElementTree
from scipy.spatial.transform import Rotation
import csv
import sys
import numpy as np

from .hug_diameter import geometry as geo


def transform(joint):
    origin = joint.find('origin')
    t = np.eye(4)
    t[:3, 3] = 1000 * np.fromstring(origin.get('xyz'), sep=' ')
    t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()
    return t


def claw_midpoint(joints, assets):
    points = []
    for side in ('left', 'right'):
        name = 'gripper_claw_'+side
        f = json.loads((assets/name/(name+'_frame.json')).read_text())
        points.append((transform(joints[name]) @ np.r_[1000*np.array(f['connectors']['to']['p']), 1])[:3])
    return np.mean(points, axis=0)


def hug_mount(joints, q, xy):
    # Before node0 bends, local -Z maps to robot right at roll -90 degrees.
    t = np.eye(4)
    for i, angle in enumerate(np.deg2rad(np.repeat(q, 5)/5)):
        j = joints[f'node{i}']
        if i:
            t = t @ transform(j)
        axis = np.fromstring(j.find('axis').get('xyz'), sep=' ')
        t[:3, :3] = t[:3, :3] @ Rotation.from_rotvec(axis*angle).as_matrix()
    t = t @ transform(joints['gripper_base'])
    x, y = xy
    center = np.array([y-geo.MANIFEST['solver_origin_offset_mm'], 0., -x])
    return t[:3, :3].T @ (center-t[:3, 3])


def check():
    policy = geo.POLICY.parent/'hug-wide'
    physics = geo.POLICY.parents[1]/'models/assemblies/zed-mini/robot.physics.urdf'
    if hashlib.sha256(physics.read_bytes()).hexdigest() != geo.MANIFEST['required_physics']['model_sha256']:
        raise ValueError("Wrong physics")
    joints = {j.find('child').get('link'): j for j in ElementTree.parse(physics).findall('joint')}
    print('gripper_base midpoint mm', claw_midpoint(joints, physics.parent/'assets'), file=sys.stderr)
    manifest = json.loads((policy/'manifest.json').read_text())
    results = []
    for d in range(50, 201, 5):
        if d == 100:
            anchors = geo.MANIFEST['anchors']
        else:
            path = policy/f'd{d}.npz'
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[str(d)]:
                raise ValueError("Wrong layer")
            with np.load(path, allow_pickle=False) as z:
                anchors = json.loads(z['rows'].item())
        qq = [a['q_deg'] for a in anchors]
        roots = geo.forward_many(qq + [[-170, 170], [0, 0]], d)
        if any(roots[-2:]):
            raise ValueError("Unexpected Home or straight candidate")
        inverse = geo.inverse_many([a['xy_mm'] for a in anchors], d)
        for a, hits, rev in zip(anchors, roots[:-2], inverse, strict=True):
            match = [r for r in hits if np.linalg.norm(np.subtract(r['xy_mm'], a['xy_mm'])) < .5]
            ok = any(np.max(np.abs(np.subtract(r['q_deg'], a['q_deg']))) < .25
                     and np.linalg.norm(np.subtract(r['xy_mm'], a['xy_mm'])) < .5 for r in rev)
            results.append(dict(d=d, q=a['q_deg'], xy=a['xy_mm'], roots=len(hits),
                                same_xy=bool(match), same_q=ok,
                                mount=hug_mount(joints,a['q_deg'],a['xy_mm']) if match and ok else None))
    return results


if __name__ == '__main__':
    rows = check()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['diameter_mm','q3_deg','q4_deg','solver_x_mm','solver_y_mm','roots',
                     'forward_match','inverse_match','gripper_x_mm','gripper_y_mm','gripper_z_mm'])
    for r in rows:
        mount = ('',)*3 if r['mount'] is None else np.round(r['mount'], 5)
        writer.writerow([r['d'], *r['q'], *r['xy'], r['roots'], r['same_xy'], r['same_q'], *mount])

