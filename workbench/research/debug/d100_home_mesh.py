"""Offline D100 return. Compare exact-opening spheres and strict mesh crossing witnesses."""
from hashlib import sha256
import json
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import brentq, linprog
from scipy.spatial.distance import cdist

from elesim_pilot.config import load_app_config
from elesim_pilot.robot.arm.manual_collision import ArmClearanceViolation, ManualArmCollision
from elesim_pilot.robot.arm.predicted_manual import ServoProfile, PredictedManualCollision
from workbench.research.debug.manual_collision_timing import ROOT, cases
from workbench.research.debug.manual_policy_comparison import build_library
from workbench.research.debug.mounted_hug_collision import BASE, MODEL, MOUNT, MountedGeometry, commands

HOUSING = 'housing'
CLAW = 'gripper_claw_right'


def triangles(arm, name):
    root = arm.model_dir.parents[1]/'assemblies'/arm.model_dir.name

    def checked(path):
        data = (root/path).read_bytes()
        if sha256(data).hexdigest() != arm.source_hashes[path]:
            raise ValueError(f'Mesh source mismatch for {path}')
        return data

    robot = ET.fromstring(checked('arm.urdf'))
    collision, = robot.findall(f"link[@name='{name}']/collision")
    mesh = collision.find('geometry/mesh')
    if collision.find('origin').attrib != {'xyz': '0 0 0', 'rpy': '0 0 0'} or mesh.get('scale'):
        raise ValueError('Expected unscaled link-frame collision vertices')
    if name == CLAW:
        joint, = [j for j in robot.findall('joint') if j.find('child').get('link') == name]
        source = next(j for j in arm.joints if j['child'] == name)
        if (joint.get('type') != 'prismatic' or joint.find('axis').get('xyz') != '0 0 1'
                or [float(joint.find('limit').get(k)) for k in ('lower', 'upper')] != [0., .02]
                or source['kind'] != 'fixed'):
            raise ValueError('Unexpected right claw stroke')
    rows = [line.split() for line in checked(mesh.get('filename')).splitlines()]
    vertices = np.array([r[1:] for r in rows if r[:1] == [b'v']], float)
    faces = np.array([[int(x.split(b'/')[0]) for x in r[1:]] for r in rows if r[:1] == [b'f']])
    if faces.shape[1] != 3 or faces.min() < 1 or faces.max() > len(vertices):
        raise ValueError('Expected triangular OBJ faces')
    return vertices[faces-1]


def crossing(a, b):
    """Strict segment/triangle crossing only. Absence of a witness does not prove separation."""
    candidates = ((a.min(1)[:, None] <= b.max(1)).all(2)
                  & (a.max(1)[:, None] >= b.min(1)).all(2))
    i, j = np.nonzero(candidates)
    for edges, target in ((a[i], b[j]), (b[j], a[i])):
        t, u, v = target.transpose(1, 0, 2)
        for k in range(3):
            start = edges[:, k]
            delta = edges[:, (k+1) % 3]-start
            # start + s*delta = t + x*(u-t) + y*(v-t)
            mat = np.stack([delta, t-u, t-v], axis=2)
            ok = np.abs(np.linalg.det(mat)) > 1e-14
            if not np.any(ok):
                continue
            sol = np.linalg.solve(mat[ok], (t-start)[ok, :, None])[:, :, 0]
            s, x, y = sol.T
            inside = (sol.min(1) > 1e-7) & (s < 1-1e-7) & (x+y < 1-1e-7)
            if inside.any():
                m = np.flatnonzero(inside)[0]
                index = np.flatnonzero(ok)[m]
                return dict(housing_face=int(i[index]), claw_face=int(j[index]),
                            xyz_plate_m=(start[index]+s[m]*delta[index]).tolist())
    return None


def separation(a, b):
    """Return a verified lower bound along one separating axis, not penetration depth."""
    left, right = (np.unique(mesh.reshape(-1, 3), axis=0) for mesh in (a, b))
    # Seek a normal n and offset h with left@n <= h <= right@n - gap.
    constraints = np.vstack((np.c_[left, -np.ones(len(left)), np.zeros(len(left))],
                             np.c_[-right, np.ones(len(right)), np.ones(len(right))]))
    result = linprog([0., 0., 0., 0., -1.], A_ub=constraints, b_ub=np.zeros(len(constraints)),
                     bounds=[(-1, 1)]*3 + [(None, None), (0, None)])
    if not result.success or result.x[4] <= 1e-9:
        return None
    axis = result.x[:3] / np.linalg.norm(result.x[:3])
    gap = float((right @ axis).min() - (left @ axis).max())
    return dict(axis_plate=axis.tolist(), lower_bound_m=gap) if gap > 1e-9 else None


def first_rejection(profile, start, goal, times, knots):
    """Recover the native traversal's reported pose on this rest-to-rest path."""
    with tempfile.TemporaryDirectory() as folder:
        checker = PredictedManualCollision(ManualArmCollision(MODEL), profile, build_library(folder))
        try:
            checker.require_path(start, goal, BASE, MOUNT)
        except ArmClearanceViolation as exc:
            q = exc.q
        else:
            raise ValueError("Expected D100 Home rejection")
    report = checker.diagnostic
    if report['pair'] != f'{HOUSING} / {CLAW}':
        raise ValueError(f"Unexpected rejection: {report}")
    # The sum of directed displacements is monotone for a stationary start.
    direction = np.sign(goal-start)
    for i in range(0, len(times)-2, 2):
        a, mid, b = knots[i:i+3]
        def pose(t):
            return a*(1-t)+b*t+4*t*(1-t)*(mid-(a+b)/2)
        if (a-q) @ direction <= 0 <= (b-q) @ direction:
            t = brentq(lambda x: (pose(x)-q) @ direction, 0., 1.)
            if np.allclose(pose(t), q, atol=1e-10, rtol=0):
                return dict(report, time_s=float(times[i]+t*(times[i+2]-times[i])), q=q.tolist())
    raise ValueError("Reported joint position does not lie on the predicted return path")


def compare():
    mapping = load_app_config(str(ROOT/'payload/config/pilot/config.yaml')).mapping_config
    point, path = commands(100)
    home = np.array(cases(mapping)['home'][1])
    home[1] = 0.
    geometry = MountedGeometry()
    arm = geometry.original
    final = np.clip(path[-1], *arm.bounds.T)
    if point != 179 or np.max(abs(final-path[-1])) > 1e-7:
        raise ValueError('Unexpected D100 final command')
    profile = ServoProfile(mapping)
    times, knots = profile.checkpoints(final, home)
    housing, claw = (triangles(arm, name) for name in (HOUSING, CLAW))
    radii = geometry.radii[HOUSING][:, None]+geometry.radii[CLAW]
    samples = []
    for i in range(0, len(times)-2, 2):
        a, mid, b = knots[i:i+3]
        for t in np.arange(100)/100:
            q = a*(1-t)+b*t+4*t*(1-t)*(mid-(a+b)/2)
            samples.append((times[i]+t*(times[i+2]-times[i]), q))
    samples.append((times[-1], home))
    result = dict(point=point, start=final.tolist(), goal=home.tolist(), samples=len(samples), positions=[])
    rejection = first_rejection(profile, final, home, times, knots)
    result['first_rejection'] = rejection
    rejection['openings'] = []
    def transform(poses, name, points):
        tf = poses[name]
        return points @ tf[:3, :3].T + tf[:3, 3]

    def sphere_gap(poses, dz):
        left = transform(poses, HOUSING, geometry.local[HOUSING])
        right = transform(poses, CLAW, geometry.local[CLAW]+[0, 0, dz])
        return float((cdist(left, right)-radii).min())

    poses = arm.link_poses(np.asarray(rejection['q']))
    left = transform(poses, HOUSING, housing)
    # Every vertex translates linearly along the prismatic joint. Projection
    # extrema over the entire stroke therefore occur at one of the endpoints.
    endpoints = np.concatenate([transform(poses, CLAW, claw+[0, 0, dz]) for dz in (0., .02)])
    rejection['full_stroke_separation'] = separation(left, endpoints)
    strokes = (0., .01, .02)
    for dz in strokes:
        right = transform(poses, CLAW, claw+[0, 0, dz])
        rejection['openings'].append(dict(stroke_mm=dz*1000, sphere_gap_m=sphere_gap(poses, dz),
                                          separation=separation(left, right), mesh_crossing=crossing(left, right)))

    minima = {}
    for stamp, q in samples:
        poses = arm.link_poses(q)
        for dz in strokes:
            gap = sphere_gap(poses, dz)
            if dz not in minima or gap < minima[dz]['sphere_gap_m']:
                minima[dz] = dict(stroke_mm=dz*1000, time_s=float(stamp), q=q.tolist(), sphere_gap_m=gap)
    for dz in strokes:
        worst = minima[dz]
        poses = arm.link_poses(np.asarray(worst['q']))
        worst['mesh_crossing'] = crossing(transform(poses, HOUSING, housing),
                                          transform(poses, CLAW, claw+[0, 0, dz]))
        result['positions'].append(worst)
    return result


if __name__ == '__main__':
    print(json.dumps(compare(), indent=2))
