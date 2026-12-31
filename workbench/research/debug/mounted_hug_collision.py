"""Check Robot Hug waypoints against the mounted cuRobo geometry without motor I/O."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
import yaml

from elesim_pilot.robot.arm.go2_world import (
    BODY_MIN, BODY_MAX, apply_mounted_geometry, plate_floor_gap,
)
from elesim_pilot.robot.arm.iklib.kinematics import _forward_link_tf
from elesim_pilot.robot.arm.joint_defs import JointLimit
from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
from elesim_pilot.robot_hug import HugModel, bind_robot_d100, robot_d100_commands


DATA = Path(__file__).resolve().parents[3]/'payload/data'
MODEL = DATA/'models/planning/zed-mini'
MOUNT = np.eye(4)
MOUNT[:3, 3] = [.315, 0., .087]
BASE = MOUNT.copy()
BASE[2, 3] += .32


def commands(diameter, model_dir=MODEL):
    ctx = json.loads((DATA/'models/arm/default.json').read_text())['context']
    ctx['limit'] = JointLimit(**ctx['limit']['value'])
    ctx['base_world_T'] = BASE
    origin, rotation = _forward_link_tf(ctx, [0.]*4)['node0']
    model = HugModel(DATA/'policies/hug-d100')
    model.validate_robot(model_dir/'arm.urdf')
    if diameter == 100:
        bind_robot_d100(model)
    target = {100: [.407, .102, .55], 180: [.4703, .1391, .55]}[diameter]
    p = rotation.T @ (target-origin)
    row = model.capture_solution([-p[1]*1000, p[0]*1000+144.5], 1., diameter=diameter)
    path = robot_d100_commands(model, row) if diameter == 100 else model.commands(row)
    return row['point'], path


def box_gap(points, radii, low, high):
    return float(np.min(np.linalg.norm(points-np.clip(points, low, high), axis=1)-radii))


class MountedGeometry:
    def __init__(self, model=MODEL):
        self.original = ArmSelfCollision(model, margin_m=0.)
        kin = yaml.safe_load((model/'robot.yml').read_text())['robot_cfg']['kinematics']
        profile = json.loads((model/'metadata.json').read_text())['mounted_collision']
        self.boxes, _ = apply_mounted_geometry(kin, profile)
        data = kin['collision_spheres']
        self.local = {n: np.array([s['center'] for s in rows]) for n, rows in data.items()}
        self.radii = {n: np.array([s['radius'] for s in rows]) for n, rows in data.items()}
        self._update_radii()

    def claw_envelope(self, lower, upper):
        result = copy.copy(self)
        result.local, result.radii = self.local.copy(), self.radii.copy()
        for name, sign in [('gripper_claw_left', -1), ('gripper_claw_right', 1)]:
            result.local[name] = self.local[name]+[0, 0, sign*(lower+upper)/2]
            result.radii[name] = self.radii[name]+(upper-lower)/2
        result._update_radii()
        return result

    def _update_radii(self):
        self.pair_radii = {(a, b): self.radii[a][:, None]+self.radii[b][None, :]
                           for a, b in self.original.pairs if a != 'plate'}
        self.all_radii = np.concatenate(list(self.radii.values()))

    def gaps(self, q):
        poses = self.original.link_poses(q)
        centers = {n: pts @ poses[n][:3, :3].T+poses[n][:3, 3] for n, pts in self.local.items()}
        pairs = {(a, b): (cdist(centers[a], centers[b])-r).min()
                 for (a, b), r in self.pair_radii.items()}
        plate = min(box_gap(points, self.radii[name], low, high)
                    for name, points in centers.items() if name != 'housing'
                    for low, high in self.boxes)
        xyz = np.concatenate(list(centers.values()))
        body = min(box_gap(xyz+MOUNT[:3, 3], self.all_radii, low, high)
                   for low, high in zip(BODY_MIN, BODY_MAX, strict=True))
        floor = min(plate_floor_gap(self.boxes, BASE), (xyz[:, 2]+BASE[2, 3]-self.all_radii).min())
        nearest = min(pairs, key=pairs.get)
        housing = min(gap for (a, b), gap in pairs.items() if a == 'housing' and b.startswith('gripper_claw'))
        return nearest, [pairs[nearest], housing, plate, body, floor]


def compare(diameter, geometry, cuda=None):
    point, path = commands(diameter)
    clipped = np.clip(path, *geometry.original.bounds.T)
    if path.shape != (2001, 4) or not np.isfinite(path).all() or np.max(abs(path-clipped)) > 1e-7:
        raise ValueError('invalid Robot Hug path')
    unique, index = np.unique(clipped, axis=0, return_inverse=True)
    index = index.ravel()
    before = np.array([geometry.original.configuration_free(q) for q in unique])[index]
    pairs, rows = zip(*(geometry.gaps(q) for q in unique))
    gaps = np.asarray(rows)[index]
    if not np.isfinite(gaps).all():
        raise ValueError('invalid clearance')
    result = dict(diameter_mm=diameter, point=point, samples=len(path),
                  original_self_blocked=int((~before).sum()),
                  mounted_blocked=int(np.any(gaps <= 0, axis=1).sum()),
                  closest_pair=pairs[index[gaps[:, 0].argmin()]],
                  minimum_mm=dict(zip(('self', 'housing_claw', 'plate', 'body', 'floor'),
                                      (1000*gaps.min(axis=0)).round(4).tolist())))
    if cuda is not None:
        meta = json.loads((DATA/'policies/hug-d100/manifest.json').read_text())
        cuda.validate_hug_path(clipped, start=meta['home'], max_step=meta['max_step'])
        result['cuda_full_stroke'] = 'passed'
    return result


def batch_contacts(geometry, q):
    """Use per-link bounding boxes only to prune disjoint pairs before exact checks."""
    frames = {'plate': np.broadcast_to(np.eye(4), (len(q), 4, 4))}
    for joint in geometry.original.joints:
        tf = np.tile(joint['t'], (len(q), 1, 1))
        if joint['index'] is not None:
            angle = q[:, joint['index']]*joint['multiplier'] + joint['offset']
            delta = angle[:, None]*joint['axis']
            if joint['kind'] == 'prismatic':
                tf[:, :3, 3] += delta @ joint['t'][:3, :3].T
            elif joint['kind'] == 'revolute':
                tf[:, :3, :3] = joint['t'][:3, :3] @ Rotation.from_rotvec(delta).as_matrix()
            else:
                raise ValueError('unknown joint')
        frames[joint['child']] = frames[joint['parent']] @ tf
    centers, bounds = {}, {}
    collisions = np.zeros(len(q), bool)
    for name, local in geometry.local.items():
        tf = frames[name]
        xyz = centers[name] = local @ tf[:, :3, :3].transpose(0, 2, 1)+tf[:, None, :3, 3]
        r = geometry.radii[name]
        low, high = bounds[name] = (xyz-r[:, None]).min(axis=1), (xyz+r[:, None]).max(axis=1)
        collisions |= low[:, 2]+BASE[2, 3] <= 0
        boxes = list(zip(BODY_MIN-MOUNT[:3, 3], BODY_MAX-MOUNT[:3, 3], strict=True))
        if name != 'housing':
            boxes.extend(geometry.boxes)
        for lo, hi in boxes:
            candidates = np.flatnonzero(((low <= hi) & (high >= lo)).all(axis=1))
            delta = xyz[candidates]-np.clip(xyz[candidates], lo, hi)
            collisions[candidates] |= (np.sum(delta**2, axis=2) <= r**2).any(axis=1)
    for (a, b), radii in geometry.pair_radii.items():
        lo, hi = bounds[a]
        left, right = bounds[b]
        candidates = np.flatnonzero(((lo <= right) & (left <= hi)).all(axis=1))
        for i in candidates:
            if np.any(cdist(centers[a][i], centers[b][i]) <= radii):
                collisions[i] = True
    return collisions


def all_d100(geometry, cuda=None, stroke=False):
    model = HugModel(DATA/'policies/hug-d100')
    model.validate_robot(MODEL/'arm.urdf')
    bind_robot_d100(model)
    if plate_floor_gap(geometry.boxes, BASE) <= 0:
        raise ValueError('fixed plate below floor')
    failed, count = {}, 0
    refined, closed = {}, {}
    if stroke:
        core = geometry
        geometry = core.claw_envelope(0., .02)
        envelopes = [core.claw_envelope(i*.0025, (i+1)*.0025) for i in range(8)]
        shut = core.claw_envelope(.02, .02)
    for row in model.capture.rows:
        path = robot_d100_commands(model, row)
        clipped = np.clip(path, *geometry.original.bounds.T)
        if path.shape != (2001, 4) or not np.isfinite(path).all() or np.max(abs(path-clipped)) > 1e-7:
            raise ValueError('invalid D100 trajectory')
        unique, index = np.unique(clipped, axis=0, return_inverse=True)
        hits = batch_contacts(geometry, unique)[index.ravel()]
        if hits.any():
            failed[row['point']] = int(hits.sum())
            if stroke:
                # Only broad-envelope hits can contain a narrower hit.
                subset = clipped[hits]
                fine = np.logical_or.reduce([batch_contacts(g, subset) for g in envelopes])
                exact = batch_contacts(shut, subset)
                if fine.any():
                    refined[row['point']] = int(fine.sum())
                if exact.any():
                    closed[row['point']] = int(exact.sum())
        if cuda is not None:
            cuda.validate_hug_path(clipped, start=model.meta["home"], max_step=model.meta["max_step"])
        count += len(path)
    result = dict(paths=len(model.capture.rows), samples=count, blocked=failed)
    if stroke:
        result.update(eight_envelopes=refined, closed=closed)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--all-d100', action='store_true')
    parser.add_argument('--full-stroke', action='store_true', help='CPU sensitivity test with the manual claw envelope')
    args = parser.parse_args()
    cuda = None
    if args.cuda:
        from elesim_pilot.robot.arm.curobo import CuRoboPlanner
        cuda = CuRoboPlanner(MODEL, world={}, body_from_plate=MOUNT)
        cuda.set_base(BASE)
    geometry = MountedGeometry()
    if args.all_d100:
        result = all_d100(geometry, cuda, args.full_stroke)
    else:
        if args.full_stroke:
            geometry = geometry.claw_envelope(0., .02)
        result = [compare(d, geometry, cuda) for d in (100, 180)]
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
