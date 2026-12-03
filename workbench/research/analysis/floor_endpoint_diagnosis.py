"""Replay the observable subset of a failed floor-view search.

The ordinary UI report retains only the first 16 unknown cells, and floor-look
depth frames and the final collision cloud are not recorded. This reconstructs
the seeded camera catalog and previous view poses from telemetry, then examines
that subset with the shipped collision model. It is not an exact replay of the
original search, an environment certificate, or permission to move a robot.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from elesim_pilot.reconstruction.scan_collision import ScanCollision
from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
from elesim_pilot.vision.partial_cloud import ArmCameraModel, SensorObservation, reconstruct_view


UNCERTAINTY = np.array([.001, .015, .015, .015])


def body_transform(host):
    result = np.eye(4)
    result[:3, 3] = host['go2_base_pos']
    result[:3, :3] = Rotation.from_euler('xyz', host['go2_base_rpy']).as_matrix()
    return result


def joints(host):
    q = host['q']
    return np.array([q[k] for k in ('linear_m', 'roll_rad', 'theta1_rad', 'theta2_rad')])


def nearest_host(rows, stamp):
    hosts = [r['host'] for r in rows if (r.get('host') or {}).get('go2_base_pos') is not None
             and (r.get('host') or {}).get('go2_base_timestamp_s')]
    return min(hosts, key=lambda h: abs(h['go2_base_timestamp_s'] - stamp))


def match_previous_views(rows, qs, model, mount):
    out = []
    for attempt in range(1, 6):
        measured = next(r for r in rows if (r.get('mobile') or {}).get('phase') == 'post_scan_acquire'
                        and (r.get('mobile') or {}).get('mapping_attempts') == attempt
                        and (r.get('host') or {}).get('q'))
        distance = np.max(abs(qs - joints(measured['host'])) / UNCERTAINTY, axis=1)
        index = int(distance.argmin())
        if distance[index] > 1:
            raise ValueError(f'No catalog pose matches completed floor view {attempt}')
        # A stale floor-search summary can persist briefly after an attempt
        # increments. Match the corresponding recorded unknown-cell count.
        expected = [560, 413, 238, 147, 127][attempt - 1]
        planned = next(r for r in rows if (r.get('mobile') or {}).get('phase') == 'map_search'
                       and (r.get('mobile') or {}).get('mapping_attempts') == attempt
                       and ((r.get('mobile') or {}).get('floor_search') or {}).get('unknown_probes') == expected)
        pose = body_transform(planned['host']) @ mount @ model.camera_pose(qs[index])
        out.append((index, float(distance[index]), pose))
    return out


def makes_candidate(pose, base, points, intrinsic, previous):
    direction = pose[:3, 2]
    if direction[2] >= -.2:
        return False, 0
    if any(np.linalg.norm(pose[:3, 3] - old[:3, 3]) < .03
           and direction @ old[:3, 2] > np.cos(np.deg2rad(10)) for old in previous):
        return False, 0
    floor = pose[:3, 3] - direction * (pose[2, 3] / direction[2])
    distance = np.linalg.norm(floor[:2] - base[:2, 3])
    if not .25 < distance < 1.2:
        return False, 0
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    uv = local[:, :2] / np.maximum(local[:, 2:3], 1e-9)
    uv = uv * [intrinsic.fx, intrinsic.fy] + [intrinsic.cx, intrinsic.cy]
    visible = ((local[:, 2] > .1) & (local[:, 2] < 2.) &
               np.all((uv >= [0, 0]) & (uv < [intrinsic.width, intrinsic.height]), axis=1))
    return bool(visible.any()), int(visible.sum())


def partial_cloud(scan, rows, arm, model):
    """Approximate the saved two object views, not the missing later floor looks."""
    collision = ScanCollision(arm, np.eye(4), reserve_tracking=True)
    for index in range(2):
        sensor = SensorObservation.load(scan / 'frames' / f'{index:03d}.npz')
        host = nearest_host(rows, sensor.ts)
        with np.load(scan / 'silhouettes' / f'{index:03d}.npz', allow_pickle=False) as raw:
            base = raw['base_world_transform'].copy()
        collision.base = base
        model.context['base_world_T'] = base
        pose = model.camera_pose(sensor.encoder_q)
        full = reconstruct_view(sensor, np.ones(sensor.depth_raw.shape, bool), pose, max_points=6000).points_before
        centers = collision._centers(sensor.encoder_q)
        kept = []
        for start in range(0, len(full), 256):
            block = full[start:start + 256]
            gaps = np.linalg.norm(block[:, None] - centers[None], axis=2) - collision._radii
            kept.append(block[np.all(gaps > .015, axis=1)])
        points = np.concatenate(kept) if kept else np.empty((0, 3))
        local = (points - np.asarray(host['go2_base_pos'])) @ body_transform(host)[:3, :3]
        self_body = ((abs(local[:, 0]) < .4) & (abs(local[:, 1]) < .27)
                     & (local[:, 2] > -.4) & (local[:, 2] < .25))
        collision.cloud.add(points[~self_body])
    with np.load(scan / 'scene' / 'target.npz', allow_pickle=False) as raw:
        collision.cloud.add(raw['observed'])
    points = collision.cloud.points()
    collision.tree = cKDTree(points) if len(points) else None
    return collision


def certify_self_box(arm, q, *, max_boxes=12000):
    """Bound all pair gaps over the clipped double-tracking joint box.

    Pair clearances are exact or conservative lower bounds. The shipped global
    pair Lipschitz constants bound changes inside each sub-box. Subdivision can
    tighten that bound without weakening the two-millimetre self margin.
    """
    q = np.asarray(q, float)
    extent = 2 * arm.uncertainty
    pending = [(np.maximum(q - extent, arm.bounds[:, 0]),
                np.minimum(q + extent, arm.bounds[:, 1]))]
    checked = leaves = 0
    minimum = float('inf')
    while pending and checked < max_boxes:
        low, high = pending.pop()
        center, half = (low + high) / 2, (high - low) / 2
        gaps = arm.pair_clearances(center, uncertainty_scale=1.)
        bounds = gaps - arm.margin_m - arm.pair_lipschitz @ half
        checked += 1
        if np.all(bounds > 0):
            leaves += 1
            minimum = min(minimum, float(bounds.min()))
            continue
        if gaps.min() <= arm.margin_m:
            return dict(status='margin_witness', checked=checked, q=center.tolist(),
                        gap_mm=float(gaps.min() * 1000))
        axis = int(np.argmax(arm.pair_lipschitz[int(bounds.argmin())] * half))
        if half[axis] < 1e-12:
            return dict(status='unresolved', checked=checked, remaining=len(pending) + 1)
        left_high, right_low = high.copy(), low.copy()
        left_high[axis] = right_low[axis] = center[axis]
        pending.extend([(low.copy(), left_high), (right_low, high.copy())])
    return dict(status='certified' if not pending else 'budget_exhausted', checked=checked,
                leaves=leaves, remaining=len(pending),
                minimum_surplus_mm=None if not np.isfinite(minimum) else minimum * 1000)


def analyze(args):
    run = args.run
    report = json.loads((run / 'full' / 'report.json').read_text())
    rows = [json.loads(line) for line in (run / 'full' / 'telemetry.jsonl').open()]
    scan = run / 'raw-scans' / report['scan']['job_id']
    data = args.data
    arm = ArmSelfCollision(data / 'models/planning/zed-mini', joint_uncertainty=UNCERTAINTY)
    model = ArmCameraModel(data / 'models/arm/default.json', data / 'calibration/cameras/zed_mini.hand_eye.json',
                           base_world_transform=np.eye(4))
    if arm.source_hashes['arm_model.json'] != model.model_digest:
        raise ValueError('camera and collision models differ')
    qs = qmc.Halton(4, scramble=True, seed=41).random(1024) * np.ptp(arm.bounds, axis=1) + arm.bounds[:, 0]
    sensor = SensorObservation.load(scan / 'frames/000.npz')
    sensor1 = SensorObservation.load(scan / 'frames/001.npz')
    with np.load(scan / 'silhouettes/000.npz', allow_pickle=False) as raw:
        mount = np.linalg.inv(body_transform(nearest_host(rows, sensor.ts))) @ raw['base_world_transform']
    with np.load(scan / 'silhouettes/001.npz', allow_pickle=False) as raw:
        reconstructed = body_transform(nearest_host(rows, sensor1.ts)) @ mount
        mount_error_mm = float(np.linalg.norm((reconstructed - raw['base_world_transform'])[:3, 3]) * 1000)
    previous = match_previous_views(rows, qs, model, mount)
    failure = next(r for r in rows if (r.get('mobile') or {}).get('mapping_attempts') == 6
                   and ((r.get('mobile') or {}).get('floor_search') or {}).get('unknown_probes') == 103)
    base = body_transform(failure['host']) @ mount
    model.context['base_world_T'] = np.eye(4)
    poses = base[None] @ np.array([model.camera_pose(q) for q in qs])
    known_xy = np.asarray(report['mobile']['map_goal']['unknown_xy_m'])
    points = np.column_stack([known_xy, np.zeros(len(known_xy))])
    selected = [(i, count) for i, pose in enumerate(poses)
                for accepted, count in [makes_candidate(pose, base, points, sensor1.intrinsics,
                                                        [view[2] for view in previous])] if accepted]
    collision = partial_cloud(scan, rows, arm, model)
    collision.base = base
    rng = np.random.default_rng(20261122)
    perturbations = np.vstack([np.array(list(itertools.product([-1., 1.], repeat=4))),
                               rng.uniform(-1., 1., size=(args.random_samples, 4))])
    starts = np.cumsum([0] + [len(arm.radii[name]) for name in arm.names])
    candidates = []
    for index, visible in selected:
        q = qs[index]
        pair_gaps = arm.pair_clearances(q, uncertainty_scale=2.)
        nominal = pair_gaps - arm._scaled_required_gap(1.)
        reserved = pair_gaps - arm._scaled_required_gap(2.)
        pair = int(reserved.argmin())
        centers = collision._centers(q)
        distances, nearby = collision.tree.query(centers)
        physical = distances - collision._radii
        env_margin = physical - collision.margin_m - 2 * collision._tracking_margin
        sphere = int(env_margin.argmin())
        link = int(np.searchsorted(starts[1:], sphere, side='right'))
        sampled_min = float('inf')
        for delta in perturbations:
            sample = np.clip(q + delta * 2 * UNCERTAINTY, arm.bounds[:, 0], arm.bounds[:, 1])
            sampled_min = min(sampled_min, float(arm.pair_clearances(sample).min()))
        candidates.append(dict(index=index, q=q.tolist(), visible_known_cells=visible,
            self_nominal_pass=bool(np.all(nominal > 0)), self_reserved_pass=bool(np.all(reserved > 0)),
            self_proxy_overlap=bool(np.any(pair_gaps <= 0)), dominant_pair=list(arm.pairs[pair]),
            dominant_pair_gap_mm=float(pair_gaps[pair] * 1000),
            dominant_pair_required_mm=float(arm._scaled_required_gap(2.)[pair] * 1000),
            self_reserved_margin_mm=float(reserved[pair] * 1000),
            sampled_min_pair_gap_mm=sampled_min * 1000,
            partial_scene_environment_margin_mm=float(env_margin[sphere] * 1000),
            partial_scene_raw_gap_mm=float(physical[sphere] * 1000),
            partial_scene_required_gap_mm=float((collision.margin_m + 2 * collision._tracking_margin[sphere]) * 1000),
            partial_scene_link=arm.names[link],
            partial_scene_nearest_point=collision.tree.data[int(nearby[sphere])].tolist()))
        if index in args.certify_index:
            candidates[-1]['self_box_certificate'] = certify_self_box(arm, q, max_boxes=args.max_boxes)
    missing = set(args.certify_index) - {item['index'] for item in candidates}
    if missing:
        raise ValueError(f'Requested indices not in reconstructed candidates: {sorted(missing)}')
    own_fail = [c for c in candidates if not c['self_reserved_pass']]
    return dict(scope='Approximate replay of 16 saved cells; not the original 75 or final collision cloud',
        recorded_candidate_count=report['mobile']['floor_search']['candidates'],
        known_unknown_cells=len(points), recorded_unknown_cells=report['mobile']['map_goal']['unknown_cells'],
        reconstructed_candidates=len(candidates), reconstructed_mount_error_mm=mount_error_mm,
        previous_catalog_matches=[dict(index=i, maximum_tracking_error=error) for i, error, _ in previous],
        partial_scene_cloud_points=len(collision.cloud.points()),
        self_reserved_failed=len(own_fail), self_nominal_failed=sum(not c['self_nominal_pass'] for c in candidates),
        self_proxy_overlapping=sum(c['self_proxy_overlap'] for c in candidates),
        dominant_pairs=dict(Counter('/'.join(c['dominant_pair']) for c in own_fail)),
        sampled_perturbations_per_candidate=len(perturbations), candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('payload/data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--random-samples', type=int, default=256)
    parser.add_argument('--max-boxes', type=int, default=12000,
                        help='maximum sub-boxes per requested self-collision certificate')
    parser.add_argument('--certify-index', type=int, action='append', default=[],
                        help='certify an inferred catalog candidate over its full double-tracking box')
    args = parser.parse_args()
    if not 0 <= args.random_samples <= 10000:
        parser.error('random-samples must be 0..10000')
    if not 1 <= args.max_boxes <= 100000:
        parser.error('max-boxes must be 1..100000')
    result = analyze(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'candidates'}, indent=2))


if __name__ == '__main__':
    main()
