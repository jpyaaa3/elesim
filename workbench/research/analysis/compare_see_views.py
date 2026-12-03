"""Compare SEE and existing proposals from recorded observations; no motion/truth."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from elesim_pilot.reconstruction.scan_collision import ScanCollision
from elesim_pilot.mobile_manipulation.contracts import Settings
from elesim_pilot.robot.arm.approach import JointApproach
from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
from elesim_pilot.vision.multiview import ScanMap, ViewPlanner, transform
from elesim_pilot.vision.partial_cloud import ArmCameraModel, SensorObservation
from elesim_pilot.vision.see import SeeBackend, SeeOptions, LIBRARY
from elesim_pilot.vision.see_planner import SeeViewPlanner
from types import SimpleNamespace


def compare(scan, data, library, views=1, density=1_000_000, return_q=None):
    report = json.loads((scan/'scan.json').read_text())
    mapper = ScanMap()
    frames, poses, attempted = [], [], []
    fingerprints = {}
    collision = None
    for row in report['views'][:views]:
        index = row['view']
        sensor_path = scan/'frames'/f'{index:03d}.npz'
        sensor = SensorObservation.load(sensor_path)
        path = scan/'silhouettes'/f'{index:03d}.npz'
        fingerprints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as raw:
            points = raw['observed_camera'].copy()
            pose = raw['estimated_world_from_camera'].copy()
            base = raw['base_world_transform'].copy()
        if base.shape != (4, 4):
            raise ValueError('recorded measured arm base is required')
        if collision is None:
            model = ArmCameraModel(data/'models/arm/default.json',
                data/'calibration/cameras/zed_mini.hand_eye.json', base_world_transform=base)
            arm = ArmSelfCollision(data/'models/planning/zed-mini', joint_uncertainty=[.001,.015,.015,.015])
            collision = ScanCollision(arm, base, reserve_tracking=True)
        elif not np.allclose(base, collision.base, atol=.003):
            raise ValueError('base changed during recorded scan')
        collision.observe(SimpleNamespace(sensor=sensor), pose)
        result = mapper.add(points, pose, identity=(sensor.source_id, sensor.source_boot_id, sensor.calibration_id),
                            seq=sensor.seq)
        attempted.append(np.array(sensor.encoder_q))
        if result['accepted']:
            accepted = mapper.reference_pose@result['camera_in_reference']
            frames.append((points, accepted)); poses.append(accepted)
    if not frames:
        raise ValueError('no accepted measured frames')
    observed = transform(mapper.points(), mapper.reference_pose)
    result = dict(tracking_uncertainty=[.001,.015,.015,.015], see_density_per_m3=density, roi_height_m=Settings().scan_roi_height_m, scope='offline proposal comparison; proposed views not executed',
                  frames=len(frames), inputs=fingerprints,
                  native_sha256=hashlib.sha256(library.read_bytes()).hexdigest(), planners={})
    see_options = {'backend': SeeBackend(library=library, options=SeeOptions(density_per_m3=density)),
                   'return_q': return_q, 'fallback': return_q is not None}
    for name, cls, kwargs in [('existing', ViewPlanner, {}), ('see', SeeViewPlanner, see_options)]:
        start = time.monotonic()
        planner = cls(model, collision_checker=collision, roi_height_m=Settings().scan_roi_height_m, **kwargs)
        prepare_s = time.monotonic()-start
        if name == 'see':
            planner.set_observations(frames, sensor.intrinsics)
        start = time.monotonic()
        choice = planner.choose(observed, sensor.encoder_q, poses, attempted)
        row = dict(prepare_s=prepare_s, choose_s=time.monotonic()-start, search=planner.last_search,
                   selected=choice is not None)
        if choice is not None:
            row.update(q=choice['q'].tolist(), pose=choice['pose'].tolist(),
                       path_certificate=choice['path_certificate'],
                       nominal_outbound_s=JointApproach(sensor.encoder_q, choice['q']).duration,
                       nominal_return_s=JointApproach(choice['q'], attempted[0]).duration)
            if return_q is not None:
                home = collision.certify_segment(choice['q'], return_q)
                row['direct_home_certificate'] = home
                if home['accepted']:
                    row['direct_home_nominal_s'] = JointApproach(choice['q'], return_q).duration
            if 'return_mode' in choice:
                row.update(preferred_return_q=return_q, return_mode=choice['return_mode'],
                           preferred_return_nominal_s=choice['return_s'])
        result['planners'][name] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scan', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('payload/data'))
    parser.add_argument('--library', type=Path, default=LIBRARY)
    parser.add_argument('--density', type=int, default=1_000_000)
    parser.add_argument('--views', type=int, choices=range(1, 25), default=1)
    parser.add_argument('--home', type=Path, help='Prefer Home from this D100 policy manifest')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Exclusive creation refuses to overwrite previous diagnostic evidence.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as out:
        try:
            home = json.loads(args.home.read_text())['home'] if args.home else None
            result = compare(args.scan, args.data, args.library, args.views, args.density, return_q=home)
        except Exception as error:
            json.dump({'status': 'failed', 'error': str(error)}, out, indent=2)
            raise
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps(result['planners'], indent=2))


if __name__ == '__main__':
    main()
