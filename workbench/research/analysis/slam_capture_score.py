"""Compare one paired Genesis capture to a replay on a second installation."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .slam_score import _stationary, _trajectory


def _load(path):
    return json.loads(path.read_text())


def score(root):
    reference = _load(root/'truth.json')
    live = _load(root/'live.json')
    capture = _load(root/'capture.json')
    primary, = root.glob('slam-*')
    if reference['session'] != primary.name or capture['session'] != primary.name:
        raise ValueError('unpaired measurement session')
    n = len(reference['seq'])
    estimate = primary/'map'
    replay = root/'local-replay'
    bake = _load(root/'bake/report.json')
    report = _load(estimate/'report.json')
    if (report != _load(replay/'report.json') or report['sensor_digest'] != bake['sensor_digest']
            or report['tracked'] != n or report['failed'] or report['mode'] != 'lidar'
            or report['frames'] != n or len(live) != n):
        raise ValueError('inconsistent trajectory or dropped observations')
    for name in ['report.json', 'estimate.npz', 'rays.npz']:
        if sha256((estimate/name).read_bytes()).hexdigest() != bake['input_sha256'][name]:
            raise ValueError('scene was built from different inputs')
    if sha256((root/'bake/bundle/scene.json').read_bytes()).hexdigest() != bake['revision']:
        raise ValueError('different scene revision')
    for i, row in enumerate(live):
        if (row['source'] != bake['source'] or row['boot'] != bake['boot'] or row['frames'] != i+1
                or row['rgb_frames'] != i+1 or row['phase'] != 'tracking' or row['dropped']):
            raise ValueError('unpaired live snapshot')
    for name in ['estimate.npz', 'rays.npz']:
        with np.load(estimate/name, allow_pickle=False) as a, np.load(replay/name, allow_pickle=False) as b:
            if set(a.files) != set(b.files):
                raise ValueError('replay archive keys changed')
            for key in a.files:
                if key != 'timings_s':
                    np.testing.assert_array_equal(a[key], b[key])
    with np.load(estimate/'estimate.npz', allow_pickle=False) as data:
        bodies, cameras = data['bodies'], data['cameras']
        raw, seq = data['uncorrected_bodies'], data['seq']
        timings, point_count = data['timings_s'], len(data['points'])
    np.testing.assert_array_equal(seq, reference['seq'])
    np.testing.assert_allclose([row['pose'][:3] for row in live], raw[:, :3, 3], atol=1e-9)
    body = np.array(reference['body'])
    optical = np.array(reference['camera'])
    gauge = body[0] @ np.linalg.inv(bodies[0])
    fixed = slice(0, reference['arm_last']+1)
    def stats(x):
        return dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(np.max(x)))
    return dict(frames=n, sensor_digest=report['sensor_digest'], revision=bake['revision'],
                source='Genesis post-step measurements, prescribed poses, no contact or gravity',
                replay_equal_except_timing=True, point_count=point_count,
                sensor_to_status_ms=None, pilot_after_pairing_ms=stats([r['latency_ms'] for r in live]),
                tracker_ms=stats(timings*1000),
                body_live=_trajectory(body, raw, gauge, seq, n),
                body=_trajectory(body, bodies, gauge, seq, n),
                camera=_trajectory(optical, cameras, gauge, seq, n, heading_axis=2),
                stationary_body=_stationary(body[fixed], bodies[fixed]),
                stationary_body_live=_stationary(body[fixed], raw[fixed]),
                wrist_excursion_m=float(np.linalg.norm(
                    cameras[fixed, :3, 3]-cameras[0, :3, 3], axis=1).max()),
                independent_colors_only=bake['heldout'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = score(args.root)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
