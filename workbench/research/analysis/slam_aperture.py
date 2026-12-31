"""Independent +X ray check of an exported synthetic vent's mouth and wall."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from elesim_protocol.environment_artifact import EnvironmentArtifact


def _rays(path, transform, low, high):
    vertices, indices = [], []
    for line in path.read_text().splitlines():
        if line.startswith('v '):
            vertices.append([float(x) for x in line.split()[1:]])
        elif line.startswith('f '):
            indices.append([int(x.split('/')[0])-1 for x in line.split()[1:]])
    vertices = (np.asarray(vertices)-transform[:3, 3]) @ transform[:3, :3]
    tri = vertices[np.asarray(indices)]
    wall = low[0]
    step, border = .005, .08
    y, z = np.meshgrid(*(np.arange(a-border+step/2, b+border, step)
                         for a, b in zip(low[1:], high[1:])))
    xy = np.stack([y, z], axis=-1)
    inside = ((xy > low[1:]) & (xy < high[1:])).all(axis=2)
    core = ((xy > low[1:]+.02) & (xy < high[1:]-.02)).all(axis=2)
    blocked = np.zeros_like(inside)
    # Project onto YZ, solving for the true X intersection of each ray.
    for a, b, c in tri[(tri[:, :, 0].min(1) <= wall+.06) & (tri[:, :, 0].max(1) >= wall-.02)]:
        e, f = b-a, c-a
        A = np.column_stack((e[1:], f[1:]))
        if abs(np.linalg.det(A)) < 1e-12:
            continue
        uv = (xy - a[1:]) @ np.linalg.inv(A).T
        x = a[0] + uv @ np.array([e[0], f[0]])
        blocked |= ((uv >= -1e-9).all(axis=2) & (uv.sum(axis=2) <= 1+1e-9)
                    & (x >= wall-.02) & (x <= wall+.06))
    return dict(pitch_m=step, aperture_rays=int(inside.sum()), blocked=int(blocked[inside].sum()),
                core_rays=int(core.sum()), core_blocked=int(blocked[core].sum()),
                wall_rays=int((~inside).sum()), wall_hits=int(blocked[~inside].sum()))


def evaluate(root, result):
    truth = json.loads((root/'evaluation/parameters.json').read_text())
    report = json.loads((result/'report.json').read_text())
    path = result/'bundle/scene.json'
    artifact = EnvironmentArtifact.load(path)
    if (truth['case'] != 'pipe' or truth['sensors'] != report['sensor_digest']
            or artifact.revision != report['revision'] or artifact.sensor != 'lidar'):
        raise ValueError("mismatched vent and environment")
    transform = np.array(json.loads(path.read_text())['world_from_map'])
    bounds = np.asarray(truth['duct_bounds_m'])
    return dict(revision=artifact.revision, visual=_rays(artifact.visual_file, transform, *bounds),
                collision=_rays(artifact.collision_file, transform, *bounds))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'result', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summary = json.dumps(evaluate(args.root, args.result), indent=2)
    with args.output.open('x') as stream:
        stream.write(summary + '\n')
    print(summary)
