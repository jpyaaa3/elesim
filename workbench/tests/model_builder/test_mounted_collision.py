"""Coverage checks for the fixed plate and rounded housing export."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from elesim_model_builder.mounted_collision import mounted_collision


ROOT = Path(__file__).resolve().parents[3]/'payload/data/models'
ASSEMBLY = ROOT/'assemblies/zed-mini'


def test_shipped_profile_matches_builder_and_covers_faces():
    profile = mounted_collision(ASSEMBLY)
    assert profile == json.loads((ROOT/'planning/zed-mini/metadata.json').read_text())['mounted_collision']
    assert {n: len(v) for n, v in profile['spheres_m'].items()} == {
        'node0': 24, 'housing': 414, 'gripper_claw_left': 98, 'gripper_claw_right': 98}
    weights = np.array([(i, j, 8-i-j) for i in range(9) for j in range(9-i)])/8
    for name in ['plate', *profile['spheres_m']]:
        mesh = 'node' if name == 'node0' else name
        lines = (ASSEMBLY/'assets'/mesh/(mesh+'_mesh.obj')).read_text().splitlines()
        pts = np.array([s.split()[1:] for s in lines if s.startswith('v ')], float)
        faces = np.array([[int(v.split('/')[0])-1 for v in s.split()[1:]] for s in lines if s.startswith('f ')])
        triangles = pts[faces]
        if name == 'plate':
            # Splitting at z=0 keeps the empty area above the rails free.
            low, high = np.asarray(profile['plate_boxes_m']).transpose(1, 0, 2)
            assert np.all(pts >= low[0]) and np.all(pts <= np.maximum(high[0], high[1]))
            upper = triangles[triangles[:, :, 2].max(axis=1) > 0]
            assert np.all(upper[:, :, :2] >= low[1, :2]) and np.all(upper <= high[1])
        else:
            rows = np.asarray(profile['spheres_m'][name])
            samples = (weights @ triangles).reshape(-1, 3)
            assert np.all((cdist(samples, rows[:, :3]) <= rows[:, 3]).any(axis=1))


def test_rounded_roof_is_covered_but_the_empty_corner_is_free():
    rows = np.array(mounted_collision(ASSEMBLY)['spheres_m']['housing'])
    angles = np.linspace(0., np.pi, 181)
    for x in np.linspace(-.201, 0., 12):
        arc = np.column_stack([np.full_like(angles, x), .06*np.cos(angles), .103+.06*np.sin(angles)])
        assert np.all((cdist(arc, rows[:, :3]) <= rows[:, 3]).any(axis=1))
    # D100 point 179, waypoint 860. Even the old right claw sphere clears.
    corner = np.array([.00382362637, .05866542679, .16470901284])
    assert np.min(np.linalg.norm(rows[:, :3]-corner, axis=1)-rows[:, 3]) > .013
