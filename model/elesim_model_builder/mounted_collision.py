"""Analytic covers for the Go2 arm assembly, in link-local millimetres."""
from __future__ import annotations

import hashlib
import itertools
import math
from pathlib import Path
import xml.etree.ElementTree as ET


# The dimensions and coverage proofs below apply only to these collision meshes.
_MESH = {
    'node0': '05a412f156ed8c5261d41fa31c9e8ff36d7cc9512139c8f47ab6e81d658c669a',
    'plate': '9fea24abf554a3f5f06c2d877120d9bca5c1d0e10ca874a458d027362c6206b1',
    'housing': 'eccb75c5979f167e0d1f16ddd80d31a515bb89d05f0ed8da1c054781c4d9f559',
    'gripper_claw_left': 'b07092ed3187a12cab9bd068fdaa442b85e3671458c373a28b45e0b22ed1febb',
    'gripper_claw_right': '11401fbae8eaf572da9f33ca1626debb5c498d79119fdad7ae5196e4eced940c',
}


def _sphere(x, y, z, radius):
    # Leave one micron for OBJ precision and rounding to metre coordinates.
    return [round(v/1000, 9) for v in (x, y, z, radius+.001)]


def _grid(low, high, counts):
    step = [(b-a)/n for a, b, n in zip(low, high, counts, strict=True)]
    radius = math.hypot(*step)/2
    axes = [[a+(i+.5)*d for i in range(n)] for a, d, n in zip(low, step, counts, strict=True)]
    return [_sphere(*p, radius) for p in itertools.product(*axes)]


def _housing():
    spheres = _grid((-201, -60, .5), (0, 60, 103), (10, 5, 4))
    for y in (-46, 46):
        spheres.extend(_grid((-118, y-5.401, -6.9), (0, y+5.401, .5), (8, 1, 1)))
    # Half-cylinder along X. Each annular sector is bounded by a sphere
    # equidistant from both radial endpoints on its outer angular faces.
    half_angle = math.pi/18
    half_step = 201/22
    for mid in (15, 45):
        center = mid/math.cos(half_angle)
        radius = math.hypot(half_step, 15, center*math.sin(half_angle))
        for i, j in itertools.product(range(11), range(9)):
            theta = (2*j+1)*half_angle
            spheres.append(_sphere(-201+(2*i+1)*half_step, center*math.cos(theta),
                                   103+center*math.sin(theta), radius))
    return spheres


def mounted_collision(assembly: Path):
    """Produce a separate override. CPU guards keep their original sphere model."""
    robot = ET.parse(assembly/'arm.urdf').getroot()
    for name, expected in _MESH.items():
        collisions = robot.findall(f"link[@name='{name}']/collision")
        if len(collisions) != 1:
            return None
        mesh = collisions[0].find('geometry/mesh')
        origin = collisions[0].find('origin')
        if (mesh is None or mesh.get('scale') or origin is None
                or origin.attrib != {'xyz': '0 0 0', 'rpy': '0 0 0'}
                or hashlib.sha256((assembly/mesh.attrib['filename']).read_bytes()).hexdigest() != expected):
            return None
    left = (_grid((-25, -70, 4), (25, -15, 9), (7, 10, 1))
            + _grid((-25, -15, 0), (25, 0, 13), (7, 2, 2)))
    # Tile the full node mesh bounding box. The generic voxel grid extends
    # past its corners into the claw approach on tight Hug paths.
    node0 = _grid((0, -44, -35), (50, 44, 35), (2, 4, 3))
    return dict(plate_boxes_m=[
        [[-.550, -.100, -.050], [0., .100, 0.]],
        [[-.550, -.065, 0.], [-.400, .065, .105]],
    ], spheres_m=dict(node0=node0, housing=_housing(), gripper_claw_left=left,
                      gripper_claw_right=[[x, y, -z, r] for x, y, z, r in left]))
