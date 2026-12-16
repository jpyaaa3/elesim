"""Plate face shading and the two open housing slides, in millimetres."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest


ASSEMBLIES = Path(__file__).resolve().parents[3] / 'payload/data/models/assemblies'


@pytest.mark.parametrize('profile', ['zed-mini', 'd435'])
def test_plate_flat_front_and_open_rails(profile):
    model = ASSEMBLIES / profile
    lines = (model / 'assets/plate/plate_mesh.obj').read_text().splitlines()
    vertices = np.array([line.split()[1:] for line in lines if line.startswith('v ')], float) * 1000
    faces = np.array([line.split()[1:] for line in lines if line.startswith('f ')], int) - 1
    # Renderers weld coincident vertices before averaging adjacent face normals.
    points, indices = np.unique(vertices, axis=0, return_inverse=True)
    faces = indices.reshape(-1)[faces]
    front = np.all(points[faces, 0] == 0, axis=1)
    a, b, c = points[faces[front]].transpose(1, 0, 2)
    area = np.cross(b-a, c-a)[:, 0] / 2
    assert np.all(area > 0)
    assert area.sum() == pytest.approx(5354.749, abs=.001)
    shared = np.isin(faces[front], faces[~front]).any(axis=1)
    assert area[shared].sum() < .025 * area.sum()

    # The housing tongue spans 118 mm and the carriage retracts another 130 mm.
    joint = ET.parse(model / 'robot.urdf').find(".//joint[@name='j_plate_housing']")
    assert [float(joint.find('limit').get(k)) for k in ('lower', 'upper')] == [-.13, 0.]
    walls = points[faces[~front]]
    for side in (-1, 1):
        groove = walls[(walls[:, :, 1] * side > 39).all(axis=1)
                       & (walls[:, :, 1] * side < 53).all(axis=1)
                       & (walls[:, :, 2].min(axis=1) < 0)]
        np.testing.assert_allclose(np.ptp(groove[:, :, 0]), 298.5)
        rim = groove[groove[:, :, 0] == 0]
        assert len(np.unique(rim, axis=0)) == 12
        np.testing.assert_allclose(np.ptp(rim, axis=0), [0., 12.4, 7.5], atol=1e-5)
