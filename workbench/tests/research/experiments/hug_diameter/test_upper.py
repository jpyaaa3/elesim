"""CPU geometry and control contracts for the D100 analytical development family."""
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import upper


VERTICES = [[-70.5, -116.5], [-36.5, -134.5], [-13.5, -135.5]]
node = pytest.mark.skipif(shutil.which('node') is None, reason='Mapper requires Node.js')


@node
def test_middle_anchor_unfolding_clears_camera_in_commanded_fk():
    from workbench.research.analysis.rebuild_mapper_collision import collision_parts
    from workbench.research.experiments.hug_interpolation.configure import BUNDLE, fk
    from workbench.research.experiments.hug_diameter.physics import projected_gap

    root = ET.parse(BUNDLE / 'robot.urdf').getroot()
    camera, = [part for part in collision_parts(root, BUNDLE) if part['name'] == 'camera']
    xy = np.array(upper.g.forward(VERTICES[1], 200)[0]['xy_mm'])[None]
    origin = fk(root, 'node0')[0, 3] - .1445

    def gap(command):
        pose = dict(j_plate_housing=command[0], j_housing_wedge=command[1], j_wedge_node0=command[2])
        pose.update({f'j_node{i}_node{i+1}': command[2 if i < 4 else 3] for i in range(9)})
        t = fk(root, 'camera', pose)
        vertices = camera['vertices'] @ t[:3, :3].T + t[:3, 3]
        points = np.column_stack((-vertices[:, 1], vertices[:, 0] - origin)) * 1000
        return projected_gap(xy, points, 100.)[0]

    path = upper.d100()[1]
    safe = upper.approach(path)
    ticks = range(40, 111, 2)
    assert min(gap(path[t]) for t in ticks) < -3.
    assert min(gap(safe[t]) for t in ticks) > 3.
    np.testing.assert_array_equal(safe[:, [0, 2, 3]], path[:, [0, 2, 3]])
    np.testing.assert_array_equal(safe[220:], path[220:])
    assert np.all(safe[:180, 1] >= 0)


@node
def test_paired_family_preserves_approach_budget_and_d100_sources():
    from workbench.research.experiments.hug_diameter import transfer

    kernel = upper.g.load_kernel()
    source = upper.d100()
    methods = upper.family(200, kernel, source)
    assert len(methods) == 16
    shallow = methods['upper-50-65']
    np.testing.assert_allclose([shallow['q3_floor_deg'], shallow['q4_floor_deg']],
                               transfer.limits(200, .5, .65, kernel), rtol=0, atol=1e-12)
    for cfg in methods.values():
        lo, hi = cfg['q4_interval_deg']
        assert -180 <= cfg['q4_floor_deg'] <= lo < hi < 0
        assert cfg['q4_floor_deg'] == pytest.approx(lo - cfg['preload_fraction'] * cfg['reference_preload_deg'])
    grid = upper.g.lattice(VERTICES, divisions=6)
    hits = upper.g.forward_many([p['q_deg'] for p in grid], 200, kernel=kernel)
    for point, solutions in zip(grid, hits, strict=True):
        point['solutions'] = solutions
    rows, commands = upper._batch(grid, 200, methods, source)
    assert len(commands) == len(rows) == 448
    for row in rows:
        assert row['split'] == 'development' and row['rank'] == 0
        assert row['xy_mm'] == hits[row['point'] - 1][0]['xy_mm']
        path = commands[row['lane']]
        nominal = np.tensordot(row['weights'], source, axes=1)
        np.testing.assert_array_equal(path[:, 0], nominal[:, 0])
        np.testing.assert_array_equal(path[220:, 1], nominal[220:, 1])
        upper.validate(path)
    np.testing.assert_array_equal(source, upper.d100())
    grid[0]['solutions'] *= 4
    with pytest.raises(ValueError, match='budget'):
        upper._batch(grid, 200, methods, source)


def test_no_silent_extrapolation_or_missing_support(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='development'):
        upper.prepare(tmp_path, tmp_path, tmp_path, [201])
    with pytest.raises(ValueError, match='development'):
        upper.prepare(tmp_path, tmp_path, tmp_path, [185, 185])

    def no_support(q, d, kernel):
        if d == 100.:
            return np.array([-165.]), np.array([-160.])
        raise ValueError('disconnected')

    monkeypatch.setattr(upper.g, '_bands', no_support)
    source = upper.d100()
    settings = upper.family(185, '', source)
    point = dict(upper.g.lattice(VERTICES, divisions=6)[0], solutions=[dict(xy_mm=[-142., 183.])])
    rows, commands = upper._batch([point], 185, settings, source)
    assert not commands and len(rows) == 16
    assert all('lane' not in r and r['unsupported'] == 'disconnected' for r in rows)
