"""Synthetic D150 movement tests without physical replay or target outcomes."""
import shutil

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import extension_transfer as ext


V150 = [[-98.5, -133.5], [-44.5, -147.5], [-23.5, -137.5]]
V200 = [[-70.5, -116.5], [-36.5, -134.5], [-13.5, -135.5]]
EVENTS = [0, 716, 735, 794, 1024, 2000]


def _source(q):
    t = np.arange(2001)
    angle = np.array([[-170., 170.], [10., 0.], q, [-71., -155.]])
    bends = [np.deg2rad(np.interp(t, [0, 400, 700, 810], axis)) / 5 for axis in angle.T]
    return ext.validate(np.column_stack([np.interp(t, [0, 500], [-.12, 0.]),
                                         np.deg2rad(np.interp(t, [0, 600, 730, 1000], [0, -90, -90, 0])),
                                         *bends]))


def test_morph_preserves_early_motion_roll_linear_and_closure_residual():
    q, target, lift = V150[0], V200[0], [-40., -142.]
    path = _source(q)
    ticks = ext.landmarks(path, q, EVENTS)
    assert ticks[:2] == (400, 700) and 805 <= ticks[2] <= 810
    path[700, 2] += .0001
    result = ext.correct(path, ticks, q, target, lift)
    np.testing.assert_array_equal(result[:401], path[:401])
    np.testing.assert_array_equal(result[:, :2], path[:, :2])
    np.testing.assert_allclose(np.rad2deg(result[700, 2:] - path[700, 2:]) * 5, np.subtract(target, q))
    np.testing.assert_allclose(np.rad2deg(result[-1, 2:]) * 5, lift)
    with pytest.raises(ValueError, match='slew'):
        ext.correct(path, (400, 401, 810), q, target, lift)
    with pytest.raises(ValueError, match='intervals'):
        ext.correct(path, (400, 350, 800), q, target, lift)
    with pytest.raises(ValueError, match='ordered'):
        ext.landmarks(path, q, [0, 700, 600, 800, 900, 2000])
    with pytest.raises(ValueError, match='posture'):
        ext.landmarks(path, q, [0, 716, 728, 730, 731, 2000])


@pytest.mark.skipif(shutil.which('node') is None, reason='Mapper requires Node.js')
def test_same_28_points_baseline_and_15_analytical_controls():
    kernel = ext.g.load_kernel()
    bank = dict(vertices=V150, paths=np.stack([_source(q) for q in V150]), events=EVENTS)
    grid = ext.g.lattice(V200, divisions=6)
    groups = ext.g.forward_many([p['q_deg'] for p in grid], 200, kernel=kernel)
    for point, hits in zip(grid, groups, strict=True):
        point['solutions'] = hits
    methods = ext._settings(200, kernel)
    assert len(methods) == 16 and methods['d150'] is None
    for cfg in methods.values():
        if cfg:
            assert cfg['q4_band_deg'][0] - cfg['lift_deg'][1] == pytest.approx(cfg['preload_deg'])

    def camera(prefix, centers, diameter):
        assert len(prefix) == 401 and diameter == 200
        return [dict(camera_gap_mm=-.1, camera_tick=112) for _ in centers]

    rows, cmds = ext._batch(grid, 200, bank, methods, camera)
    assert len(rows) == len(cmds) == 448
    for row in rows:
        point = grid[row['point'] - 1]
        assert row['split'] == 'development' and row['camera_gap_mm'] < 0
        assert row['xy_mm'] == point['solutions'][row['rank']]['xy_mm']
        reference = np.tensordot(point['weights'], bank['paths'], axes=1)
        command = cmds[row['lane']]
        np.testing.assert_array_equal(command[:, :2], reference[:, :2])
        if row['method'] == 'd150':
            np.testing.assert_array_equal(command, reference)
        else:
            np.testing.assert_allclose(np.rad2deg(command[700, 2:]) * 5, point['q_deg'])
    grid[0]['solutions'] *= 2
    with pytest.raises(ValueError, match='Too many'):
        ext._batch(grid, 200, bank, methods, camera)


def test_camera_diagnostic_and_missing_contact_exclusion():
    path = _source(V150[1])
    probe = ext._camera_probe()
    first, second = probe(path[:24], [[-160., 200.], [-160., 300.]], 200.)
    assert first['camera_tick'] in (0, 8, 16) and np.isfinite(second['camera_gap_mm'])
    bank = dict(vertices=V150, paths=np.stack([_source(q) for q in V150]), events=EVENTS)
    point = dict(ext.g.lattice(V200, divisions=6)[0], solutions=[])
    rows, commands = ext._batch([point], 200, bank, {'d150': None}, probe)
    assert rows[0]['unsupported'] == 'no_contact_solution' and not commands
    with pytest.raises(ValueError, match='development'):
        ext._settings(210, '')
