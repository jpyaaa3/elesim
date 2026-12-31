"""The research charts must keep the shipped q convention and independent CAD tests."""
import json
import shutil

import numpy as np
import pytest

from workbench.research.experiments.hug_c import source, triangle
from workbench.research.experiments.hug_diameter import geometry as g

node = pytest.mark.skipif(shutil.which('node') is None, reason='Mapper requires Node.js')


def test_lattice_has_mobile_grid_order_and_no_duplicate_points():
    grid = g.lattice()
    assert len(grid) == len({tuple(r['q_deg']) for r in grid}) == 45
    assert [r['point'] for r in grid] == list(range(1, 46))
    for vertex, index in zip(g.D100_VERTICES, (44, 8, 0)):
        assert grid[index]['q_deg'] == list(vertex)
    np.testing.assert_allclose(triangle.weights(g.D100_VERTICES, [p['q_deg'] for p in grid]),
                               [p['weights'] for p in grid], atol=1e-12)
    with pytest.raises(ValueError):
        g.lattice([[0, 0], [1, 1], [2, 2]])


@node
def test_d100_retains_every_center_and_feature_including_alternate_roots():
    groups = g.forward_many([p['q_deg'] for p in g.lattice()], 100)
    assert all(groups) and sum(map(len, groups)) == 64
    for anchor, index in zip(g.MANIFEST['anchors'], (44, 8, 0)):
        first = groups[index][0]
        for field in ('q_deg', 'xy_mm', 'root', 'feature', 'mu_min'):
            assert first[field] == anchor[field]
    rows = [r for group in groups for r in group]
    solutions = g.inverse_many([r['xy_mm'] for r in rows], 100)
    for expected, group in zip(rows, solutions, strict=True):
        row, = group
        np.testing.assert_allclose(row['q_deg'], expected['q_deg'], atol=1e-7, rtol=0)
        assert (row['feature'], row['root']) == (expected['feature'], expected['root'])
        assert 1 <= row['proximal_arc_index'] <= 5
    # The two side intersections have equal theoretical friction. Ordering
    # by floating point mu is not a certificate that centres lie on one branch.
    a, b = groups[8]
    assert a['root'] == -b['root']
    assert a['mu_min'] == pytest.approx(b['mu_min'], abs=1e-12)
    assert abs(a['terminal_s_mm'] - b['terminal_s_mm']) > 20


@node
def test_legacy_solver_agrees_on_noninteger_diameter_and_filters_invalid_queries():
    points = [[-70.5, -141.5], [-23.5, -148], [-40., -1.], [-181., -150], [1., -150]]
    groups = g.forward_many(points, 147.5)
    reference = source.evaluate(g.load_kernel(), 147.5, points)
    assert any(groups) and not any(groups[-3:])
    for expected, actual in zip(reference, groups, strict=True):
        assert (expected is None) == (not actual)
        if actual:
            assert {key: actual[0][key] for key in expected} == expected
    assert g.inverse([100, 140], 147.5) == []
    assert g.forward([-91.5, -157.5], 150) == []
    assert g.diagnose_many([[-.5, -178.5]], 100)[0]['failed_stage'] == 'preparation_clear'
    assert g.diagnose_many([[-190, -120]], 100)[0]['failed_stage'] == 'in_domain'


def test_input_checks(tmp_path):
    with pytest.raises(ValueError):
        g.inverse([np.nan, 100], 110)
    with pytest.raises(ValueError):
        g.forward([-45, -150], 0)
    with pytest.raises(ValueError):
        g.catalog(100, step=.7)
    with pytest.raises(ValueError):
        g.transported(151)
    altered = tmp_path / 'derived.js'
    altered.write_text(g.load_kernel() + '\nthrow Error();\n')
    with pytest.raises(ValueError, match='Only the preparation envelope'):
        g.load_kernel(altered)


def test_xy_coverage_counts_shared_centers_only_once_and_ignores_orientation():
    small = [[0, 0], [1, 0], [0, 1]]
    large = [[0, 0], [0, 2], [2, 0]]
    raster = dict(q_deg=np.array([[0, 0], [.1, .1], [2, 0]]),
                  xy_mm=np.array([[0., 1.], [0., 3.]]), pixel_id=np.array([0, 0, 1]),
                  area_step_mm=2.)
    result = g.area_metrics(raster, dict(d100=small, maximum=large))
    assert result['valid_mm2'] == 8 and result['extra_solutions'] == 1
    assert result['covered_mm2'] == dict(d100=4, maximum=8, d100_and_maximum=4)
    assert g.area_metrics(raster, dict(probe=small))['fraction'] == dict(probe=.5)
    assert g.overlap_area(large, small) == .5
    assert g.overlap_area(small, large) == .5
    assert g.overlap_area(g.D100_VERTICES, g.D150_VERTICES) == 0


@node
def test_side_limit_matches_the_two_centers_and_fixed_q_rate():
    q = g.D100_VERTICES[1]
    limit, b = g.side_discriminant(q)
    a, c = g.forward(q, 100)
    assert np.linalg.norm(np.subtract(a['xy_mm'], c['xy_mm'])) == pytest.approx(
        2 * np.sqrt(b * (limit - 100)), abs=1e-9)
    assert all(r['feature'] != 'side' for r in g.forward(q, limit + .01))
    assert g.side_limit()['upper_bound_mm'] < 115.068
    eps = .00001
    nearby = [next(r for r in g.forward(q, 100 + delta) if r['root'] == a['root'])['xy_mm']
              for delta in (-eps, eps)]
    speed = np.linalg.norm(np.subtract(*nearby)) / (2 * eps)
    assert speed == pytest.approx(g.side_limit()['anchor_xy_speed_mm_per_mm_at_100'][1], rel=1e-6)


@node
def test_current_envelope_frame_does_not_change_the_analytic_mapper(tmp_path):
    kernel = g.current_kernel(tmp_path)
    meta = json.loads(g._ENVELOPE.search(kernel).group(1))
    assert meta['solver_origin_offset_mm'] == g.MANIFEST['solver_origin_offset_mm']
    from workbench.research.experiments.hug_pipeline.contracts import make_case
    centers = g.forward_many(g.D100_VERTICES, 100, kernel=kernel)
    for group, anchor in zip(centers, g.MANIFEST['anchors'], strict=True):
        assert group[0]['xy_mm'] == anchor['xy_mm']
        x, y = group[0]['xy_mm']
        expected = np.array(meta['body_center_world_m'][:2]) + np.array([y, -x]) / 1000
        np.testing.assert_allclose(make_case(group[0], 100, meta['home_command'])['object_xyz_m'][:2],
                                   expected, rtol=0, atol=1e-10)


@node
def test_normalized_chart_preserves_endpoints_and_rejects_orientation_changes():
    lower = g.D100_VERTICES
    upper = [[-105.5, -129.5], [-23.5, -153.5], [-6.5, -136.5]]
    for d, desired in ((100, lower), (150, upper)):
        np.testing.assert_array_equal(g.band_vertices(d, lower, upper, 100, 150), desired)
    for d in (110, 125, 140):
        vertices = g.band_vertices(d, lower, upper, 100, 150)
        assert g.signed_area(vertices) > 100
        grid = g.grid_solutions(vertices, d)
        assert all(p['solutions'] for p in grid)
        assert len({tuple(p['q_deg']) for p in grid}) == 45
    with pytest.raises(ValueError):
        g.band_vertices(125, lower, upper[::-1], 100, 150)
    with pytest.raises(ValueError):
        g.band_vertices(99, lower, upper, 100, 150)
