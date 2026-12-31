"""Wide charts, analytic contact roots and independent rolling clearances."""
import json
import shutil

import numpy as np
import pytest

from workbench.research.analysis.rebuild_mapper_collision import preparation_envelope
from workbench.research.experiments.hug_diameter import geometry as g
from workbench.research.experiments.hug_diameter import wide_geo_check as check
from workbench.research.experiments.hug_diameter import wide_geo_contacts as contacts
from workbench.research.experiments.hug_diameter import wide_geo_map as maps
from workbench.research.experiments.hug_diameter import wide_geometry as charts


@pytest.fixture(scope='module')
def chart(tmp_path_factory):
    if shutil.which('node') is None:
        pytest.skip('Mapper requires Node.js')
    root = tmp_path_factory.mktemp('reference')
    path = root / 'geometry/kernel.js'
    path.parent.mkdir()
    prep = json.dumps(preparation_envelope(node0_frame=True), separators=(',', ':'))
    path.write_text(g._ENVELOPE.sub(lambda _: 'const PREPARATION_COLLISION=' + prep + ';', g.load_kernel()))
    knots = {100: g.D100_VERTICES, 150: [[-98.5, -133.5], [-44.5, -147.5], [-23.5, -137.5]],
             200: [[-70.5, -116.5], [-36.5, -134.5], [-13.5, -135.5]]}
    for folder, ends in [('chart-tight', (100, 150)), ('chart-extended', (150, 200))]:
        (root / folder).mkdir()
        anchors = [dict(diameter_mm=d, vertices=knots[d]) for d in ends]
        charts.save(root / folder / 'summary.json', dict(kernel_sha256=charts.digest(path), anchors=anchors))
    return charts.Chart(root)


def test_no_extrapolation_and_anchor_identity(chart):
    for d, v in chart.anchors.items():
        assert v == chart.vertices(d)
    for d in [49.99, 250.01, np.nan, np.inf]:
        with pytest.raises(ValueError):
            chart.vertices(d)
    for d, a, b in [(117.5, 100, 150), (179., 150, 200)]:
        assert chart.vertices(d) == g.band_vertices(d, chart.anchors[a], chart.anchors[b],
                                                   a, b, kernel=chart.kernel)


@pytest.mark.parametrize('d', [50, 62.5, 83, 94.5, 205, 242.5, 250])
def test_wide_grid_and_normals(chart, d):
    layer = chart.lattice(d)
    assert g.signed_area(layer['vertices']) > 0
    assert len(layer['lattice']) == 45 and all(p['solutions'] for p in layer['lattice'])
    rows = [r for item in layer['lattice'] for r in item['solutions']]
    pt, normal, *_ = contacts.contact_pair(rows, d)
    centre = np.asarray([r['xy_mm'] for r in rows])
    np.testing.assert_allclose(pt + normal * d / 2, np.repeat(centre[:, None], 2, axis=1))
    dot = np.sum(normal[:, 0] * normal[:, 1], axis=1)
    np.testing.assert_allclose(np.sqrt((1 + dot) / (1 - dot)), [r['mu_min'] for r in rows], atol=1e-8)
    if d == 50:
        assert {r['feature'] for r in rows} == {'side', 'tip'}


def test_discrete_urdf_vs_scalar_fk_and_contact_gap(chart):
    transport = contacts.Transport(chart.kernel)
    for d in [50, 75, 150, 250]:
        rows = [p['solutions'][0] for p in chart.lattice(d)['lattice'][::11]]
        gaps = transport.evaluate(rows, d)
        assert (gaps['roll_gap_bound_mm'] > 0).all()
        assert (gaps['home_gap_mm'] > 1.).all()
        for i, r in enumerate(rows):
            x, y = r['xy_mm']
            fk = transport.robot.arm(r['q_deg'], np.array([y - 103.5, -x]), d / 2)
            assert abs(fk['proximal_mm'] - gaps['proximal_gap_mm'][i]) < 1e-5
            assert abs(fk['camera_mm'] - gaps['camera_gap_mm'][i]) < 1e-5
            assert abs(fk['distal_mm'] - min(gaps[k][i] for k in
                                             ('distal_nodes_gap_mm', 'gripper_gap_mm'))) < 1e-5
        if d == 250:
            assert (gaps['proximal_gap_mm'] > .1).all()


def test_outward_support_direction():
    p = np.array([[[0., 0.], [1., 0.], [0., 1.]]])
    q = p + [.75, .75]
    assert contacts._sat_lower_bound(p, q)[0] == pytest.approx(.5 / np.sqrt(2))
    assert contacts._sat_lower_bound(p, p)[0] < 0


def test_seed_independent_near_tangent_and_tip(chart):
    centre = np.array([[-106.5, 250.5]])
    [(key, q)] = list(check.polynomial_hits(centre, 100, chart.kernel))
    assert key[1:] == ('side', -1)
    np.testing.assert_allclose(q, [-28.9218522321, -169.7189212873], atol=1e-7)
    assert not g.triangle.contains(g.D100_VERTICES, np.array([q]))[0]
    tip = next(t for p in chart.lattice(50)['lattice'] for t in p['solutions'] if t['feature'] == 'tip')
    xy = np.array([tip['xy_mm']])
    hits = list(check.polynomial_hits(xy, 50, chart.kernel))
    assert any(k[1:] == ('tip', -1) and np.allclose(q, tip['q_deg']) for k, q in hits)


def test_inverse_ambiguity_and_evidence_conflicts(tmp_path):
    v = [[-8., -8.], [-4., -8.], [-8., -4.]]
    raster = dict(xy_mm=np.array([[0., 0.], [1., 1.]]), pixel_id=np.array([0, 0, 1]),
                  q_deg=np.array([[-7., -7.], [-7., -6.], [-6., -7.]]), area_step_mm=.5)
    out = maps.coverage(raster, v)
    assert out['covered_mm2']['study'] == out['valid_mm2'] == .5
    assert out['unique_in_chart_mm2'] == .25 and out['ambiguous_in_chart'] == 1
    path = tmp_path / 'one.npz'
    maps.write_arrays(path, **raster)
    maps.write_arrays(path, **raster)
    with pytest.raises(ValueError, match='Conflicting'):
        maps.write_arrays(path, xy_mm=np.zeros((2, 2)))
