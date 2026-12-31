"""Area accounting on tractable charts, with artificial root switches and holes."""
import hashlib

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import wide_area as area
from workbench.research.experiments.hug_diameter.wide_geometry import save

ALL = set(range(1, 46))


def hit(q, root=1, feature='side'):
    return dict(xy_mm=list(q), feature=feature, root=root)


def forward(q, d):
    return [[hit(row)] for row in q]


def layer():
    v = [[8., 0.], [0., 8.], [0., 0.]]
    lattice = [dict(p, solutions=[hit(p['q_deg'])]) for p in area.g.lattice(v)]
    return dict(diameter_mm=75, vertices=v, lattice=lattice)


def raster(q, step=1.):
    return dict(xy_mm=np.array(q), q_deg=np.array(q), area_step_mm=np.array(step),
                feature=np.array(['side']*len(q)), root=np.ones(len(q), int),
                pixel_id=np.arange(len(q)))


def test_64_equal_cells_and_mixed_outcomes():
    chart = layer()
    q = np.array([p['q_deg'] for p in chart['lattice']])
    vertices = q[area.CELLS-1]
    assert vertices.shape == (64, 3, 2)
    assert all(area.g.signed_area(v) == .5 for v in vertices)
    table = area._classify(chart, raster(vertices.mean(1)), forward)
    assert np.array_equal(table.owners, np.eye(64, dtype=bool))
    assert table.summary(ALL)['support_mm2'] == 64.
    assert table.summary(set())['none_mm2'] == 64.
    a = table.summary({1, 2, 10})
    assert a['support_mm2'] == 1. and a['pass_cells'] == 1
    assert a['none_mm2'] + a['mixed_mm2'] == a['unknown_mm2'] == 63.


def test_shared_edge_requires_both_triangles():
    table = area._classify(layer(), raster([[.5, .5]], .5), forward)
    assert table.summary(ALL)['support_mm2'] == .25
    assert table.summary({1, 2, 10})['mixed_mm2'] == .25
    assert table.summary({1, 2, 10, 11})['support_mm2'] == .25


@pytest.mark.parametrize('change', ['feature', 'root', 'hole'])
def test_hidden_change_inside_a_unanimous_cell(change):
    def changed(points, d):
        out = forward(points, d)
        for i, q in enumerate(points):
            if np.allclose(q, 1/3):
                out[i] = {'root': [hit(q, -1)], 'feature': [hit(q, feature='tip')], 'hole': []}[change]
        return out

    a = area._classify(layer(), raster([[.2, .3], [.7, .8]]), changed).summary(ALL)
    assert a['support_mm2'] == 1. and a['all_pass_mm2'] == 2.
    assert a['hole_mm2' if change == 'hole' else 'switch_mm2'] == 1.
    assert a['pass_cells'] == 63 and a['unsampled_cells'] == 62


def test_union_ambiguity_extra_rank_and_outside():
    data = raster([[.1, .1], [.2, .2], [.4, .4], [1.1, .1], [8., 8.]])
    data.update(xy_mm=np.array([[2., 1.], [2., 2.], [1.1, .1], [8., 8.]]),
                pixel_id=np.array([0, 0, 1, 2, 3]), root=np.array([1, 1, -1, 1, 1]))

    def multi(points, d):
        out = forward(points, d)
        for i, q in enumerate(points):
            if tuple(q) in ((.1, .1), (.2, .2)):
                out[i] = [hit([2., 1.])]
            elif tuple(q) == (.4, .4):
                out[i].append(hit([2., 2.], -1))
        return out

    a = area._classify(layer(), data, multi).summary(ALL)
    assert a['geo_mm2'] == 4. and a['chart_mm2'] == 3. and a['outside_mm2'] == 1.
    assert a['ambiguous_mm2'] == a['extra_mm2'] == 1.
    assert a['rank0_mm2'] == a['support_mm2'] == 1.
    with pytest.raises(ValueError, match='round-trip'):
        area._classify(layer(), data, forward)


def test_finest_available_and_no_stale_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(area.g, 'load_kernel', lambda path: 'fixture')
    monkeypatch.setattr(area.g, 'forward_many', lambda q, d, kernel: forward(q, d))
    folder = tmp_path/'geometry'
    folder.mkdir()
    lattice = folder/'lattice-75.json'
    save(lattice, layer())
    for step in (1., .5):
        out = folder if step == 1 else folder/'xy-0.5mm'
        out.mkdir(exist_ok=True)
        path = out/'d75-xy.npz'
        np.savez(path, **raster([[.1, .1]], step))
        save(path.with_suffix('.json'), dict(
            diameter_mm=75, step_mm=step, valid_mm2=step**2, covered_mm2=dict(study=step**2),
            lattice_sha256=area.digest(lattice), raster_sha256=area.digest(path),
            kernel_sha256=hashlib.sha256(b'fixture').hexdigest()))
    assert area.estimate(tmp_path, 75, ALL)['support_mm2'] == .25
    assert area.estimate(tmp_path, 75, set())['support_mm2'] == 0.
    assert area.estimate(tmp_path, 75, ALL, step_mm=1)['support_mm2'] == 1.
    assert area.estimate(tmp_path, 75.5, ALL) is None
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='provenance'):
        area.estimate(tmp_path, 75, ALL)


@pytest.mark.parametrize('invalid', [{0}, {46}, {True}, {1.25}, [1, 3]])
def test_nominal_ids(tmp_path, invalid):
    with pytest.raises(ValueError):
        area.estimate(tmp_path, 75, invalid)
