"""Local checks for D200 geometry and binding to the physical candidate screen."""
import json
import shutil

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import extension as ext


LOWER = np.array([[-98.5, -133.5], [-44.5, -147.5], [-23.5, -137.5]])
UPPER = np.array([[-70.5, -116.5], [-36.5, -134.5], [-13.5, -135.5]])


@pytest.mark.skipif(shutil.which('node') is None, reason='Mapper requires Node.js')
def test_midpoint_chart_and_all_roots():
    kernel = ext.g.load_kernel()
    v = ext.g.band_vertices(175, LOWER, UPPER, 150, 200, kernel=kernel)
    grid = ext.g.grid_solutions(v, 175, kernel=kernel)
    result = ext._describe(grid, v, 175, kernel)
    assert result['inversion']['recovered'] == result['roots'] == result['valid'] == 45
    assert result['branches'] == {'side:-1': 45}
    assert result['rank0_xy_orientation'] == {'positive': 64}
    assert result['min_preparation_margin_mm'] > 0.
    linear = ext.g.grid_solutions((LOWER + UPPER) / 2, 175, kernel=kernel)
    assert [p['point'] for p in linear if not p['solutions']] == [45]
    assert ext._mesh(linear) == dict(positive=63, missing=1)


def test_two_roots_one_q_cell_one_xy_pixel(tmp_path):
    directory = tmp_path / 'geometry'
    directory.mkdir()
    triangle = [[-5.5, -4.5], [-3.5, -4.5], [-5.5, -2.5]]
    cells = [[-5.5, -4.5], [-5.5, -4.5]]
    np.savez(directory / 'd175-xy.npz', area_step_mm=1., xy_mm=[[-120., 120.]],
             q_deg=cells, pixel_id=[0, 0])
    ext.g._write(directory / 'd175.json', dict(xy=dict(valid_mm2=1.), rows=[dict(q_deg=q) for q in cells]))
    inputs = dict(diameters=[175], xy_step_mm=1.)
    xy, q = ext._area(tmp_path, tmp_path, inputs, '', 175, dict(study=triangle))
    assert xy['covered_mm2']['study'] == 1.
    assert xy['extra_solutions'] == 1
    assert q['study'] == dict(inside=6, valid=1, unsupported=5)


def test_endpoints_require_matching_screen_and_every_restored_tick(tmp_path, monkeypatch):
    catalog = tmp_path / 'results/catalog200/stages/catalog-screen/attempt-001'
    probe = tmp_path / 'results/probe200'
    catalog.mkdir(parents=True)
    probe.mkdir(parents=True)
    inputs = dict(kernel_sha256='K', preparation=dict(model_sha256='M'), mu_max=.4, q_step_deg=1.)
    ready = [dict(q_deg=v, xy_mm=[-150., 180.], feature='side', root=-1, mu_min=.25,
                  preparation_margin_mm=.132, preparation_gap_mm=1.173,
                  static_ready=True, wrap_good_ticks=71) for v in UPPER.tolist()]
    screen = dict(diameter_mm=200, results=ready, criterion='same',
                  source=dict(kernel_sha256='K'), simulation_context=dict(model_sha256='M'),
                  mu_max=.4, step_deg=1.)
    ext.g._write(catalog / 'report.json', screen)
    rows = [dict(r, restored=[dict(admitted=True, fault=False, wrong=False) for _ in range(21)])
            for r in ready]
    path = probe / 'probe.json'
    data = dict(diameter_mm=200, margin_mm=0., good_ticks=20, rows=rows)
    ext.g._write(path, data)
    monkeypatch.setattr(ext.g, 'forward_many', lambda *args, **kwargs: [[r] for r in ready])
    result = ext._admission(tmp_path, inputs, 200, UPPER, '')
    assert result['passed_reset'] == 3 and result['extra_preference_8mm_85ticks'] == 0
    rows[0]['restored'][-1]['admitted'] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Unverified'):
        ext._admission(tmp_path, inputs, 200, UPPER, '')
    rows[0]['root'] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='screened'):
        ext._admission(tmp_path, inputs, 200, UPPER, '')


def test_existing_lattice_cannot_bypass_geometry_recheck(tmp_path, monkeypatch):
    monkeypatch.setattr(ext, '_context', lambda root: ({}, '', {150: LOWER, 200: UPPER}))
    monkeypatch.setattr(ext, '_admission', lambda *args: dict(criterion='same'))
    path = tmp_path / 'lattice-175.json'
    ext.g._write(path, dict(diameter_mm=150))
    monkeypatch.setattr(ext, '_grids', lambda *args: [(150, path, dict(diameter_mm=175))])
    with pytest.raises(ValueError, match='Changed lattice'):
        ext.generate(tmp_path, tmp_path, audit_existing=True)
    assert not (tmp_path / 'summary.json').exists()
    assert ext._read(path) == dict(diameter_mm=150)
