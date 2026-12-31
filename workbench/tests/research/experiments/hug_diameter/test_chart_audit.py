"""The chart audit accepts explicit correspondence and never reads physical outcomes."""
import json
import shutil

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import chart_audit as audit
from workbench.research.experiments.hug_diameter import geometry as g


node = pytest.mark.skipif(shutil.which('node') is None, reason='Mapper requires Node.js')
UPPER = [[-98.5, -133.5], [-37.5, -148.5], [-12.5, -136.5]]


@node
def test_accepts_explicit_pairs_and_checks_locked_feature(tmp_path):
    path = tmp_path / 'input.json'
    kernel = g.load_kernel()
    path.write_text(json.dumps(UPPER))
    assert audit.read_vertices(path, kernel) == UPPER
    poses = [hits[0] for hits in g.forward_many(UPPER, 150, kernel=kernel)]
    path.write_text(json.dumps(poses))
    assert audit.read_vertices(path, kernel) == UPPER
    poses[1]['root'] *= -1
    path.write_text(json.dumps(poses))
    with pytest.raises(ValueError, match='root mismatch'):
        audit.read_vertices(path, kernel)
    path.write_text(json.dumps(UPPER[::-1]))
    with pytest.raises(ValueError, match='orientation'):
        audit.read_vertices(path, kernel)


@node
def test_round_trip_checks_additional_solutions_and_reports_lost_roots(monkeypatch):
    kernel = g.load_kernel()
    grid = g.grid_solutions(g.D100_VERTICES, 100, kernel=kernel)
    result = audit._round_trip(grid, g.D100_VERTICES, 100, kernel)
    assert result['recovered'] == result['total'] == 64
    assert result['max_q_error_deg'] < 1e-7
    monkeypatch.setattr(g, 'inverse_many', lambda xy, d, **kw: [[] for _ in xy])
    lost = audit._round_trip(grid, g.D100_VERTICES, 100, kernel)
    assert lost['recovered'] == 0 and len(lost['failures']) == 64
    assert lost['failures'][0]['reason'] == 'missing_root'


def test_extra_areas_are_isolated_and_have_no_double_counts(tmp_path, monkeypatch):
    target = tmp_path / 'new'
    target.mkdir()
    source = tmp_path / 'geometry'
    source.mkdir()
    raster = dict(area_step_mm=1., xy_mm=np.array([[-130.5, 219.5]]),
                  q_deg=np.array(UPPER[:2]), pixel_id=np.array([0, 0]))
    monkeypatch.setattr(g, 'catalog', lambda *args, **kw: dict(rows=[]))
    monkeypatch.setattr(g, 'xy_raster', lambda *args, **kw: raster)
    inputs = dict(diameters=[100, 150], q_step_deg=1., xy_step_mm=1.)
    result = audit._coverage(source, target, 107.5, UPPER, '', inputs)
    assert not list(source.iterdir())
    assert result['covered_mm2']['study'] == result['valid_mm2'] == 1.
    assert result['extra_solutions'] == 1
    assert (target / 'extra/d107.5-xy.npz').is_file()
    saved = json.loads((target / 'extra/d107.5.json').read_text())
    assert saved['triangles']['study'] == UPPER
    with pytest.raises(FileExistsError):
        audit.audit(source, tmp_path / 'absent.json', target)
