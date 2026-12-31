"""Exact rank-zero joins, sequential radii and signed-error chart publication."""
import json
import math
from xml.etree import ElementTree

import pytest

from workbench.research.experiments.hug_diameter import wide_figures as f


def row(*, mode='fixed', point=1, actual=100, dd=0, angle=0, radius=0, result='pass'):
    dx, dy = radius*math.cos(math.radians(angle)), radius*math.sin(math.radians(angle))
    x, y = -120.+point, 210.
    ok = result != 'fail'
    return dict(method='wide', split='tolerance' if dd or radius else 'nominal',
                free=mode != 'fixed', planted=mode == 'guarded', rank=0, point=point,
                diameter_mm=actual, estimated_diameter_mm=actual-dd,
                measured_xy_mm=[x, y], xy_mm=[x+dx, y+dy], dx=dx, dy=dy, dD=dd,
                radius=radius, direction=angle, commands_sha256='a'*64,
                success=ok, reason='success' if ok else 'timeout', accepted=ok and result != 'stop',
                would_abort=result == 'stop', initial_overlap=result == 'overlap',
                initial_gap_mm=-1 if result == 'overlap' else 1, capture=result == 'pass')


def test_admission_needs_both_exact_conditions():
    study = f.Study([row(), row(mode='guarded', result='stop'), row(point=2), row(mode='off'),
                     dict(row(), method='control'), dict(row(), rank=1), dict(row(), split='blind')])
    assert study.status('fixed', 100, 1) == 'pass'
    assert study.status('guarded', 100, 1) == 'stop'
    assert study.status('admitted', 100, 1) == 'stop'
    assert study.status('admitted', 100, 2) == 'missing'
    assert study.status('fixed', 105, 1) == 'missing'


def test_reach_stops_at_first_failure_and_ignores_later_recovery():
    rows = [row(mode=m, radius=r, result='overlap' if m=='guarded' and r==5 else 'pass')
            for r in (0, *f.RADII) for m in ('fixed', 'guarded')]
    study = f.Study(rows)
    assert study.reach('fixed', 100, 1, 0) == 20
    assert study.reach('guarded', 100, 1, 0) == 2
    assert study.reach('admitted', 100, 1, 0) == 2
    assert study.status('admitted', 100, 1, 0, 5, 0) == 'overlap'
    assert study.status('admitted', 100, 1, 0, 10, 0) == 'pass'
    assert study.reach('fixed', 100, 1, 90) == 'missing'
    # Missing 2 mm has no assumed result even when the 5 mm outcome is known.
    partial = f.Study([r for r in rows if r['radius'] != 2])
    assert partial.reach('admitted', 100, 1, 0) == 'missing'


def test_missing_and_failure_differ_from_zero():
    rows = [row(), row(radius=1, result='fail'), row(point=9, result='fail'),
            dict(row(point=21), success=None, reason='unsupported', capture=None)]
    study = f.Study(rows)
    assert study.reach('fixed', 100, 1, 0) == 0
    assert study.reach('fixed', 100, 9, 0) == 'fail'
    assert study.reach('fixed', 100, 21, 0) == 'missing'


def test_signed_estimate_and_combined_probe_require_all_eight_directions():
    rows = [row(actual=100, dd=2), row(actual=100, dd=-2, result='fail')]
    rows += [row(dd=2, radius=2, angle=a, result='fail' if a==225 else 'pass') for a in f.DIRECTIONS]
    study = f.Study(rows)
    assert study.status('fixed', 98, 1, 2) == 'pass'
    assert study.status('fixed', 102, 1, -2) == 'fail'
    assert study.status('fixed', 48, 1, 2) == 'outside'
    assert study.combined('fixed', 98, 1, 2) == 7
    assert study.combined('admitted', 98, 1, 2) == 'missing'
    assert f.Study(rows[:-1]).combined('fixed', 98, 1, 2) == 'missing'


@pytest.mark.parametrize('other', [row(), dict(row(mode='guarded'), commands_sha256='b'*64),
                                   dict(row(radius=2), measured_xy_mm=[-110., 210.], xy_mm=[-108., 210.]),
                                   dict(row(radius=1), dx=-1), dict(row(dd=2), dD=-2),
                                   dict(row(dd=2), capture=False), row(radius=3), row(dd=2, radius=1)])
def test_reject_duplicate_contradictory_or_changed_commands(other):
    with pytest.raises(ValueError):
        f.Study([row(), other])


def test_publish_svg_cells_without_touching_source(tmp_path):
    source = tmp_path/'input.json'
    original = json.dumps([row(), row(mode='guarded'), row(radius=1), row(radius=2, result='fail')])
    source.write_text(original)
    paths = f.generate(tmp_path, measurements=source)
    assert len(paths) == 9
    for path in paths:
        tree = ElementTree.parse(path)
        xml = path.read_text()
        assert '<script' not in xml and 'href=' not in xml
        kind = path.name.split('-')[0]
        rects = [node for node in tree.iter() if node.tag.endswith('rect') and float(node.get('y')) > 214]
        assert len(rects) == 41 * {'nominal': 45, 'xy': 32, 'diameter': 28}[kind]
        assert '미측정' in xml
    text = (tmp_path/'figures'/'nominal-admitted.svg').read_text()
    assert '>1/1<' in text
    assert source.read_text() == original
    assert f.generate(tmp_path, measurements=source) == paths
    paths[0].write_text('existing result')
    with pytest.raises(FileExistsError):
        f.generate(tmp_path, measurements=source)
    assert paths[0].read_text() == 'existing result'
