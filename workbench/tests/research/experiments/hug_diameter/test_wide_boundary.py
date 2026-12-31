"""One path used at many distinct centres must preserve each paired verdict."""
from collections import defaultdict

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import wide_design as design
from workbench.research.experiments.hug_diameter import wide_library as library
from workbench.research.experiments.hug_diameter import wide_measurements as measures
from workbench.research.experiments.hug_diameter import wide_protocol as protocol
from workbench.research.experiments.hug_diameter import wide_publish as publish
from workbench.research.experiments.hug_diameter import wide_stats as stats


D, KEY = 123, 'zboundary-123'


class ConstantPath:
    def lattice(self, d):
        return [dict(point=i, q_deg=[-50.,-140.+i/8], weights=[.2,.3,.5], solutions=[
            dict(xy_mm=[-80.,160.+i/4], feature='side', root=1)]) for i in range(1,46)]

    def methods(self, d, contact, weights, choice, *, controls=False):
        path = np.zeros((2001, 4))
        return {choice:path, 'phase':path} if controls else {choice:path}

    def invert(self, d, points):
        by_xy = {tuple(p['solutions'][0]['xy_mm']):p for p in self.lattice(d)}
        for xy in points:
            row = by_xy[tuple(xy)]
            contact = dict(row['solutions'][0], q_deg=row['q_deg'])
            yield [contact], [(contact, row['weights'])]


def outcomes(root, key):
    planted = key.startswith('free-')
    for row in protocol.read(root/'in'/f"{key.removeprefix('free-')}.json")['rows']:
        ok = row['point'] != (2 if planted else 1)
        yield row, defaultdict(lambda:None, reason='success' if ok else 'timeout', success=ok,
            tick=1799, duration_s=18., tracking_fault=[False]*4, terminal_q=[0.,0.],
            hold_s=5. if ok else 0., contact_fraction=1., slip_mm=1., clearance_mm=23.,
            grasp=True, lift=True, grasp_tick=900, hold_start_tick=1300, joint_fault=False,
            fault_links=[], would_abort=False, initial_gap_mm=.5, peak_translation_mm=.1,
            peak_rotation_deg=.1, peak_drift_mm=.3)


@pytest.fixture()
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(measures, 'bindings', outcomes)
    monkeypatch.setattr(publish, 'Planner', lambda *_: ConstantPath())
    monkeypatch.setattr(library, 'Planner', lambda *_: ConstantPath())
    monkeypatch.setattr(library, '_contacts', lambda c, d:c)
    monkeypatch.setattr(publish, 'reference_info', lambda *args:dict(strategy='simple', references=[]))
    for name in library.REFERENCE_FILES:
        item = tmp_path/'prior'/name
        item.parent.mkdir(parents=True, exist_ok=True)
        item.touch()
    (tmp_path/'geometry').mkdir()
    (tmp_path/'out').mkdir()
    protocol.save(tmp_path/'geometry'/f'lattice-{D}.json',dict(lattice=ConstantPath().lattice(D)))
    design.prepare(ConstantPath(), tmp_path, D, 'boundary', 'z')
    for key in (KEY,'free-'+KEY):
        protocol.save(tmp_path/'out'/f'{key}.json',dict(input_sha256='test'))
    return tmp_path


def test_boundary_sharing_identical_paths_keeps_45_inputs(prepared):
    root = prepared
    keys = [KEY,'free-'+KEY]
    for key in keys:
        assert protocol.check_inputs(ConstantPath(), root, key) == 45
    values = publish.publish(root/'prior',root,root/'library',keys,partial=True)
    assert len(values) == 90 and len({r['commands_sha256'] for r in values}) == 1
    assert len({publish.identity(r) for r in values}) == 45
    tool = library.WideLibrary(root/'library')
    assert tool.layers[D]['split'] == 'boundary' and tool.layers[D]['verified'] == 43
    xy = [p['xy_mm'] for p in values[:45]]
    results = tool.resolve_many(xy, D)
    assert [r['available'] for r in results] == [False,False]+[True]*43
    assert {r['split'] for r in results} == {'boundary'}
    assert results[0]['reason'] == 'fixed_timeout' and results[1]['reason'] == 'planted_timeout'
    publish.verify(root/'library')
    c = stats.Cohorts(values)
    assert not c.nominal and not c.blind and c.study is None
    assert stats._sample_counts(c.boundary[D,'fixed'], c.boundary[D,'guarded']) == dict(
        unique_xy=45, distinct_commands=1, max_positions_per_command=45)
    assert stats._paired(c.boundary[D,'fixed'], c.boundary[D,'guarded'])['both'] == 43
    assert len(c.lanes) == 90


def test_unpaired_boundary_never_grants_release(prepared):
    with pytest.raises(ValueError, match='Unpaired'):
        publish.publish(prepared/'prior',prepared,prepared/'library',[KEY],partial=True)


def test_same_method_alias_does_not_merge_distinct_primary_estimates():
    planner = ConstantPath()
    base = [r for r, _ in design.tests(planner, 120, controls=True, probes=False)]
    assert len(base) == 45 and all(set(r['aliases']) == {'brace','phase'} for r in base)
    assert len({r['commands_sha256'] for r in base}) == 1
    rows = []
    for planted in (False,True):
        for i, r in enumerate(base):
            ok = i != (0 if planted else 1)
            rows.append(dict(r, key=str(planted), free=planted, planted=planted, lane=i,
                        success=ok, reason='success' if ok else 'timeout', accepted=ok, capture=ok,
                        initial_overlap=False, would_abort=False, dx=0., dy=0., dD=0.,
                        grasp=True, lift=True, legacy_success=ok, peak_translation_mm=.1,
                        peak_rotation_deg=.1, peak_drift_mm=.1))
    c = stats.Cohorts(rows)
    assert len(c.lanes) == 90 and len(c.study.values) == 90
    assert sum(c.study.status('admitted',120,p)=='pass' for p in range(1,46)) == 43
    methods = {r['method']:r for r in c.comparisons(120)}
    for alias in ('phase','brace'):
        assert methods[alias]['via_alias'] == 45 and methods[alias]['capture'] == 44
    assert methods['wide']['capture'] == 44 and methods['wide']['via_alias'] == 0
    with pytest.raises(ValueError, match='boundary'):
        stats.Cohorts([dict(rows[0], split='boundary')])
