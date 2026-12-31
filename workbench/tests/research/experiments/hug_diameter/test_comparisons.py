"""Frozen comparisons with synthetic upper anchors, events and replay verdicts."""
import json
import shutil

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import comparisons as comp
from workbench.research.experiments.hug_diameter import geometry, library, outcomes, tolerance


UPPER = [[-98.5, -133.5], [-44.5, -147.5], [-23.5, -137.5]]


def _example_bank(tmp_path):
    geo = tmp_path / 'geometry'
    geo.mkdir()
    kernel = geometry.current_kernel(geo)
    originals = comp.d100()
    lower = dict(diameter_mm=100., vertices=geometry.D100_VERTICES, case_ids=['a', 'b', 'c'],
                 paths=originals, events=[0, 402, 406, 420, 520, 2000], profile={})
    upper = dict(lower, diameter_mm=150., vertices=UPPER, paths=originals[::-1].copy(),
                 case_ids=['d', 'e', 'f'], events=[0, 500, 500, 502, 540, 2000])
    bank = tmp_path / 'bank'
    library.publish(bank, geo / 'kernel.js', [lower, upper])
    # Reading even this file would leak previous results into a frozen run.
    (bank / 'samples.json').write_text('invalid json')
    chart = tmp_path / 'chart'
    chart.mkdir()
    for d in [125, 150]:
        v = geometry.band_vertices(d, lower['vertices'], UPPER, 100, 150, kernel=kernel)
        grid = geometry.grid_solutions(v, d, kernel=kernel)
        geometry._write(chart / f'lattice-{d}.json', dict(diameter_mm=d, vertices=v, lattice=grid))
    return bank, chart, upper


def _synthetic_replay(path, index):
    """Exercise both report readers without loading any experimental outcomes."""
    lanes = [dict(index=r['lane'], xy_mm=r['xy_mm'], measured_xy_mm=r['xy_mm'],
                  diameter_mm=index['diameter_mm'], success=False, grasp=False, lift=False,
                  would_abort=False, body_stop_tick=-1, reason='timeout')
             for r in index['rows'] if 'lane' in r]
    data = dict(schema='hug-diameter-replay-v1', diameter_mm=index['diameter_mm'], free=False,
                input_sha256=index['input_sha256'], settings=dict(hold_duration_s=5.),
                mass_kg=.3, height_m=1.1, urdf_sha256='m', policy_sha256='p', dt_s=.01,
                substeps=4, genesis_version='synthetic', rows=lanes)
    path.write_text(json.dumps(data))


@pytest.mark.skipif(shutil.which('node') is None, reason='Mapper requires Node.js')
def test_frozen_pairs_rejections_and_training_identity(tmp_path):
    bank, chart, upper = _example_bank(tmp_path)
    output = tmp_path / 'paired'
    comp.main([*map(str, (tmp_path, bank, chart, output)), '125', '150', '--split', 'dev'])
    index = output / 'compare-125.json'
    spec = comp.read(index)
    assert spec['library_sha256'] == comp.digest(bank / 'banks.json')
    assert spec['chart_sha256'] == comp.digest(chart / 'lattice-125.json')
    assert spec['input_sha256'] == comp.digest(index.with_suffix('.npz'))
    rows = spec['rows']
    assert {r['method'] for r in rows} == set(comp.METHODS)
    assert all(r['split'] == 'dev' and len(r['weights']) == 3 for r in rows)
    requests = {(r['point'], r['rank'], tuple(r['xy_mm'])) for r in rows}
    assert len(requests) > 45 and len(rows) == len(requests) * len(comp.METHODS)
    for method in comp.METHODS:
        candidates = [r for r in rows if r['method'] == method]
        assert {(r['point'], r['rank'], tuple(r['xy_mm'])) for r in candidates} == requests
        assert sum(r['rank'] == 0 for r in candidates) == 45
        if method == 'same_q':
            assert all('lane' not in r and r['unsupported'].startswith('outside_') for r in candidates)
            assert sum(spec['rejections'][method].values()) == len(candidates)
        else:
            assert all('lane' in r and 'unsupported' not in r for r in candidates)
    with np.load(index.with_suffix('.npz'), allow_pickle=False) as batch:
        commands = batch['commands']
        first = {r['method']: commands[r['lane']] for r in rows if r['point'] == 1 and 'lane' in r}
        np.testing.assert_allclose(first['d100'], first['nearest'], atol=1e-12)
        expected = comp.transfer.transfer(first['d100'], *comp.transfer.limits(
            125, .25, 1., geometry.load_kernel(tmp_path / 'geometry/kernel.js')))
        np.testing.assert_array_equal(first['relief'], expected)
    replay = tmp_path / 'synthetic.json'
    _synthetic_replay(replay, spec)
    collected, _, _ = outcomes._collect([(index, replay)])
    assert len(collected) == len(rows)
    sources, _, _ = tolerance._sources([(index, replay)], 'phase', spec['kernel_sha256'])
    assert len(sources) == 45 and all(s.row['rank'] == 0 for s in sources)
    end = comp.read(output / 'compare-150.json')['rows']
    with np.load(output / 'compare-150.npz', allow_pickle=False) as batch:
        commands = batch['commands']
        for i, point in enumerate((45, 9, 1)):
            for row in end:
                if row['method'] in ('nearest', 'same_q', 'chart', 'phase') and row['point'] == point:
                    np.testing.assert_array_equal(commands[row['lane']], upper['paths'][i])
    with pytest.raises(FileExistsError):
        comp.prepare(tmp_path, bank, chart, output, [125], split='blind')
    file = chart / 'lattice-125.json'
    changed = comp.read(file)
    changed['lattice'][0]['solutions'].clear()
    file.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='Lattice'):
        comp.prepare(tmp_path, bank, chart, tmp_path / 'bad', [150, 125], split='test')
    assert not (tmp_path / 'bad').exists()


def test_missing_contact_and_relief_limit_exclusions(monkeypatch):
    def no_band(*args):
        raise ValueError('no_band')

    class Stub:
        kernel = ''

        def generate(self, *args, **kwargs):
            raise ValueError('incompatible')

    monkeypatch.setattr(comp.transfer, 'limits', no_band)
    x, y = geometry.lattice()[:2]
    x.update(solutions=[dict(xy_mm=[-100., 100.])], failed_stage=None)
    y.update(solutions=[], failed_stage='friction')
    rows, commands = comp._batch([x, y], 120., 'blind', Stub(), comp.d100())
    assert len(commands) == 1
    assert all(r['unsupported'] == 'no_contact_solution' and r['failed_stage'] == 'friction'
               for r in rows if r['point'] == 2)
    assert next(r for r in rows if r['point'] == 1 and r['method'] == 'relief')['unsupported'] == 'no_band'


def test_no_silent_diameter_alias_or_unlabelled_split(tmp_path):
    for ds, split in (([110, 110.], 'dev'), ([np.nan], 'test'), ([125], 'unknown')):
        with pytest.raises(ValueError, match='split'):
            comp.prepare(tmp_path, tmp_path, tmp_path, tmp_path, ds, split=split)


@pytest.mark.skipif(shutil.which('node') is None, reason='Mapper requires Node.js')
def test_resolver_withholds_unverified_and_failed_samples(tmp_path):

    bank, chart, _ = _example_bank(tmp_path)
    lib = library.Library(bank, load_evidence=False)
    out = tmp_path/'query'
    index, = comp.prepare(tmp_path, bank, chart, out, [125], split='dev', methods=('phase',))
    r = json.loads(index.read_text())['rows'][0]
    query = *r['xy_mm'], 125.
    assert lib.resolve(*query, verified_only=True)['reason'] == 'no_exact_replay'
    candidate = lib.resolve(*query)
    assert not candidate['replayed'] and candidate['available']
    assert lib.resolve(*r['xy_mm'],151.)['commands'] is None
    path, _ = lib.generate(r,125.)
    evidence = dict(r, success=False, reason='timeout', commands_sha256=library.command_hash(path))
    table = dict(schema='offline-hug-samples-v1', banks_sha256=library.digest(bank/'banks.json'),
                 samples=[evidence])
    f = bank/'samples.json'
    f.write_text(json.dumps(table))
    denied = library.Library(bank).resolve(*query)
    assert denied['reason'] == 'failed_replay_timeout' and denied['commands'] is None
    evidence.update(success=True, reason='success')
    f.write_text(json.dumps(table))
    accepted = library.Library(bank).resolve(*query, verified_only=True)
    assert accepted['replayed'] and accepted['available'] and accepted['success']
    np.testing.assert_array_equal(path,accepted['commands'])
    evidence['commands_sha256'] = 'mismatch'
    f.write_text(json.dumps(table))
    assert library.Library(bank).resolve(*query)['reason'] == 'command_provenance_mismatch'
    table['banks_sha256']='different'
    f.write_text(json.dumps(table))
    with pytest.raises(ValueError,match='different bank'):
        library.Library(bank)


def test_catalog_only_selects_existing_replays_and_keeps_input_order():
    from workbench.research.experiments.hug_diameter.catalog import Catalog

    class Lookup:
        def __init__(self, entries):
            self.entries = entries

        def resolve_many(self, points, diameter, *, verified_only):
            assert verified_only and diameter == 125
            return [dict(available=ok, reason=why, x=x)
                    for x, _ in points for ok, why in [self.entries[x]]]

    book = Catalog.__new__(Catalog)
    book.phase = Lookup({0:(False,'ambiguous_contact'), 1:(False,'failed_replay_timeout'),
                         2:(False,'no_exact_replay'), 3:(True,'ok')})
    book.brace = Lookup({1:(True,'ok'), 2:(False,'no_exact_replay')})
    result = book.resolve_many([[i,10] for i in (0,3,2,1)],125)
    assert [r['x'] for r in result] == [0,3,2,1]
    assert [r['available'] for r in result] == [False,True,False,True]
    assert result[-1]['phase_rejection'] == 'failed_replay_timeout'
