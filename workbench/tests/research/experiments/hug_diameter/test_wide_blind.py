"""Off-grid identities, seed separation and fixed/free publication without physics."""
from collections import defaultdict
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import wide_blind as blind
from workbench.research.experiments.hug_diameter import wide_publish as publish
from workbench.research.experiments.hug_diameter import wide_library as library


def test_seams_and_stratification_are_disjoint(capsys, tmp_path):
    primary = blind.diameters()
    rest = blind.diameters(distributed=True)
    assert set(primary).isdisjoint(rest)
    assert {62.4, 62.5, 62.6, 83.424, 83.43} <= set(primary)
    assert all(any(i < d < i+5 for d in primary+rest) for i in range(50, 250, 5))
    assert all((d*2) % 1 for d in rest)
    assert blind.diameters([124.17, 93.1], only=True) == [93.1, 124.17]
    blind.main(['unused', str(tmp_path), '--only', '82.1', '55.91', '--list'])
    assert capsys.readouterr().out.strip() == 'blind-55.91 blind-82.1'
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('invalid', [[], [50], [250], [105], [129.4255], [55.1, 55.1], [np.nan]])
def test_invalid_or_colliding_catalogue_key(invalid):
    with pytest.raises(ValueError):
        blind.diameters(invalid, only=True)


def test_seed_is_per_diameter():
    def sample(seed, d):
        return blind._weights(blind._rng(seed, d))[0]

    first = sample(12, 52.6)
    assert not np.array_equal(first, sample(12, 52.7))
    assert not np.array_equal(first, sample(13, 52.6))
    np.testing.assert_array_equal(first, sample(12, 52.6))
    np.testing.assert_allclose(first.sum(1), 1.)
    assert (first[:5] >= .10).all()
    assert (np.diag(first[5:8]) == 0).all()
    assert (np.diag(first[8:11]) > .96).all()
    assert (np.max(abs(first*8 - np.rint(first*8)), axis=1) >= 1e-6).all()


class Planner:
    """Two synthetic roots with different XY and one primary branch change."""
    kernel = 'synthetic'
    chart = SimpleNamespace(kernel_sha256='synthetic')
    src = SimpleNamespace(banks=[dict(case_ids=['a', 'b', 'c'], diameter_mm=d) for d in (100, 150)])

    def vertices(self, d):
        return [[-75., -160.], [-54., -179.], [-22., -159.]]

    def forward(self, q, d, kernel):
        self.contacts = {}
        solutions = []
        for a, b in q.tolist():
            primary = 1 if a > -48 else -1
            group = []
            for root in (primary, -primary):
                xy = [a, 300+b+root*25]
                contact = dict(xy_mm=xy, q_deg=[a, b], feature='side', root=root, mu_min=-a/200,
                               preparation_margin_mm=100+a)
                self.contacts[tuple(xy)] = contact
                group.append(contact)
            solutions.append(group)
        return solutions

    def invert(self, d, points):
        for xy in points:
            sol = self.contacts[tuple(xy)]
            yield [sol], [(sol, blind.g.triangle.weights(self.vertices(d), sol['q_deg']))]

    def methods(self, d, sol, w, choice, *, controls=False):
        assert not controls
        return {choice: np.tile([*w, d], (2001, 1))}


def test_blind_batch_and_paired_publication(monkeypatch, tmp_path):
    planner, d = Planner(), 119.2
    monkeypatch.setattr(blind.g, 'forward_many', planner.forward)
    blind.prepare(planner, tmp_path, d, seed=81)
    key = 'blind-119.2'
    data = json.loads((tmp_path/'in'/f'{key}.json').read_text())
    rows = data['rows']
    assert data['sampling_seed'] == 81 and len(rows) == 16
    assert [r['lane'] for r in rows] == list(range(16))
    assert all(r['split'] == 'blind' and r['method'] == 'wide' and r['xy_mm'] == r['measured_xy_mm']
               for r in rows)
    assert len({publish.identity(r) for r in rows}) == len({(r['point'],r['rank']) for r in rows}) == 16
    assert {r['root'] for r in rows if r['probe'] == 'branch'} == {-1, 1}
    extra = rows[-1]
    twin, = [r for r in rows[:-1] if r['point'] == extra['point']]
    assert extra['rank'] == 1 and twin['rank'] == 0
    assert twin['xy_mm'] != extra['xy_mm'] and twin['q_deg'] == extra['q_deg']

    # Exercise the real publisher on a test fixture only. Same-q commands can
    # coincide while their measured centres and verdict records must stay distinct.
    fixed, paired = [], {}
    for r in rows:
        record = defaultdict(lambda: None, r, success=True, accepted=True, capture=True,
                             initial_overlap=False, reason='success',
                             key=key, free=False, planted=False, would_abort=False)
        fixed.append(record)
        other = defaultdict(lambda: None, record, free=True, key='free-'+key, planted=True)
        if r['rank'] == 1:
            other.update(success=False, accepted=False, capture=False, reason='timeout')
        paired[publish.identity(r)] = dict(fixed=record, planted=other)
    layer = publish.layer(tmp_path, tmp_path, key, d, planner, fixed, defaultdict(list), 'blind', paired)
    assert layer['requested'] == 16 and layer['verified'] == 15
    lib = library.WideLibrary.__new__(library.WideLibrary)
    lib.root, lib.layers, lib.planner = tmp_path, {d: layer}, planner
    entries, commands = lib._layer(d)
    assert commands.shape == (16, 2001, 4)
    assert entries[-1]['rank'] == 1
    assert entries[-1]['xy_mm'] == extra['xy_mm']
    # Synthetic contact equations use a different frame. Keep the actual
    # library query and replay matching, replacing only the contact renderer.
    monkeypatch.setattr(library, '_contacts', lambda hit, d: hit)
    first, second = lib.resolve_many([twin['xy_mm'], extra['xy_mm']], d)
    assert first['available'] and not second['available']
    assert first['validation'] == second['validation'] == 'exact_replay'
    assert second['reason'] == 'planted_timeout'
    first['commands'][0] = 0.
    first['evidence']['planted']['capture'] = False
    first['weights'][0] = 99.
    first['q_deg'][0] = 99.
    again = lib.resolve(*twin['xy_mm'], d)
    assert again['available'] and again['evidence']['planted']['capture']
    assert again['q_deg'] == twin['q_deg'] and again['weights'] == twin['weights']
    assert library.command_hash(again['commands']) == twin['commands_sha256']

    binary = tmp_path/f'd{d:g}.npz'
    with np.load(binary, allow_pickle=False) as z:
        stale = dict(z)
    stale['verified'][-1] = True
    np.savez_compressed(binary, **stale)
    with pytest.raises(ValueError, match='Verification evidence'):
        publish.layer(tmp_path, tmp_path, key, d, planner, fixed, defaultdict(list), 'blind', paired)
    with pytest.raises(FileExistsError):
        blind.prepare(planner, tmp_path, d, seed=82)


def test_ambiguous_inverse_stops_instead_of_replacing_sample(monkeypatch):
    planner = Planner()
    monkeypatch.setattr(blind.g, 'forward_many', planner.forward)
    planner.invert = lambda d, xy: [([], [])]*len(xy)
    with pytest.raises(ValueError, match='unique chart inverse'):
        blind.points(planner, 52.1, seed=72)
