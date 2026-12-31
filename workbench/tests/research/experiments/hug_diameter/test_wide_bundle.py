"""Cross-check auxiliary NPZ fields and evidence against the paired replay."""
import json

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import wide_library as library


def bundle(tmp_path, *, edit=None):
    d = 100
    archive = tmp_path/'d100.npz'
    path = np.zeros((2001,4))
    gates = {mode: dict(mode=mode, reason='success', success=True, would_abort=False,
                        accepted=True, initial_overlap=False, capture=True)
             for mode in ('fixed','planted')}
    record = dict(xy_mm=[20.,130.], verified=True, evidence=gates,
                  commands_sha256=library.command_hash(path))
    values = dict(xy_mm=[[20.,130.]], diameter_mm=d, verified=[True], commands=np.array([path]))
    if edit:
        edit(record, values)
    np.savez_compressed(archive, **values)
    meta = archive.with_suffix('.json')
    meta.write_text(json.dumps(dict(diameter_mm=d, split='blind', rows=[record])))
    lookup = object.__new__(library.WideLibrary)
    lookup.root = tmp_path
    lookup.layers = {d:dict(meta_sha256=library.digest(meta), npz_sha256=library.digest(archive),
                             split='blind', requested=1, verified=int(record['verified']))}
    return lookup


@pytest.mark.parametrize('field,replacement', [
    ('diameter_mm', 125), ('diameter_mm', [100]), ('xy_mm', [[20.,130.001]]),
    ('verified', [False]), ('verified', [1]), ('commands', np.ones((1,2001,4))),
])
def test_rehashed_npz_cannot_contradict_json(tmp_path, field, replacement):
    def edit(record, values):
        values[field] = replacement

    with pytest.raises(ValueError, match='mismatch'):
        bundle(tmp_path, edit=edit)._layer(100)


def test_paired_gate_overrides_consistent_but_stale_verified_flags(tmp_path):
    def edit(record, values):
        record['evidence']['planted'].update(accepted=False, would_abort=True, capture=False)

    with pytest.raises(ValueError, match='paired evidence'):
        bundle(tmp_path, edit=edit)._layer(100)


def test_conflicting_capture_and_stop(tmp_path):
    def edit(record, values):
        record['evidence']['fixed']['would_abort'] = True

    with pytest.raises(ValueError, match='replay gates'):
        bundle(tmp_path, edit=edit)._layer(100)


def test_index_status_must_agree_with_row_count(tmp_path):
    lookup = bundle(tmp_path)
    lookup.layers[100]['verified'] = 0
    with pytest.raises(ValueError, match='catalogue index'):
        lookup._layer(100)


def test_perturbed_inputs_remain_unverified_and_do_not_share_mutable_records(monkeypatch):
    d = 98
    path = np.ones((2001,4))
    monkeypatch.setattr(library, '_contacts', lambda contact, d: contact)
    monkeypatch.setattr(library, 'strategy', lambda d:'synthetic')
    monkeypatch.setattr(library, 'reference_info', lambda *args: {})

    class Planner:
        def methods(self, *args):
            return {'synthetic': path}

    lookup = object.__new__(library.WideLibrary)
    lookup.layers = {}
    lookup.planner = Planner()
    contact = dict(q_deg=[-3., -2.], xy_mm=[20., 130.], feature='side', root=1)
    probe = dict(mode='fixed', radius=0, direction=0, dD=2, capture=True)
    lookup.signed = {d: [dict(contact=contact, weights=[.25,.5,.25], probes=[probe],
                              commands_sha256=library.command_hash(path))]}

    def query():
        return lookup._query(contact['xy_mm'], d, [contact], [(contact, [.25,.5,.25])], True)

    result = query()
    assert not result['available'] and result['reason']=='no_exact_replay'
    assert result['tolerance']['fixed']['nominal'] is None
    result['tolerance']['fixed']['signed_tests'][0]['capture'] = False
    assert query()['tolerance']['fixed']['signed_tests'][0]['capture'] is True
