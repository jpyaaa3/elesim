"""Validate independent sample membership without using any replay outcomes."""
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import wide_blind as blind
from workbench.research.experiments.hug_diameter import wide_protocol as protocol


D = 123.2
KEY = 'blind-123.2'


class Planner:
    def methods(self, d, sol, weights, choice, *, controls=False):
        return {choice: np.array([[d, *sol['xy_mm'], weights[0]]])}


def synthetic_points(planner, d, *, seed):
    # The two branches share an ID and q, with seed-dependent XY.
    y = float(np.random.default_rng(seed).uniform(120, 130))
    hits = [dict(xy_mm=[-50., y+root], root=root, feature='side') for root in (1, -1)]
    points = [dict(point=101, q_deg=[-80., -165.], solutions=hits, weights=[.3,.2,.5],
                   generation_weights=[.3,.2,.5], rank=i, probe=p)
              for i, p in enumerate(('interior', 'alternate'))]
    return points, dict(kernel_sha256='synthetic', vertices=[[1., 2.]]*3, pool_size=7, pool_invalid=0)


@pytest.fixture()
def prior(tmp_path):
    (tmp_path/'checksums.sha256').touch()
    for name in protocol.REFERENCE_FILES:
        item = tmp_path/name
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_bytes(name.encode())
    return tmp_path


@pytest.fixture()
def batch(tmp_path, monkeypatch, prior):
    monkeypatch.setattr(blind, 'points', synthetic_points)
    monkeypatch.setattr(protocol, 'Planner', lambda prior: Planner())
    protocol.freeze(tmp_path, tmp_path, [D])
    blind.prepare(Planner(), tmp_path, D)
    return tmp_path/'in'/f'{KEY}.json'


def test_matching_fixed_and_planted_recompute_once(batch, tmp_path, capsys, monkeypatch):
    manifest = tmp_path/'manifest.json'
    primary = [f'{tag}-{d}' for d in range(50,251,5) for tag in ('pair', 'free-live')]
    manifest.write_text(json.dumps(dict(keys=[*primary, 'free-'+KEY, KEY])))
    check = protocol.check_inputs
    monkeypatch.setattr(protocol, 'check_inputs', lambda p, root, key:
                        45 if key in primary else check(p,root,key))
    capsys.readouterr()
    protocol.main([str(tmp_path), str(tmp_path), '--manifest', str(manifest)])
    assert capsys.readouterr().out.count(KEY+' 2') == 1
    assert not (tmp_path/'out').exists()


def test_explicit_checks_allow_partial_design(batch, tmp_path):
    protocol.main([str(tmp_path), str(tmp_path), '--check', 'free-'+KEY])


@pytest.mark.parametrize('keys', [[KEY], ['free-'+KEY], [KEY, KEY, 'free-'+KEY],
                                  [KEY,'free-'+KEY,'blind-130.1']])
def test_reject_incomplete_or_duplicated_manifest(batch, tmp_path, keys):
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(keys=keys)))
    with pytest.raises(ValueError, match='Independent test set changed'):
        protocol.main([str(tmp_path), str(tmp_path), '--manifest', str(manifest)])


@pytest.mark.parametrize('field', ['design','generator_sha256','sampling_seed','kernel_sha256',
                                   'pool_invalid','diameter_mm','input_sha256'])
def test_changed_provenance(batch, tmp_path, field):
    contents = json.loads(batch.read_text())
    contents[field] = None
    batch.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match='changed'):
        protocol.check_inputs(Planner(), tmp_path, KEY)


@pytest.mark.parametrize('field', ['rank','probe','commands_sha256','lane','generation_weights',
                                   'point','root','aliases','xy_mm','measured_xy_mm','extra'])
def test_reject_edited_sample_even_when_file_name_and_count_match(batch, tmp_path, field):
    contents = json.loads(batch.read_text())
    contents['rows'][1][field] = None
    batch.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match=field):
        protocol.check_inputs(Planner(), tmp_path, 'free-'+KEY)


def test_dropped_sample_or_substituted_seed(batch, tmp_path):
    contents = json.loads(batch.read_text())
    contents['rows'].pop()
    batch.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match='sample count'):
        protocol.check_inputs(Planner(), tmp_path, KEY)

    other = tmp_path/'other'
    blind.prepare(Planner(), other, D, seed=blind.SEED+1)
    swapped = json.loads((other/'in'/f'{KEY}.json').read_text())
    swapped['sampling_seed'] = blind.SEED
    batch.write_text(json.dumps(swapped))
    with pytest.raises(ValueError, match='xy_mm'):
        protocol.check_inputs(Planner(), tmp_path, KEY)


def test_preexisting_input_cannot_enter_holdout(tmp_path, prior):
    (tmp_path/'in').mkdir()
    (tmp_path/'in'/f'{KEY}.npz').touch()
    with pytest.raises(ValueError, match='retroactively'):
        protocol.freeze(tmp_path, tmp_path, [D])
    with pytest.raises(ValueError, match='catalogue key'):
        protocol.freeze(tmp_path, tmp_path, [123.2345678])


def test_freeze_binds_actual_files_not_only_checksum_listing(prior, monkeypatch):
    policy = prior/'policy'
    policy.mkdir()
    for name in ('manifest.json', 'kernel.js', 'anchors.npz'):
        (policy/name).write_bytes(name.encode())
    monkeypatch.setattr(protocol.geometry, 'POLICY', policy)
    protocol.freeze(prior, prior, [D])
    original = protocol.read(prior/'freeze.json')
    assert original['files']['geometry.js'] == protocol.digest(Path(protocol.geometry.__file__).with_suffix('.js'))
    for group, home in [('policy', policy), ('reference', prior)]:
        for name, recorded in original[group].items():
            target = home/name
            assert recorded == protocol.digest(target)
            before = target.read_bytes()
            target.write_bytes(b'changed input')
            with pytest.raises(ValueError, match='Frozen code'):
                protocol.freeze(prior, prior, [D])
            target.write_bytes(before)
