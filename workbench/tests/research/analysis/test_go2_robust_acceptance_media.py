"""Synthetic metadata only. No decoder, rendering, or archived trials."""
import json
from types import SimpleNamespace

import pytest

from workbench.research.analysis import go2_robust_acceptance_media as audit
from workbench.research.analysis import go2_robust_acceptance_registry as reg


def _probe_json(times):
    return dict(streams=[dict(nb_read_frames=str(len(times)))],
                frames=[dict(best_effort_timestamp_time=str(t), duration_time='.04') for t in times])


def test_decoder_uses_only_local_path_and_decoded_timestamps(tmp_path, monkeypatch):
    payload = _probe_json([2., 2.033, 2.068])
    path = tmp_path/'local item; extra'

    def fake_run(args, **options):
        assert args[0] == '/usr/bin/ffprobe' and args[-1] == str(path)
        assert args[args.index('-protocol_whitelist')+1] == 'file'
        assert 'concat' not in args[args.index('-format_whitelist')+1]
        assert options['shell'] is False and '-count_frames' in args
        return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr='')

    monkeypatch.setattr(audit.subprocess, 'run', fake_run)
    assert audit._probe(path) == pytest.approx([0., .033, .068, .108])
    payload['streams'][0]['nb_read_frames'] = '4'
    with pytest.raises(ValueError, match='incomplete decoded'):
        audit._probe(path)
    payload.update(_probe_json([0., .04, .04]))
    with pytest.raises(ValueError, match='timestamps'):
        audit._probe(path)
    payload.update(_probe_json([0., .04, .08]))
    payload['streams'][0]['duration'] = '1.2'
    with pytest.raises(ValueError, match='duration'):
        audit._probe(path)


def test_frame_map_checks_local_time_terminal_and_speed():
    track = dict(frame0=1, ticks=[0, 3, 7, 10])
    pts = [0., 1., 1.033, 1.066, 1.1, 1.133]
    assert audit._timing(track, pts, 12)['realtime']
    assert not audit._timing(track, pts, 40)['realtime']
    assert not audit._timing(dict(track, ticks=[0, 1, 8, 10]), pts, 12)['realtime']
    assert not audit._timing(track, [t*2 for t in pts], 12)['realtime']
    assert not audit._timing(dict(frame0=0, ticks=[0, 4]), [0., .04, 5.7], 570)['realtime']
    for ticks in ([0, 9, 2], [2, 4, 7], [0, 1, 2, 3, 4], [0, True], [0, 13]):
        with pytest.raises(ValueError, match='frame to tick'):
            audit._timing(dict(track, ticks=ticks), pts, 12)


@pytest.fixture
def package(tmp_path, monkeypatch):
    ctx = SimpleNamespace(root=tmp_path, plan=dict(cases=[]), scores={}, paths={},
                          freeze=dict(policies={}, files={}))
    prior, tracks = {}, []

    def store(name, body):
        target = tmp_path/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(body))
        return dict(path=name, sha256=reg.fingerprint(target))

    definitions = [
        ('success', 'C_old', 'F', ['candidate', 'D2']),
        ('worst', 'E2', '1', ['candidate', 'off']),
        ('rescued', 'C_new', 'T', ['candidate']),
        ('terrain', 'E3', 'climb', ['candidate']),
        ('transfer', 'G', 'transfer_novel', ['candidate', 'hybrid']),
        ('auto', 'G', 'auto', ['candidate', 'off'])]
    for i, (kind, split, group, roles) in enumerate(definitions):
        case = dict(id=kind, split=split, group=group, roles=roles, condition=dict(edges=[8, 20]))
        ctx.plan['cases'].append(case)
        if kind == 'rescued':
            prior[kind] = (split, case['condition'], False)
        for role in roles:
            key = kind+'-'+role
            raw = key
            if kind == 'auto':
                raw = {k: store(key+'-'+k, key+k) for k in
                       ('trace', 'telemetry', 'placement', 'report')}
            data = store(key, raw)
            slot = kind, role
            ctx.paths[slot] = tmp_path/key
            ctx.freeze['policies'][role] = dict(id=role, checkpoint=role+'.weights')
            ctx.freeze['files'][role+'.weights'] = reg.digest(role)
            ctx.scores[slot] = dict(id=kind, ticks=40+int(kind == 'auto'), stable_tick=75,
                                    status='PASS', bundle=role, policy_sha256=reg.digest(role),
                                    environment_hash='e', command_hash='c', initial_hash='i',
                                    requests=2, live=2, first_mppi=1, sources=raw,
                                    boot_id=role, views=2, entry=8, pivot_request=5, turn_stop=18,
                                    parked=True, hold=True, hold_s=5., motion_ticks=41, **data)
            tracks.append(dict(id=kind, role=role, sha256=data['sha256'], frame0=10*i,
                               ticks=list(range(0, 40, 4)), kind=kind))
    for i in range(1, 192):
        ident = f'other-{i}'
        ctx.plan['cases'].append(dict(id=ident, split='E2'))
        ctx.scores[ident, 'candidate'] = dict(id=ident, status='PASS', stable_tick=70)
    movie = dict(store('synthetic-index', 'mock probe only'), tracks=tracks)
    monkeypatch.setattr(reg, 'prior_cases', lambda root: prior)
    monkeypatch.setattr(audit, '_probe', lambda _: [i*.04 for i in range(61)])

    def verify(items=None):
        store('acceptance/media.json', [movie] if items is None else items)
        return audit.media(ctx)
    return ctx, movie, prior, verify


def test_six_categories_full_reel_and_registered_armed_task(package):
    ctx, movie, prior, verify = package
    result = verify()
    assert result.passed and result.measurements['worst_ids'] == ['worst']
    assert result.measurements['videos']['synthetic-index']['frames'] == 60
    assert set(result.files) >= {'auto-candidate-trace', 'auto-off-report', 'acceptance/media.json'}
    reg.digest(result.measurements)
    movie['tracks'][0]['ticks'][3] = 9
    assert not verify().passed


def test_duplicate_missing_and_unbound_media_are_rejected_before_decode(package, monkeypatch):
    ctx, movie, prior, verify = package
    monkeypatch.setattr(audit, '_probe', lambda _: pytest.fail('decoder called too early'))
    tracks = movie['tracks']
    for items in ([], [movie, movie], [dict(movie, tracks=tracks[:-2])],
                  [dict(movie, tracks=tracks+[tracks[0]])],
                  [dict(movie, tracks=[dict(tracks[0], sha256='a'*64), *tracks[1:]])],
                  [dict(movie, path='../outside')], [dict(movie, path='private/no')]):
        with pytest.raises(ValueError):
            verify(items)


def test_no_claim_from_incomplete_or_wrong_worst_denominator(package):
    ctx, _, _, verify = package
    ctx.scores['other-1', 'candidate']['stable_tick'] = 76
    with pytest.raises(ValueError, match='wrong worst'):
        verify()
    ctx.scores['other-1', 'candidate']['status'] = 'INCOMPLETE'
    with pytest.raises(ValueError, match='denominator'):
        verify()


@pytest.mark.parametrize('case, role, defect', [
    ('auto', 'candidate', dict(entry=None)),
    ('auto', 'candidate', dict(hold_s=4.9)),
    ('auto', 'off', dict(boot_id='candidate')),
    ('transfer', 'hybrid', dict(first_mppi=0)),
    ('transfer', 'hybrid', dict(live=1)),
    ('terrain', 'candidate', dict(status='FAIL')),
    ('success', 'D2', dict(initial_hash='different')),
    ('success', 'candidate', dict(bundle='other'))])
def test_real_integration_and_raw_bindings_are_required(package, case, role, defect):
    ctx, _, _, verify = package
    ctx.scores[case, role].update(defect)
    with pytest.raises((ValueError, TypeError)):
        verify()


def test_original_failure_must_match_and_compared_when_registered(package):
    ctx, _, prior, verify = package
    split, c, _ = prior['rescued']
    prior['rescued'] = split, c, True
    with pytest.raises(ValueError, match='historical'):
        verify()
    prior['rescued'] = split, c, False
    ctx.plan['cases'][2]['roles'].append('D2')
    with pytest.raises(ValueError, match='historical'):
        verify()


def test_frames_cannot_be_recycled_or_shifted(package):
    _, movie, _, verify = package
    movie['tracks'][1]['frame0'] = 1
    with pytest.raises(ValueError, match='unaligned'):
        verify()
    movie['tracks'][1]['frame0'] = 0
    movie['tracks'][4]['frame0'] = 0
    with pytest.raises(ValueError, match='unrelated'):
        verify()
