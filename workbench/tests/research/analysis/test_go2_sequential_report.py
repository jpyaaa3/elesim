"""The extra diagnostics must preserve the sealed sequential verdicts."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_sequential_report as report
from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_compound_transitions import edge


def telemetry(case, k):
    r, w = np.zeros((k+1, 59)), np.zeros((k, 19))
    r[:, 0] = np.arange(k+1)
    r[:, 56:59] = commanded(case, k)
    r[:, 10:14] = [30, 5, 0, 30]
    r[0, 9] = 1.
    r[case.get('n', 350)+1:, 9] = 1.
    w[:, 0] = 1
    source = np.tile([2, 0, -1, -1, -1, 0, 0], (k, 1))
    return r, w, source


def move(r, v):
    yaw = np.r_[0, np.cumsum(v[:, 2])/100]
    a = (yaw[:-1]+yaw[1:])*.5
    x, y = v[:, :2].T
    r[1:, 1:3] = np.cumsum(np.stack([x*np.cos(a)-y*np.sin(a),
                                      y*np.cos(a)+x*np.sin(a)], axis=1), axis=0)/100
    r[:, 6] = (np.rad2deg(yaw)+180)%360-180


def test_v_signed_and_unsigned_leakage_is_diagnostic():
    r, _, _ = telemetry(dict(key='SQ', cmd=[-.4, 0, .4]), 350)
    speed = r[:-1, 56:59].copy()
    speed[:150] = 0
    speed[150:, 1] = np.tile([.2, -.2], 100)
    move(r, speed)
    d = dict(name='V0-D0-SQ', key='SQ', path='D0', n=350)
    part = report.v_segment(d, r)
    assert part['tracking'] and part['ratio_x_pct'] == pytest.approx(100)
    assert part['mean_y'] == pytest.approx(0, abs=1e-9)
    assert part['zero_y_abs_mean'] == pytest.approx(.2)
    assert report.failed_axes(part) == ''
    part.update(historical=False)
    audit = dict(name=d['name'],rx='100.',ry='nan',rw='100.')
    report.check_v(audit,part)
    report.reconcile({},[part],'segment')
    with pytest.raises(ValueError):
        report.check_v(dict(audit,rw='99.1'),part)
    cut = report.v_segment(d, r[:-1])
    assert not cut['tracking'] and cut['ratio_x_pct'] is None
    assert report.failed_axes(cut) == ''


def test_three_axis_v_rejects_one_wrong_sign():
    r, _, _ = telemetry(dict(key='WDE', cmd=[.4, -.175, -.4]), 350)
    speed = r[:-1, 56:59].copy()
    speed[:, 1] *= -1
    move(r, speed)
    part = report.v_segment(dict(name='V3-D0-WDE', key='WDE', path='D0', n=350), r)
    assert not part['tracking'] and report.failed_axes(part) == 'y'
    assert part['ratio_y_pct'] == pytest.approx(-100)


@pytest.mark.parametrize('short', [True, False])
def test_held_axis_and_contact_sequence(short):
    r, w, source = telemetry(dict(key='S', switch=[[210, [-.8, 0, .8]]]), 212 if short else 310)
    r[211:, 10:14] = [30, 30, 30, 30]
    r[214:, 10:14] = [0, 20, 20, 0]
    v = r[:-1, 56:59].copy()
    v[200, 0] = 0
    w[210, 1], w[210, 7], w[215:, 7] = 1, -123, 9
    e = edge({}, 0, 210, 310, v[209], v[210], v, r, w, None)
    extra = report.edge_detail(e, 310, r, w, source, v)
    assert e['support'] == 'FL+RR' and extra['contact_change_tick'] == 211
    assert extra['first_nonpositive_tick'] == 201
    assert extra['first_force_tick'] == 211 and e['tau_step_nm'] is None
    assert extra['owner_before'] == extra['owner_after'] == 2
    if short:
        assert e['interruption'] is None and e['no_response'] is None
        assert extra['longest_interruption_ms'] is None
        assert extra['opposite_delay_ms'] is None and extra['response_tick'] is None
    else:
        assert e['interruption'] and extra['opposite_delay_ms'] == 40
        assert extra['longest_interruption_ms'] == 10
        assert extra['response_tick'] == 215 and extra['tau_peak_tick'] == 215
        assert e['tau_peak_delta_nm'] == 9


def test_reversal_zero_is_not_an_interruption():
    r, w, source = telemetry(dict(key='Q', switch=[[210, [0, 0, -.8]]]), 290)
    v = r[:-1, 56:59].copy()
    v[210:214] = 0
    e = edge({}, 0, 210, 290, v[209], v[214], v, r, w, None)
    extra = report.edge_detail(e, 290, r, w, source, v)
    assert e['kind'] == 'reversal' and e['interruption'] is None
    assert extra['crossed_tick'] == 215 and extra['first_nonpositive_tick'] is None
    assert extra['longest_interruption_ms'] is None


def test_fresh_shifted_case_reconciles_and_preserves_revocation(tmp_path):
    reg = dict(condition='N-T04r0-WQ', group='T', key='WQ', n=599, mu=.987,
               cmd=[.8, 0, 0], switch=[[219, [.8, 0, .8]], [399, [.8, 0, 0]]])
    case = dict(reg, path='D2', name='N-T04r0-D2-WQ')
    r, w, source = telemetry(case, 819)
    move(r, r[:-1, 56:59])
    r[610, 9] = 0
    file = tmp_path/(case['name']+'.npz')
    np.savez(file, rows=r, write=w, source=source, boot=True, prep=np.zeros(5),
             attempts=[], boundary=np.zeros(3), freeze='test', plan_hash='sha',
             case=json.dumps(dict(case, boot=True)), ms=np.zeros((819, 5)),
             stages=np.full(820, ''), fault='', wall=1.)
    audit = {k: str(v) for k, v in report.motion(file).items()}
    audit.update(n='599', group='T', cohort='new', condition=reg['condition'],
                 task_pass='False', sha256=report.fingerprint(file),
                 first_cause='stand_revoked', first_violation='610')
    d, parts, edges = report.measure(file, (case, 'newT', 'sha'), audit,
                                     dict(id='test', boot=['newT']), reg)
    assert not d['task_pass'] and d['home'] and d['revoked_tick'] == 610
    assert d['first_stand'] == 600 and d['stand_tail_ticks'] == 209
    assert parts[1]['window_start'] == 349 and edges[1]['request_ms'] == 3990
    path = tmp_path/'edges.csv'
    report.write_table(path, edges)
    rows = report.index(path, 'name', 'edge')
    report.reconcile(rows, edges, 'edge')
    rows[case['name'], '0']['support'] = 'none'
    with pytest.raises(ValueError, match='support'):
        report.reconcile(rows, edges, 'edge')
    report.write_table(path, parts)
    segments = report.index(path, 'name', 'segment')
    report.reconcile(segments, parts, 'segment')
    segments[case['name'], '0'].pop('zero_w_abs_mean')
    with pytest.raises(ValueError, match='Missing audit fields'):
        report.reconcile(segments, parts, 'segment')
    data = dict(trials=[d], segments=parts, edges=edges, pairs=[])
    report.summarize(data)
    assert data['summary'][0]['revoked'] == 1 and len(data['failures']) == 1
    yaw = next(a for a in data['axes'] if a['axis'] == 'w')
    assert yaw['tracked'] == 1 and yaw['idle'] == 2 and not yaw['zero_w_failed']
    assert 'stand_revoked' in report.markdown(data)
    with pytest.raises(ValueError, match='Archive changed'):
        report.measure(file, (case, 'newT', 'sha'), dict(audit, sha256='X'), {}, reg)


def test_previous_success_counts_only_with_matched_control():
    candidate = dict(group='flip', cohort='old', condition='flip0-W', name='flip0-D2-W',
                     path='D2', short=True, task_pass=False, first_cause='tilt', first_violation=217)
    prior = dict(candidate, path='D0', name='flip0-D0-W', task_pass=True, short=False)
    out = report.comparison(candidate, prior, True)
    assert out['lost'] and not out['complete_pair']
    assert 'lost' not in report.comparison(candidate, prior, False)
    assert 'lost' not in report.comparison(candidate, prior, None)
