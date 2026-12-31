"""Synthetic physics histories exercise the public gate, never GPU evidence."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_gate as gate
from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint


def plan():
    return [gate.controller(dict(name=f'{key}-{n}', key=key, path='D2', n=n, tail=220, boot=True), "D2")
            for key, n in sorted(gate.SLOTS)]


@pytest.mark.parametrize('mutation', [
    lambda cases: cases.pop(),
    lambda cases: cases[0].update(key=cases[1]['key'], n=cases[1]['n']),
    lambda cases: cases[0].update(name=cases[1]['name']),
    lambda cases: cases[0].update(cmd=[.1, 0, .1]),
    lambda cases: cases[0].update(suite='R'),
    lambda cases: cases[0].update(windows=[dict(start=0, end=1)]),
    lambda cases: cases[0].update(pose='capture'),
    lambda cases: cases[0].update(gain=1.2),
    lambda cases: cases[0].update(path='A'),
    lambda cases: cases[0].update(robust=dict(mode='context')),
])
def test_plan_fails_closed(mutation):
    cases = plan()
    mutation(cases)
    with pytest.raises(ValueError):
        gate.validate_plan(cases, 'D2')


def raw(case, sha):
    n = case['n']
    k = n+220
    r = np.zeros((k+1, 59))
    r[:, 0] = np.arange(k+1)
    r[:, 56:] = gate.commanded(case, k)
    yaw = np.minimum(r[:, 0], n)*r[0, 58]*.01
    r[:, 6] = np.rad2deg(yaw)
    mid = (yaw[:-1]+yaw[1:])*.5
    x, y = r[:-1, 56], r[:-1, 57]
    r[1:, 1:3] = np.cumsum(.01*np.c_[x*np.cos(mid)-y*np.sin(mid),
                                     x*np.sin(mid)+y*np.cos(mid)], axis=0)
    r[:, 3] = .3
    r[:, 10:14] = 45.
    r[1:-100, 14] = .3
    r[0, 9] = 1.
    r[-100:, 9] = 1.
    r[:, 44:56] = np.tile(r[:, 1:4]-[0., 0., .3], 4)
    w = np.zeros((k, 19))
    w[:, 0] = 1.
    return dict(rows=r, write=w, stages=np.full(k+1, 'cts'), ms=np.ones((k, 5)),
                source=np.tile([2, 0, -1, -1, -1, 0, 0], (k, 1)), boot=True,
                boundary=np.zeros(3), prep=np.zeros(5), fault='', attempts=np.array([]),
                trace=np.zeros((k, 39)), mu=np.full(4, .8), stand=np.zeros(12),
                arm0=np.repeat([-.12, 0., -np.deg2rad(34.), np.deg2rad(34.), 0.], [1,1,5,5,2]),
                case=json.dumps(case), plan_hash=sha, history0=np.zeros(237),
                passed=True, status='PASS')


@pytest.fixture
def run(tmp_path):
    for folder in ('src/home_gait', 'plans', 'results', 'logs'):
        (tmp_path/folder).mkdir(parents=True)
    stand = tmp_path/'src/home_gait/loaded_stand.npz'
    np.savez(stand, body=[0., 0., .3], feet=np.tile([0., 0., -.3], (4, 1)),
             joints=np.zeros(12), rpy=np.zeros(3))
    p = tmp_path/'plans/a.json'
    cases = plan()
    p.write_text(json.dumps(cases))
    sha = fingerprint(p)
    for c in cases:
        np.savez(tmp_path/'results'/(c['name']+'.npz'), **raw(c, sha))
    return tmp_path, 'a', 'D2', sha, fingerprint(stand)


def receipt(root):
    f = root/'logs/a.outputs'
    f.write_text(''.join(f'{fingerprint(p)}  results/{p.name}\n'
                         for p in (root/'results').glob('*.npz')))
    return f


def test_real_rescore_and_receipt(run):
    root = run[0]
    f = receipt(root)
    report = gate.audit(*run, fingerprint(f))
    assert report['passed'] == 32 and report['motion_status'] == 'PASS'
    assert list(report['by_direction'].values()) == [4]*8
    json.dumps(report, allow_nan=False)
    f.write_text(f.read_text()+f.read_text().splitlines()[0])
    with pytest.raises(ValueError, match='entry'):
        gate.audit(*run, fingerprint(f))
    (root/'results/WE-350.npz').unlink()
    with pytest.raises(ValueError, match='output set'):
        gate.audit(*run, fingerprint(receipt(root)))


def test_forged_pass_does_not_mask_recovery(run):
    root = run[0]
    f = receipt(root)
    path = root/'results/WE-350.npz'
    data = raw(next(c for c in plan() if c['name']=='WE-350'), run[3])
    data['rows'][80, 7] = 1.
    np.savez(path, **data)
    with pytest.raises(ValueError, match='fingerprint'):
        gate.audit(*run, fingerprint(f))
    r = gate.audit(*run, fingerprint(receipt(root)))
    assert r['motion_status'] == 'FAIL' and r['passed'] == 31
    failed, = (row for row in r['trials'] if row['status']=='FAIL')
    assert failed['reason']=='recovery' and failed['first_violation']==80


def test_role_substitution_and_unexpected_controller():
    cases = plan()
    with pytest.raises(ValueError, match='intervention'):
        gate.validate_plan(cases, 'off')
    for c in cases:
        c.update(robust={'mode':'actor','sha256':'f'*64}, ablate='off')
    gate.validate_plan(cases, 'off')
    with pytest.raises(ValueError, match='intervention'):
        gate.validate_plan(cases, 'candidate')
    cases[0]['robust']['sha256'] = 'e'*64
    with pytest.raises(ValueError, match='mixed'):
        gate.validate_plan(cases, 'off')


def test_empty_scan_reports_incomplete(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr('sys.argv', ['gate', str(tmp_path), 'job', 'D2',
                       '--stand-sha256', 'a'*64, '--plan-sha256', 'd'*64, '--outputs-sha256', 'c'*64])
    assert gate.main() == 2
    assert json.loads(capsys.readouterr().out)['motion_status'] == 'INCOMPLETE'


def test_unconfigured_cts_is_not_d2():
    bare = [dict(name=f'd2-{k}-{n}', key=k, n=n, path='D2', tail=220)
            for k, n in sorted(gate.SLOTS)]
    with pytest.raises(ValueError, match='fixed D2'):
        gate.validate_plan(bare, 'D2')
    routed = [gate.controller(c, 'D2') for c in bare]
    gate.validate_plan(routed, 'D2')
    for c in routed:
        c['reverse_stop']['power'] = 8.
    with pytest.raises(ValueError, match='fixed D2'):
        gate.validate_plan(routed, 'D2')


def test_early_fault_is_measured_failure_not_missing(run):
    root = run[0]
    c = next(c for c in plan() if c['name']=='WE-350')
    data = raw(c, run[3])
    for key in ('rows', 'stages'):
        data[key] = data[key][:81]
    for key in ('write', 'ms', 'trace', 'source'):
        data[key] = data[key][:80]
    data['rows'][-1, 3] = .18
    data['fault'] = 'body_envelope'
    np.savez(root/'results/WE-350.npz', **data)
    r = gate.audit(*run, fingerprint(receipt(root)))
    assert r['motion_status']=='FAIL' and r['aborted']==1 and r['passed']==31
    failed, = (row for row in r['trials'] if row['status']=='FAIL')
    assert failed['fault']=='body_envelope' and failed['ticks']==80
    assert failed['release_loads_n'] is None


def test_unaugmented_route_without_landing_guards_rejected():
    from workbench.research.experiments.go2_repair_routes import fixed
    cases = [fixed(dict(name=f'd2-{k}-{n}', key=k, n=n, film=True, tail=220))
             for k, n in sorted(gate.SLOTS)]
    with pytest.raises(ValueError, match='fixed D2'):
        gate.validate_plan(cases, 'D2')
