"""Negative controls for raw motor, safety, phase and return evidence."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance_trials as score
from workbench.research.analysis.go2_robust_acceptance_contribution import contrast
from workbench.research.analysis.go2_robust_acceptance_special import pivot_pass


def fixture():
    ref = dict(body=np.array([0., 0., .3]), feet=np.tile([0., 0., -.3], (4, 1)),
               joints=np.zeros(12), rpy=np.zeros(3))
    k = 570
    r = np.zeros((k+1, 59))
    r[:, 0] = np.arange(k+1)
    r[:350, 56:] = [-.8, 0., .8]
    yaw = np.minimum(r[:, 0], 350)*.008
    r[:, 6] = np.rad2deg(yaw)
    mid = (yaw[:-1]+yaw[1:])*.5
    r[1:, 1:3] = np.cumsum(.01*r[:-1, 56, None]*np.c_[np.cos(mid), np.sin(mid)], axis=0)
    r[:, 3] = .3
    r[:, 10:14] = 45.
    r[1:-100, 14] = .3
    r[0, 9] = 1.
    r[-100:, 9] = 1.
    r[:, 44:56] = np.tile(r[:, 1:4]-[0., 0., .3], 4)
    w = np.zeros((k, 19))
    w[:, 0] = 1.
    targets = np.zeros((k, 50))
    targets[:, 0] = np.arange(k)
    c = dict(key='SQ', name='sample', group='boot', path='D2', n=350)
    data = dict(rows=r, write=w, stages=np.full(k+1, 'cts'), ms=np.ones((k, 5)),
                source=np.tile([2, 0, -1, -1, -1, 0, 0], (k, 1)), boot=True,
                boundary=np.zeros(3), prep=np.zeros(5), fault='', attempts=np.array([]),
                trace=np.zeros((k, 39)), mu=np.full(4, .8), stand=np.zeros(12),
                case=json.dumps(c), arm0=np.zeros(14), history0=np.zeros(237),
                servo_gain=np.zeros((0, 12)), robust_targets=targets,
                robust_feedback=np.c_[r[:-1, 56:59], np.zeros((k, 49))],
                robust_phase=np.full(k, 'walk'))
    return ref, c, data


def judge(folder, change=lambda z: None):
    ref, c, z = fixture()
    change(z)
    path = folder/'sample.npz'
    np.savez(path, **z)
    return score.rescore(path, c, ref, 'candidate')


def test_raw_motion_recomputed_not_taken_from_runner_flags(tmp_path):
    a = judge(tmp_path, lambda z: z.update(exit_code=1, passed=False))
    assert a['status'] == 'PASS' and a['stable_tick'] == 121 and a['final_hold'] == 100
    assert a['solver_free'] and a['independent']
    assert a['windows'][0]['ratios'] == pytest.approx([100, 100])
    def revoke(z):
        z.update(exit_code=0, passed=True)
        z['rows'][368, 9] = 1
        z['rows'][368, 14] = 0.
    a = judge(tmp_path, revoke)
    assert a['status'] == 'FAIL' and a['first_violation'] == 369 and a['reason'] == 'stand_revoked'
    assert a['final_hold'] == 100


@pytest.mark.parametrize('count', [1, 49, 50, 99])
def test_only_the_last_ticks_in_stand_cannot_pass(count, tmp_path):
    def late(z):
        z['rows'][-100:-count, 10] = 5.
        z['rows'][-100:-count, 9] = 0.
    a = judge(tmp_path, late)
    assert a['status'] == 'FAIL' and a['reason'] == 'home100'
    assert a['final_hold'] == count and a['first_violation'] == 471


@pytest.mark.parametrize('field', ['submit', 'reuse', 'fallback', 'prep', 'attempts', 'fault', 'tilt', 'recovery'])
def test_fake_solver_independence_and_faults_fail(tmp_path, field):
    def fake(z):
        if field == 'submit':
            z['write'][20, 5] = 1
        elif field == 'reuse':
            z['source'][20, 4] = 19
        elif field == 'fallback':
            z['source'][20, 6] = 1
        elif field == 'prep':
            z['prep'][3] = 1
        elif field == 'attempts':
            z['attempts'] = np.array(['constructor'])
        elif field == 'fault':
            z['fault'] = 'rejected'
        elif field == 'tilt':
            z['rows'][88, 4] = 10.001
        elif field == 'recovery':
            z['rows'][100, 7] = 1
    a = judge(tmp_path, fake)
    assert a['status'] == 'FAIL'


@pytest.mark.parametrize('field', ['last', 'wrong_tick', 'unknown', 'changed_cmd', 'not_standing',
                                   'unreported', 'nan', 'missing_output', 'slew', 'motor', 'feedback'])
def test_unverified_evidence_does_not_become_a_measured_result(tmp_path, field):
    def corrupt(z):
        if field == 'last':
            z['rows'] = z['rows'][:-1]
        elif field == 'wrong_tick':
            z['rows'][42, 0] = 41
        elif field == 'unknown':
            del z['source']
        elif field == 'changed_cmd':
            z['rows'][100, 56] = -.7
        elif field == 'not_standing':
            z['rows'][-1, 10] = 4.
        elif field == 'unreported':
            z['rows'][12, 9] = 1.
        elif field == 'nan':
            z['rows'][12, 1] = np.nan
        elif field == 'missing_output':
            del z['robust_targets']
        elif field == 'slew':
            z['robust_targets'][2, 14] = .012
        elif field == 'motor':
            z['robust_targets'][20, 26] = .01
        else:
            z['robust_feedback'][2, 0] = -.7
    with pytest.raises((ValueError, AssertionError, KeyError)):
        judge(tmp_path, corrupt)


def test_action_must_precede_physical_changes_and_signal_need_not_be_effective():
    _, _, a = fixture()
    _, _, b = fixture()
    assert not contrast(a, b, role='off')['applied']
    a['write'][180, 7] = 1
    a['robust_targets'][180, [14, 38]] = .01
    assert not contrast(a, b, role='off')['applied']
    a['rows'][181, 10] += 1
    r = contrast(a, b, role='off')
    assert r['applied'] and r['next_tick'] and r['first_write'] == 180
    a['rows'][180, 10] += 1
    with pytest.raises(ValueError, match='before motor'):
        contrast(a, b, role='off')
    a['rows'][180, 10] -= 1
    a['robust_targets'][180, 26] = .01
    with pytest.raises(ValueError, match='residual-only'):
        contrast(a, b, role='off')


def test_zero_or_partial_coverage_and_clock_changes():
    ref, c, z = fixture()
    ready = score.measured_stop(z['rows'], ref)
    for change in (dict(n=351), dict(tail=219), dict(gain=1.05),
                   dict(switch=[[300, [0., 0., 0.]]])):
        with pytest.raises(ValueError):
            score.check_condition(c, {**c, **change})
    with pytest.raises(ValueError):
        score.movement(z['rows'], c, ready, windows=[])
    with pytest.raises(ValueError):
        score.stand_window(ready[-219:], 350)
    z['rows'][151:201, 1:3] = z['rows'][150, 1:3]
    _, issues = score.movement(z['rows'], c, ready, windows=[(150, 200), (250, 350)])
    assert (200, 'tracking') in issues


def test_denial_is_not_motion_and_a_bad_residual_cannot_hide_behind_initial_home():
    hold = dict(path='reject', hold250=True, passed=False)
    assert pivot_pass(hold, 'reject')
    assert not pivot_pass(hold, 'candidate')
    h = dict(path='handoff', handoff_ok=True, residual_tracking=True, residual_brake_ok=True,
             stand100=True, residual_error_deg=4., residual_stop_mm=10., mpc_submits=1)
    assert pivot_pass(h, 'handoff')
    for mutation in (dict(residual_tracking=False), dict(residual_error_deg=5.),
                     dict(stand100=False), dict(residual_stop_mm=10.1), dict(mpc_submits=0)):
        assert not pivot_pass({**h, **mutation}, 'handoff')


def test_fault_before_pulse_stays_in_denominator(tmp_path):
    from workbench.research.analysis.go2_robust_acceptance_independent import _motion
    ref, c, z = fixture()
    e = dict(region="body", link="base", point_local_m=[0., .1, 0.], start=100,
             requested_ticks=10, impulse_ns=.5, direction_world=[0., 1., 0.],
             outward_local=[0., 1., 0.])
    c.update(tail=300, gen2_impacts=dict(events=[e], stage=4, trace_substeps=True))
    k = 85
    for key in ("write", "ms", "source", "trace", "robust_targets", "robust_feedback", "robust_phase"):
        z[key] = z[key][:k]
    z.update(case=json.dumps(c), fault="body_envelope", rows=z["rows"][:k+1], stages=z["stages"][:k+1],
             g2_motion=np.column_stack((np.arange(k), np.zeros((k, 2)))), g2_wrench="[]")
    for key in ("g2_impact_pose", "g2_onset_poses", "g2_applied", "g2_cleared", "g2_origin"):
        z[key] = np.empty(0)
    path = tmp_path/"sample.npz"
    np.savez(path, **z)
    result = score.rescore(path, c, ref, "candidate", v2=True)
    assert result["status"] == "FAIL" and result["execution"] == "aborted"
    assert result["impact_delivery"] == dict(planned=1, reached=0, completed=0, recovery_observed=0)
    _motion(z, c, result, ref)
    result["impact_delivery"]["completed"] = 1
    with pytest.raises(ValueError, match="independent impact delivery"):
        _motion(z, c, result, ref)
