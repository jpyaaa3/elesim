"""Signed margins supplement the original gates, including early exits."""
import numpy as np
import pytest

from workbench.research.analysis.go2_robustness_margins import (
    equal_inputs, pair, terminal, tracking,
)


def test_diagnostic_window_does_not_rewrite_pass_or_cancel_leakage():
    u = np.array([-.8, 0., -.8])
    v = np.tile(u, (350, 1))
    v[150:, 1] = .1*np.tile([1, -1], 100)
    v[150:200, 2] *= 1.2
    v[200:250, 2] *= .8
    d = tracking(v, u)
    assert d['tracking'] and d['half_outside_count'] == 2
    assert d['zero_abs_mean_m_s'] == pytest.approx(.1)
    assert d['tracking_gap_pp'] == pytest.approx(10.)
    assert d['half_min_gap_pp'] == pytest.approx(-10.)
    assert tracking(v[:-1], u) == {'tracking': None}


def test_both_signed_tracking_limits_are_inclusive():
    u = np.array([0., -.35, .8])
    v = np.tile(u*[1., .9, 1.1], (350, 1))
    assert tracking(v, u)['tracking']
    v[-1, 2] += .01
    assert not tracking(v, u)['tracking']


def test_revocation_and_short_history_are_distinct():
    ready = np.arange(221) >= 90
    ready[92] = False
    metrics = dict.fromkeys(('speed_mm_s', 'max_xy_mm', 'max_joint_deg'), np.zeros(221))
    metrics['omega_rad_s'] = .081*(~ready)
    loads = np.full((221, 4), 20.)
    out = terminal(ready, {'omega': ~ready}, metrics, loads)
    assert out['revocations'] == 1 and out['revoked_at'] == 92
    assert out['revoked_cause'] == 'omega' and out['declared_omega_gap'] < 0.
    assert out['home_gap_ticks'] == 28 and out['omega100_gap_rad_s'] == .08
    assert 'home_gap_ticks' not in terminal(ready[:-1], {}, {}, loads)


def test_no_extra_timing_slack_after_exact_final_100():
    ready = np.arange(221) >= 121
    metrics = dict.fromkeys(('speed_mm_s', 'max_xy_mm', 'max_joint_deg', 'omega_rad_s'), np.zeros(221))
    out = terminal(ready, {'velocity': ~ready}, metrics, np.ones((221, 4))*10.)
    assert out['home_gap_ticks'] == 0 and out['last_unstable'] == 120


def test_noise_requires_same_prefix_and_model():
    fixed = {k: np.zeros(2) for k in ('state', 'arm0', 'stand', 'history', 'mu', 'gain',
                                      'mass', 'links', 'noise', 'cmd', 'arm_target')}
    inputs = {'fixed': fixed, 'D0': dict(fixed, noise=np.zeros(1))}
    assert equal_inputs(inputs, set(inputs)) == 1
    inputs['D0']['noise'][0] = 1
    with pytest.raises(ValueError, match='noise'):
        equal_inputs(inputs, set(inputs))
    inputs['D0']['mass'] = np.ones(2)
    with pytest.raises(ValueError, match='mass'):
        equal_inputs(inputs, set(inputs))


def test_pair_direction_and_missing_stop_margin():
    d = dict(condition='one', path='fixed', passed=True, complete=True, first_cause='',
             home_gap_ticks=4)
    failed = dict(condition='one', path='test', passed=False, complete=False, first_cause='tilt')
    out = pair(d, failed)
    assert out['loss'] and out['delta'] == -1 and out['delta_home_gap_ticks'] is None
    assert pair(failed, d)['gain']
    with pytest.raises(ValueError):
        pair(d, dict(failed, condition='other'))
