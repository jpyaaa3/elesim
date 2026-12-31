"""Verify delay matching, frame conventions, and the direction of effects."""
from copy import deepcopy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis.go2_delay_pairs import body_force, compare_inputs, paired, summary
from workbench.research.experiments.go2_delay_pairs import opposite


def case():
    return dict(name='N-random-X2-D2-AQ', condition='N-random-X2-AQ', split='blind', path='D2',
                group='X', domain='X2', key='AQ', delay=2, n=358, mu=.98, noise_seed=100,
                push=.4, dynamic=True, gain=1.01, event_stop={'damp': 2.25})


def test_opposite_preserves_condition_and_controller():
    a = case()
    original = json.dumps(a, sort_keys=True)
    b = opposite(a)
    assert b['name'] == 'N-delay-X2-D2-AQ'
    assert b['condition'] == a['condition'] and b['delay'] == 1
    assert {key for key in b if a[key] != b[key]} == {'delay', 'name'}
    assert original == json.dumps(a, sort_keys=True)
    assert opposite(dict(a, delay=1))['delay'] == 2


@pytest.mark.parametrize('change', [dict(delay=0), dict(delay=True), dict(delay=3),
                                    dict(correction={}), dict(path='D0'), dict(name='different')])
def test_reject_input_outside_frozen_fixed_draw(change):
    with pytest.raises(ValueError):
        opposite(dict(case(), **change))


def test_force_compare_in_body_axes():
    r = np.zeros((160, 59))
    r[100:110, 4:7] = np.arange(30).reshape(10, 3)
    rotation = Rotation.from_euler('xyz', r[100:110, 4:7], degrees=True)
    force = np.tile([0., -8., 0.], (10, 1))
    pulse = np.c_[np.arange(100, 110), rotation.apply(force)]
    np.testing.assert_allclose(body_force(r, pulse), force, atol=1.e-9)
    with pytest.raises(ValueError):
        body_force(r, pulse[1:])


def inputs():
    old = {k: np.zeros(2) for k in ('state', 'arm0', 'stand', 'history', 'mu', 'gain', 'mass', 'links')}
    old.update(noise=np.zeros((16, 3)), cmd=np.zeros((16, 3)), arm_target=np.zeros((15, 4)),
               sensed=np.zeros((16, 52)), write=np.zeros((15, 12)), rows=np.zeros((16, 59)),
               pulse=np.zeros((10, 3)))
    new = deepcopy(old)
    new['sensed'][2, 0] = 1.
    new['write'][2, 0] = .2
    new['rows'][3, 1] = .1
    return old, new


def test_only_sensor_first_then_motors_then_body():
    old, new = inputs()
    result = compare_inputs(old, new)
    assert result['first_sensor_difference'] == result['first_leg_difference'] == 2
    assert result['first_state_difference'] == 3
    new['rows'][2, 3] = .1
    with pytest.raises(ValueError, match='before delay'):
        compare_inputs(old, new)


@pytest.mark.parametrize('key', ['pulse', 'noise', 'arm_target', 'gain', 'state'])
def test_changed_plant_or_forcing_rejected(key):
    old, new = inputs()
    new[key].flat[-1] += .01
    with pytest.raises(ValueError):
        compare_inputs(old, new)


def test_order_is_delay_and_not_which_file_was_first():
    a = dict(name='a', condition='X1-WQ', domain='X1', key='WQ', initial_sha256='abc',
             delay_ms=20, source='frozen', passed=False, first_cause='home100',
             home_gap_ticks=-3, tracking=True, stand=True, complete=True)
    b = dict(a, name='b', delay_ms=10, source='opposite', passed=True, first_cause='',
             home_gap_ticks=7, home=True)
    out = paired(a, b)
    assert out == paired(b, a)
    assert out['improved_at_10'] and not out['lost_at_10']
    assert out['home_gap_ticks_10_minus_20'] == 10
    worse = paired(dict(a, condition='X1-WE', delay_ms=10), dict(b, condition='X1-WE', delay_ms=20))
    assert worse['lost_at_10'] and worse['original_ms'] == 10
    overall, x1, *_ = summary([out, worse])
    assert x1['matched'] == 2 and x1['planned'] == 8 and overall['planned'] == 32
    assert x1['passed_10'] == x1['passed_20'] == 1
    assert x1['improved_at_10'] == x1['lost_at_10'] == 1
    assert json.loads(x1['first_cause_20']) == {'home100': 1}
    with pytest.raises(ValueError):
        paired(a, dict(b, initial_sha256='changed'))
