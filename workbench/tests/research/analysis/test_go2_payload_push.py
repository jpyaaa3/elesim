"""A push is the only difference between the two members of each payload pair."""
from copy import deepcopy

import numpy as np
import pytest

from workbench.research.analysis.go2_payload_push import first_change, pulse
from workbench.research.experiments.go2_payload_push import KEYS, draws, paired


def test_physical_registration():
    demo = list(draws())
    assert demo == list(draws()) and len({c['condition'] for c in demo}) == 16
    assert len({c['mu'] for c in demo}) == len(KEYS)
    for k in KEYS:
        a, b = sorted([c for c in demo if c['key'] == k], key=lambda c:c['push'])
        assert a['push'] == 0 < b['push'] <= .5
        assert a == dict(b, push=0., condition=a['condition'])
        assert a['domain'] == 'H4' and a['delay'] in (1, 2)


@pytest.mark.parametrize('lateral', ('load', 'landing', 'damped', None))
@pytest.mark.parametrize('forward', ('brake', 'steer', 'both', None))
def test_combination_respects_command_and_does_not_read_physics(lateral, forward):
    choice = dict(lateral=lateral, forward=forward, arm='both')
    for case in draws():
        before = deepcopy(case)
        base, combined = paired(case, choice)
        assert case == before
        assert all(base[k] == combined[k] == v for k, v in case.items())
        assert base['scales']==combined['scales']
        assert 'arm_settle' not in base and combined['arm_settle']['mode']=='both'
        assert bool(combined.get('lateral_support')) == bool(case['key'][0] in 'AD' and lateral)
        assert bool(combined['event_stop'].get('front_pair')) == bool(
            case['key'][0]=='W' and forward in ('brake','both'))
        assert bool(combined['joint_response'].get('trim_yaw')) == bool(
            case['key'][0]=='W' and forward in ('steer','both'))
        assert first_change(combined) in (0, case['n'], case['n']+24)
        assert list(paired(case, dict.fromkeys(choice))) == [base]


def test_pulse_checks_identical_sensor_prefix_on_early_termination():
    a = dict(domain_gyro_noise=np.zeros((123,3)), rows=np.zeros((123,59)),
             write=np.zeros((122,19)), domain_force=np.empty((0,4)))
    for name in ('arm0', 'stand', 'mu', 'history0', 'servo_gain'):
        a[name] = np.zeros(4)
    b = deepcopy(a)
    b['domain_force'] = np.c_[np.arange(100,110),np.tile([0.,5.,0.],(10,1))]
    b['domain_gyro_noise'] = b['domain_gyro_noise'][:115]
    b['rows'] = b['rows'][:115]
    b['rows'][101,15]=.01
    assert pulse(a,b)['response_in_requested_direction']
    b['write'][100,1] = 1.
    with pytest.raises(AssertionError):
        pulse(a,b)
    b['rows']=b['rows'][:100]
    assert pulse(a,b)['response_in_requested_direction'] is None
