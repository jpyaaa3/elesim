from copy import deepcopy

import numpy as np
import pytest

from workbench.research.analysis.go2_robust_brake_neighbours import match, offset, _hashes


def example():
    c=dict(n=394,boot=True,split='train',suite='E2',group='1',key='AE',name='source',
           robust=dict(explore=3),switch=[],cmd=[0.,.35,-.8],tail=220,train_block=0,
           training_limit=614,train_slot=29,train_budget=76064,train_reserve=False,
           dynamic=False,events=[dict(tick=397)],physical=dict(delay_ticks=dict(arm=[[0,2],[398,1]])))
    c.update(_hashes(c))
    return c


@pytest.mark.parametrize('d',[-2,2])
def test_preserve_absolute_clocks_and_shift_deadline(d):
    c=example()
    original=deepcopy(c)
    test=offset(c,d,'zq03')
    assert c==original and test['n']==394+d
    assert test['windows'][-1]['start']==test['n']+121
    assert test['environment_hash']==c['environment_hash']
    assert 'train_block' not in test and 'training_limit' not in test
    c['dynamic']=True
    with pytest.raises(ValueError):
        offset(c,d,'zq03')


def test_compare_last_state_without_requiring_next_command():
    a={k:np.ones((9,59)) for k in ('arm_target','rl_clock','domain_gyro_noise',
                                   'robust_feedback','write','rl_sensors','rows','domain_force')}
    b=deepcopy(a)
    b['rows'][4,56]=0.
    match(a,b,4)
    b['rows'][4,12]=0.
    with pytest.raises(AssertionError):
        match(a,b,4)
