import numpy as np
import pytest

from workbench.research.analysis.go2_robust_repeat_switch import segments


def test_switch_on_odd_tick():
    command = np.array([[.8,0,.8]]*3 + [[.8,0,0]]*3)
    targets = np.zeros((6,50))
    ids = np.full((3,7),-1)
    ids[:2,2] = [0,1]
    options = np.array([[0,2,1,0],[2,2,1,1]])
    held = dict(rl_options=options, rl_index=ids, robust_policy_raw=np.full((6,12),.001),
                robust_targets=targets)
    raw = dict(robust_targets=targets, robust_feedback=command)
    a,b = segments(raw,held)
    assert a['choices']==[0,2] and b['odd_hold_rad']==.001 and not b['choices']
    ids[2,2] = 1
    with pytest.raises(ValueError,match='old decision'):
        segments(raw,held)
