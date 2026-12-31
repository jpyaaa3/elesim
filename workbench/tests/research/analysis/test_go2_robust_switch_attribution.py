import numpy as np
import pytest

from workbench.research.analysis.go2_robust_switch_attribution import lifts, segments


def test_delay_free_approval_requires_fresh_bearing():
    rows=np.zeros((10,59))
    rows[:,10:14]=20.
    rows[0,13]=0.
    rows[3,13]=4.
    events=np.array([[1,1,0,0,0,8,1,1,0,20,20],[2,2,1,0,1,8,1,1,20,20,20]],float)
    raw=dict(rows=rows,landing_log=events)
    result=lifts(raw)
    assert result[1]['next_min_N']==4.
    rows[1,13]=3.
    events[0,9:]=3.
    events[0,7]=0.
    events[1,8]=3.
    with pytest.raises(ValueError,match='guard'):
        lifts(raw)
    events[1,7]=0.
    assert all(not x['allowed'] for x in lifts(raw))


def test_command_transitions_and_odd_hold():
    c={'switch':[[3,[0.,0.,1.]]],'n':5}
    targets=np.zeros((225,50))
    targets[2:4,14]=.005
    opts=np.array([[2],[4]])
    raw=dict(robust_targets=targets,rl_options=opts)
    result=segments(c,raw)
    assert [r['choices'] for r in result]==[1,1,0]
    assert [r['active_ticks'] for r in result]==[1,1,0]
    assert result[-1]['ticks']==220
    assert result[1]['carry_ticks']==1


def test_slew_effect_is_distinct_from_repeated_action():
    from workbench.research.analysis.go2_robust_switch_attribution import carry_ticks
    rows=np.zeros((10,50))
    rows[:,2]=.04
    rows[:,14]=.04
    assert carry_ticks(rows,4)==6
    rows[:,14]=np.repeat([.01,.02,.03,.04,.04],2)
    assert carry_ticks(rows,4)==0
