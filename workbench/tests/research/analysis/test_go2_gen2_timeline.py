import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_timeline import join, timing


def test_expiry_grid_and_first_command_mismatch():
    event=dict(t=100, tick=0, seq=7, source="pilot-g2",
               body=dict(command="target", go2_vel=[.8,0.,0.], source="go2_teleop"),
               effective=[[.8,0.,0.],"forward",1,"teleop-forward",None])
    rows=np.zeros((51,31))
    rows[:,21]=1
    rows[:50,18]=.8
    history=np.full((51,10),"",dtype="<U20")
    history[:50,:2]=["forward","teleop-forward"]
    z=dict(rows=rows,history=history,arm=np.zeros((51,18)),output=np.zeros((51,12)))
    trace, mismatch=join(z,dict(events=[event]),"demo")
    assert mismatch==[] and trace[50]["no_refresh_request_end"]
    rows[30,18]=0.
    assert join(z,dict(events=[event]),"demo")[1]==[30]


def test_timing_total_and_tail():
    a=np.array([[1.,2.,3.,4.,10.],[1.,2.,3.,5.,11.]])
    assert timing(a)["cycle"]["over_10ms"]==1
    assert timing(a)["contacts_and_restore"]["maximum"]==5.
    assert timing(a[:0]) is None
    a[-1,-1]=10.
    with pytest.raises(AssertionError):
        timing(a)
