import numpy as np
import pytest

from workbench.research.analysis import go2_teacher96_horizon as horizon


def episode():
    obs=np.zeros((24,52))
    obs[:,12:14]=60.
    support=obs[:,12:16]>5.
    normal=np.zeros((2,12,4))
    normal[:,:,:2]=30.
    return obs,np.full(24,"walk"),support,support[::2].copy(),normal


def test_odd_transient_invalidation_and_distinct_force_impulses():
    x,phase,mask,plan,normal=episode()
    x[3,12]=0.
    mask[3:5,0]=False
    item=horizon.inspect(x,phase,mask,plan,normal)
    assert item["support"]==item["load"]==item["plan"]==3
    assert item["decisions"]==2
    group=horizon.summarize([item])
    assert group["low_unloaded"]==pytest.approx(1/48)
    assert group["high_unconfirmed"]==pytest.approx(2/48)


def test_command_can_cancel_without_changing_support():
    x,phase,mask,plan,normal=episode()
    x[1:,1]=.35
    state=horizon.inspect(x,phase,mask,plan,normal)
    assert state["support"]==24 and state["plan"]==state["decisions"]==1
    assert state["high_unloaded_ns"]==0
    plan[1,0]=False
    with pytest.raises(ValueError):
        horizon.inspect(x,phase,mask,plan,normal)
