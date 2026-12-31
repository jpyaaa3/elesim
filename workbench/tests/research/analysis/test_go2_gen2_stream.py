import numpy as np
import pytest
from workbench.research.analysis.go2_gen2_stream import measure


def example():
    n=300
    r=np.zeros((n,31))
    r[:,0]=np.arange(n)
    r[:,4]=1.
    r[:,14:18]=48.
    r[:50,18]=.8
    r[:,21:23]=1.
    h=np.full((n,10),"",dtype="U32")
    h[:50,0]="forward"
    h[:,5]="mpc"
    h[:20,5]="home"
    h[:,8]="stand"
    case=dict(gen2_stream=dict(steps=n,events=[dict(tick=0,effective=[[.8,0.,0.],"forward"])]))
    return dict(rows=r,history=h,arm=np.zeros((n,18)),output=np.zeros((n,12)),
                solver=np.asarray("{}"),stance=np.ones((n,37))),case


def test_excludes_fault_latch_and_counts_handover():
    z,c=example()
    z["rows"][25:,23]=1
    z["stance"][-5,0]=0
    result=measure(z,c)
    assert result["healthy_writers"]=={"home":20,"mpc":5}
    assert result["first_fault"]==25 and result["final_stand_ticks"]==4
    assert result["transitions"]==[dict(k=20,writer="mpc",ms=0.)]


def test_reject_altered_effective_velocity():
    z,c=example()
    z["rows"][0,18]=0.
    with pytest.raises(ValueError):
        measure(z,c)
