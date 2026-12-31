import importlib
from types import SimpleNamespace
import numpy as np
import pytest

from workbench.research.support.go2_gen2_deadline_front_step import FrontStep, check_trace


@pytest.mark.parametrize("angle", [.55,.85])
def test_forefoot_shift(monkeypatch,angle):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    fk=importlib.import_module("elesim_sim.robot.go2.home_gait.straight_tracking").foot_offsets
    s=SimpleNamespace(omega=np.zeros((1,3)),world_velocity=np.zeros((1,3)),pos=np.zeros((1,3)),
        rpy=np.zeros((1,3)),loads=np.array([[65.,65.,35.,35.]]),
        feet=np.array([[[.2,.1,0.],[.2,-.1,0.],[-.2,.1,0.],[-.2,-.1,0.]]]))
    q=np.repeat([0.,angle,-2*angle],4)
    f=FrontStep()
    for i in range(14):
        s.loads[0,0]=0. if 1<=i<=7 else 65.
        d=f.step(i*2,s,[.8,0.,.8],q)
        if i<2 or i>=12:
            assert not d.any()
        if i==6:
            shift=fk((q+d).reshape(3,4).T)-fk(q.reshape(3,4).T)
            if angle == .55:
                np.testing.assert_allclose(shift[0],[.012,0.,0.],atol=1.e-9)
            else:
                assert np.max(abs(d)) == pytest.approx(.04)
                assert .010 < shift[0,0] < .012 and abs(shift[0,2]) < .0001
            assert not shift[1:].any()
        assert not d.reshape(3,4)[:,1:].any()
    trace=np.array(f.trace)
    check_trace(trace)
    trace[-1,4]=.012
    with pytest.raises(ValueError):
        check_trace(trace)
