from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_robust_rear_clock import RearClock, RepairFinish, descent


@pytest.mark.parametrize('length',range(12,18))
def test_only_descent_changes(length):
    t=np.arange(length+1)
    raw=.023*np.sin(np.pi*t/length)**2
    new=raw+np.array([descent(k,length) for k in t])
    np.testing.assert_array_equal(new[:length//2+1],raw[:length//2+1])
    assert np.all(np.diff(new[(length+1)//2:])<=1.e-12)
    assert new[-2]==pytest.approx(0.,abs=1.e-12)
    assert new.min()>=-1.e-12 and new.max()<=.023+1.e-12


@pytest.mark.parametrize('age,leg,done,load,expected',[
    (2,2,[],0,True),(2,3,[],0,True),(2,0,[],0,False),(2,2,[3],0,False),
    (2,3,[],6,False),(0,3,[],0,False),(1,3,[],0,False)])
def test_measured_first_hind_only(monkeypatch,age,leg,done,load,expected):
    obj=RearClock.__new__(RearClock)
    obj.leg=leg
    obj.done=done
    obj.step=6
    obj.landing_loads=SimpleNamespace(k=100,stamp=100-age)
    monkeypatch.setattr(RepairFinish,'_place',lambda obj,state: None)
    obj._place(SimpleNamespace(loads=np.full((1,4),load)))
    assert bool(obj.advance)==expected
    assert obj.swing_ticks==12 and obj.step==6
    obj.step+=1
    obj._place(SimpleNamespace(loads=np.full((1,4),10)))
    assert not obj.advance
