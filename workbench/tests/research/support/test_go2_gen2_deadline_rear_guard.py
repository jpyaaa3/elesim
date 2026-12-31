from types import SimpleNamespace
import numpy as np
import pytest
from workbench.research.support.go2_gen2_deadline_rear_guard import guard


@pytest.mark.parametrize('leg', [2,3])
@pytest.mark.parametrize('load,pitch,step,held', [
    (15., .04, 0, True), (15.1,.04,0,False), (5.,.035,0,False), (5.,.04,1,False)])
def test_rear_reserve(leg,load,pitch,step,held):
    b=SimpleNamespace(leg=leg,step=step,level=np.zeros(3),phase='place',held_transfers=0)
    s=SimpleNamespace(loads=np.full((1,4),40.),rpy=np.array([[0.,pitch,0.]]))
    s.loads[0,leg^1]=load
    log=[]
    guard(b,s,51,log)
    assert (b.leg is None)==held and b.held_transfers==len(log)==int(held)
    assert b.phase==('transfer' if held else 'place')
