from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support.go2_gen2_deadline_side_anchor import align, command


@pytest.mark.parametrize("leg", [0,1])
@pytest.mark.parametrize("load,gap,span,change", [(5.,.006,.051,True),(5.01,.02,.1,False),
                                                 (0.,.005,.1,False),(0.,.02,.05,False)])
def test_only_airborne_diagonal_xy(leg,load,gap,span,change):
    b=SimpleNamespace(leg=leg, done=[3-leg], step=5, swing_ticks=12,
                      anchors=np.zeros((4,3)), targets=np.zeros((4,3)))
    b.targets[leg]=[span,.01,.04]
    s=SimpleNamespace(loads=np.full((1,4),20.),feet=np.zeros((1,4,3)))
    s.loads[0,leg]=load
    s.feet[0,leg,2]=gap
    assert align(b,s) is None
    b.step+=1
    assert (align(b,s) is not None)==change
    assert np.array_equal(b.anchors[:,2],np.zeros(4))
    assert np.array_equal(b.anchors[:,:2],b.targets[:,:2]*change)
    assert b.done==[3-leg] and b.step==6


def test_restore_on_error():
    class Brake:
        floor_return = None
        def _place(self, s):
            return 0
        def command(self, s, tau):
            raise RuntimeError("broken")
    b=Brake()
    with pytest.raises(RuntimeError,match="broken"):
        command(b,None,None,3,[0.,.35,.8],[])
    assert "_place" not in vars(b)
