import numpy as np
import pytest
from workbench.research.analysis.go2_gen2_leg_authority import continuity


def test_one_writer_one_transition():
    w=np.zeros((12,19))
    w[:,0]=1
    w[8:,1]=1
    s=np.tile([2,0,-1,-1,-1,0,0],(12,1))
    assert continuity(w,s,6)==8
    for target,col,value in ((w,0,0),(w,0,2),(w,1,1),(w,3,1),(s,0,1),(s,6,1)):
        old=target[2,col]
        target[2,col]=value
        with pytest.raises((ValueError,AssertionError,RuntimeError)):
            continuity(w,s,6)
        target[2,col]=old
