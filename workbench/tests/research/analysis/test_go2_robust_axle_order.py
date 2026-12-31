import numpy as np
from workbench.research.experiments.go2_robust_axle_order import select


def test_unique_lighter_foreleg_has_to_improve_support():
    loads=np.array([107.,17.,25.,20.])
    margins=np.array([-.132,.038,-.043,.038])
    assert select(3,2,loads,margins)==1
    mirror=[1,0,3,2]
    assert select(2,3,loads[mirror],margins[mirror])==0
    for i in range(4):
        current=loads.copy()
        current[i]=5.
        assert select(3,2,current,margins)==2
    assert select(3,2,loads,-margins)==2
    assert select(3,2,loads,np.zeros(4))==2
    assert select(3,2,np.array([14.,17.,25.,20.]),np.array([.01,.038,-.043,.038]))==2
    assert select(3,0,loads,margins)==0
    assert select(0,1,loads,margins)==1
