import numpy as np
from workbench.research.experiments.go2_robust_load_order import select
from workbench.research.experiments.go2_robust_retention import vertical, margin
from workbench.research.experiments.go2_repair_finish import _reaction_torque


def test_select_keeps_high_load_on_low_side_and_mirrors():
    loads=np.array([101.,29.,54.,73.])
    assert select(3,0,-.12,loads)==1
    assert select(2,1,.12,loads[[1,0,3,2]])==0
    assert select(3,0,.12,loads)==0
    assert select(3,0,-.06,loads)==0
    assert select(2,0,-.12,loads)==0
    loads[1]=5.
    assert select(3,0,-.12,loads)==0
    loads[1]=47.
    assert select(3,0,-.12,loads)==0


def test_vertical_force_and_contact_delay():
    q=np.repeat([.1,.8,-1.5],4)
    kp=np.full((4,3),90.)
    f=np.zeros((4,3))
    f[:,2]=[-55.,-60.,-40.,-45.]
    pose=np.zeros(3)
    pre=_reaction_torque(q.reshape(3,4).T,f)/kp
    np.testing.assert_allclose(vertical(q,pose,pre,kp),-f[:,2])
    approved=[33,31,30,0,1,8,1,1,80.,40.,10.]
    np.testing.assert_allclose(margin(q,pose,pre,kp,approved),[45.,5.,-.275*45])
    approved[7]=0
    assert margin(q,pose,pre,kp,approved) is None
