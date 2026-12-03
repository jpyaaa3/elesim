import numpy as np

from workbench.research.experiments.go2_stop28_two_landing import TwoLandings
from workbench.research.analysis.go2_stop28_landing_report import contact_order


def test_second_pair_stays_until_first_pair_bears_weight():
    plan=TwoLandings(1)
    feet=np.zeros((1,4,3))
    stand=np.zeros((4,3))
    def tick(t,loads):
        plan.update(np.array([t]),np.zeros(1),np.zeros((1,3)),np.ones(1),np.zeros(1),
                    feet,np.array([loads]),stand,np.zeros((1,2)))
    for t in range(12):
        tick(t,[70,0,0,70])
    assert plan.stage[0]==0
    tick(12,[40,35,2,40])
    tick(13,[40,35,35,40])
    assert plan.stage[0]==0
    before=plan.previous_target.copy()
    tick(14,[40,35,35,40])
    np.testing.assert_allclose(plan.previous_target,before,atol=1e-12)
    assert plan.stage[0]==1
    for t in range(15,30):
        tick(t,[0,75,75,0])
    tick(30,[35,40,40,35])
    tick(31,[35,40,40,35])
    np.testing.assert_array_equal(plan.events,[[14,31]])
    assert plan.support.all()


def test_physical_order_requires_second_pair_to_lift_after_handover():
    first=np.array([True,False,False,True])
    loads=np.full((50,4),50.)
    loads[:8,first]=0.
    loads[18:26,~first]=0.
    assert contact_order(loads,first,[6,15])==(True,True)
    loads[12,~first]=0.
    assert contact_order(loads,first,[6,15])==(False,False)


def test_swing_endpoint_stays_on_floor_under_trunk_roll():
    from scipy.spatial.transform import Rotation
    plan=TwoLandings(1)
    feet=np.array([[[.2,.14,.022],[.2,-.14,.035],[-.2,.14,.05],[-.2,-.14,.022]]])
    pos=np.array([[0.,0.,.34]])
    rot=Rotation.from_euler('xyz',[.15,-.08,.4])
    quat=rot.as_quat()[[3,0,1,2]][None,:]
    for t in range(9):
        target=plan.update(np.array([t]),np.array([.4]),pos,np.array([.8]),np.array([.1]),
                           feet,np.array([[70.,0.,0.,70.]]),np.zeros((4,3)),np.array([[-.7,0.]]),quat)
    pts=rot.apply(target[0,plan.first[0]])+pos
    np.testing.assert_allclose(pts[:,2],.022-.020,atol=1e-12)
