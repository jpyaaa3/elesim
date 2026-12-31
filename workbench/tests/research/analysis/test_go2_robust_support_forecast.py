import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import leg_angles, LEG_ORDER
from workbench.research.analysis import go2_robust_support_forecast as load
from workbench.research.analysis import go2_robust_toe_forecast as toe


def test_world_velocity_against_central_difference():
    rng=np.random.default_rng(11)
    x=rng.normal(0,.25,52)
    q=np.array([[.1,.8,-1.6]]*4)+rng.normal(0,.1,(4,3))
    dq=x[28:40][LEG_ORDER].reshape(4,3)
    x[16+LEG_ORDER]=q.ravel()
    np.testing.assert_allclose(leg_angles(toe.body_feet(q)),q,atol=1.e-10)
    rotation=Rotation.from_euler('xyz',x[3:6])
    def position(dt):
        r=rotation*Rotation.from_rotvec(dt*x[9:12])
        return r.apply(toe.body_feet(q+dt*dq))[:,2]+x[8]*dt
    dt=1.e-6
    expected=(position(dt)-position(-dt))/(2*dt)
    np.testing.assert_allclose(toe.toe_motion(x),expected,rtol=0,atol=1.e-9)
    x[40:]+=100.
    np.testing.assert_allclose(toe.toe_motion(x),expected,rtol=0,atol=1.e-9)


def test_no_future_or_duplicate_evidence():
    a=np.ones((10,52))
    t=np.tile(np.arange(10)[:,None],(1,4))
    t[6]=5
    def both():
        return (toe.features(a,t,6,1,2),load.features(a[:,12:16],t[:,1],6,1,2))
    initial=both()
    a[7:]=np.nan
    for x,y in zip(initial,both(),strict=True):
        np.testing.assert_array_equal(x,y)
    t[6]=7
    with pytest.raises(ValueError):
        both()


def test_metrics_and_negative_control():
    y=np.array([0,1,0,1])
    assert load.metrics(y,np.full(4,.1))['auc']==.5
    assert load.metrics(y,y)['auc']==1.
    with pytest.raises(ValueError):
        load.fit(np.zeros((4,2)),np.zeros(4))
