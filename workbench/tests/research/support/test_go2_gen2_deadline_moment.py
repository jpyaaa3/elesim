from types import SimpleNamespace
import numpy as np
import pytest
from workbench.research.support import go2_gen2_deadline_moment as m


def sample():
    return SimpleNamespace(rpy=np.zeros((1,3)), loads=np.full((1,4),50.),
        feet=np.array([[[.2,.1,0],[.2,-.1,0],[-.2,.1,0],[-.2,-.1,0]]]),
        pos=np.array([[0.,0.,.3]]), omega=np.zeros((1,3)), world_velocity=np.zeros((1,3)))


@pytest.mark.parametrize('yaw', [0.,1.4,-2.7])
def test_moment_cap(yaw):
    s = sample()
    cal = m.initial(s)
    axis = np.array([np.cos(yaw),np.sin(yaw)])
    s.rpy[0] = [0.,.08,yaw]
    s.feet[0,:,:2] = s.feet[0,:,:2] @ np.array([axis,[-axis[1],axis[0]]])
    s.pos[0,:2] = .185*axis
    s.loads[0] = [90,90,10,10]
    force = np.zeros((4,3))
    force[:2,:2] = 10*axis
    log = m.limit(s,cal,force,1.)
    assert log[-1] == pytest.approx(.5)
    np.testing.assert_allclose(force[:2,:2],np.tile(5*axis,(2,1)))
    s.pos[0,:2] = .21*axis
    assert m.limit(s,cal,force,1.)[-1] == 0.
    assert not force.any()


def test_no_support_no_change():
    s = sample()
    cal = m.initial(s)
    force = np.ones((4,3))
    s.rpy[0,1] = .08
    s.pos[0,0] = .21
    assert m.limit(s,cal,force,1.) is None
    s.loads[0] = [0,90,0,0]
    assert m.initial(s) is None
    assert m.limit(s,cal,force,1.) is None
    assert (force == 1.).all()
