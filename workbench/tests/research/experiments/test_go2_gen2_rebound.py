import numpy as np

from workbench.research.experiments.go2_gen2_rebound import Rebound, wrench


def test_ground_force_and_moment():
    p=np.array([[.2,.15,-.3],[.2,-.15,-.3],[-.2,.15,-.3],[-.2,-.15,-.3]])
    loads=np.array([30.,55.,50.,60.])
    rate=np.array([.01,-.02,.025])
    for mode in (0,1):
        force=wrench(p,loads,mode,rate)
        np.testing.assert_allclose(force.sum(0),100*rate if mode else 0.,atol=1.e-10)
        torque=np.cross(p,force).sum(0)
        np.testing.assert_allclose(torque,rate*[5.,16.,20.] if not mode else 0.,atol=1.e-10)
        bigger=wrench(p,loads,mode,100*rate)
        assert np.all(np.linalg.norm(bigger,axis=1)<=.08*(loads-5)+1.e-10)
        assert not wrench(p,loads*0,mode,rate).any()


def test_landing_only_causal_pulse():
    a=Rebound()
    def step(x,phase="settle",load=40.):
        return a.observe(phase,np.full(4,load),np.zeros(3),np.array([x,0.,0.]))
    assert step(.04,"place_FR") is None
    assert step(.06) is None
    assert step(.07)[0]==0
    assert step(.07,"hold")[1][0]>0
    assert step(.07,"hold",0.) is None
    assert step(.07,"hold") is None
    assert step(.01,"walk") is None and a.kind is None
    assert step(.04) is None
    assert step(-.07) is None


def test_control_is_temporary():
    a=Rebound()
    for x in [.05,.061,.075]+[.075]*26:
        out=a.observe("hold",np.full(4,40.),np.zeros(3),np.array([0.,0.,x]))
    assert a.age==16 and out is None
