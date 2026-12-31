import numpy as np

from workbench.research.experiments.go2_robust_pair_width import WidthProbe, preload


def sample():
    ref=np.array([[.2,.15,0],[.2,-.15,0],[-.2,.15,0],[-.2,-.15,0]])
    x=np.zeros(52)
    x[12:16]=[30,45,60,58]
    x[40:]=(ref*[1,.9,1]).ravel()
    return x,ref


def test_internal_force_bounds():
    x,ref=sample()
    x[3:6]=[.05,.03,1.7]
    forces,delta=preload(x,x,ref,10)
    np.testing.assert_allclose(forces.sum(0),0.,atol=1.e-12)
    np.testing.assert_allclose(np.cross(x[40:].reshape(4,3),forces).sum(0),0.,atol=1.e-12)
    assert 0<np.max(abs(delta))<=.010000001
    assert np.all(np.linalg.norm(forces,axis=1)<=.1*(x[12:16]-5)+1.e-12)
    assert forces[0,1]>0 and forces[2,1]>0
    prior=x.copy()
    prior[40:]=ref.ravel()
    assert not preload(x,prior,ref,10)[1].any()
    prior=x.copy()
    prior[12]=12
    assert not preload(x,prior,ref,10)[1].any()


def test_only_fresh_after_trailing_edge_before_hold_scoring():
    x,ref=sample()
    obs=np.tile(x,(240,1))
    obs[:10,0]=.8
    clocks=np.tile(np.arange(240)[:,None],(1,4))
    phases=['walk']*10+['settle']*90+['hold']*140
    def changed():
        probe=WidthProbe()
        return [k for k,p in enumerate(phases)
                if probe.step(k,p,obs[:k+1],phases[:k+1],clocks[:k+1],np.zeros(12),ref).any()]
    assert changed()==list(range(107,130))
    clocks[:,0]=0
    assert not changed()
    clocks[:,0]=np.arange(240)
    obs[106,2]=.8
    assert changed()==list(range(204,227))
