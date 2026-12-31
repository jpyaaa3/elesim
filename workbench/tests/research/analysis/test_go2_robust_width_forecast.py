import numpy as np
from workbench.research.analysis.go2_robust_width_forecast import geometry, remaining


def state():
    ref=np.array([[.2,.15,0],[.2,-.15,0],[-.2,.15,0],[-.2,-.15,0]])
    obs=np.zeros((160,52))
    obs[:,12:16]=40
    obs[:,40:]=(ref+[4.,-3.,.3]).ravel()
    return obs,np.tile(np.arange(160)[:,None],(1,4)),['hold']*160,ref


def test_geometry_rejects_translation_and_stale_load():
    obs,clock,p,ref=state()
    assert not geometry(obs,clock,p,ref,10)
    obs[:,40:]=(ref*[1.07,1.,1.]).ravel()
    hit=geometry(obs,clock,p,ref,10)
    assert hit[0][0]==97 and hit[-1][0]==119
    clock[:,1]=0
    assert not geometry(obs,clock,p,ref,10)


def test_width_projection_uses_only_history():
    obs,clock,p,ref=state()
    for k in range(9):
        obs[k,41]-=.02*np.exp(-k*.03)
        obs[k,44]+=.02*np.exp(-k*.03)
    obs[9:]=np.nan
    np.testing.assert_allclose(remaining(obs,clock,ref,8,12),[40*np.exp(-.6),0],atol=1.e-9)
    clock[:,0]=0
    assert remaining(obs,clock,ref,8,12) is None


def test_guard_rebases_clock_and_preserves_wrench():
    from workbench.research.experiments.go2_robust_shape_guard import ShapeProbe, internal
    obs,clock,p,ref=state()
    obs[:,40:]=(ref*[1.07,.95,1.]+[4.,3.,.1]).ravel()
    force,delta=internal(obs[0],ref,109)
    assert 0<abs(delta).max()<=.01000001
    np.testing.assert_allclose(force.sum(0),0.,atol=1.e-11)
    np.testing.assert_allclose(np.cross(obs[0,40:].reshape(4,3),force).sum(0),0.,atol=1.e-11)
    probe=ShapeProbe()
    obs[:30,0]=.8
    for k in range(len(obs)):
        probe.step(k,p[k],list(obs[:k+1]),p[:k+1],list(clock[:k+1]),np.zeros(12),ref)
    assert [x[0] for x in probe.log]==list(range(135,150))
