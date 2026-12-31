import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.analysis.go2_robust_stand_geometry import bound, decompose


def test_projection_lower_bound_and_rotation_invariance():
    target=np.array([[.2,.15,0.],[.2,-.15,0.],[-.2,.15,0.],[-.2,-.15,0.]])
    actual=target.copy()
    actual[0,1]-=.028
    world=Rotation.from_euler('xyz',[.2,-.1,.8]).apply(actual)+[1.,2.,3.]
    result,names=bound(np.stack([target,actual,world]),target)
    np.testing.assert_allclose(result,[0.,14.,14.],atol=1e-10)
    assert names[1:]==['FL-FR','FL-FR']


def test_fixed_feet_trunk_displacement_and_late_contact():
    target=np.array([[.2,.15,0.],[.2,-.15,0.],[-.2,.15,0.],[-.2,-.15,0.]])
    r=np.zeros((122,59))
    r[:,10:14]=45.
    r[98,10:14]=0.
    r[:,44:56]=target.ravel()
    r[120:,1]=.012
    g=decompose(r,dict(feet=target))
    assert g['load']==g['all_loaded']==99
    np.testing.assert_allclose([g['terms']['translation'],g['lower'],g['foot_motion']],[12.,0.,0.])


def test_span_trigger_uses_two_fresh_unloaded_samples():
    from workbench.research.analysis.go2_robust_span_flight import signals
    phases=['place_FL']*3+['place_FR']*4
    clock=np.repeat(np.arange(7)[:,None],4,axis=1)
    clock[5]=clock[4]
    ref=np.array([[.2,.15,0.],[.2,-.15,0.],[-.2,.15,0.],[-.2,-.15,0.]])
    obs=np.zeros((7,52))
    obs[:,12:16]=45.
    obs[:,40:]=ref.ravel()
    obs[3:,13]=0.
    obs[3:,44:46]=[-.10,.01]
    events=list(signals(phases,obs,clock,ref))
    assert len(events)==1 and events[0]['k']==6 and events[0]['pair']=='FL-FR'
    assert not list(signals(phases[:6],obs[:6],clock[:6],ref))
