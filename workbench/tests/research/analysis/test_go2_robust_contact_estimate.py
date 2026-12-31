import numpy as np
import pytest

from workbench.research.analysis.go2_robust_contact_nonlinear import impact,train,infer


def traces():
    rng=np.random.default_rng(704)
    obs=rng.normal(size=(12,52))
    obs[:,12:16]=rng.uniform(10.,80.,size=(12,4))
    clock=np.repeat(np.maximum(0,np.arange(12)-2)[:,None],4,axis=1)
    write=rng.normal(size=(12,19))
    write[:,1]=1
    return obs,clock,write


def test_estimate_cannot_see_candidate_motor_or_future():
    obs,clock,w=traces()
    ticks=np.array([6,7,8])
    ref=impact(obs,clock,w,ticks)
    for i,t in enumerate(ticks):
        current=impact(obs[:t+1],clock[:t+1],w[:t],np.array([t]))
        np.testing.assert_allclose(ref[i],current[0],atol=1.e-10)
    w[7,7:]+=1.
    assert not np.array_equal(ref[2],impact(obs,clock,w,ticks)[2])


def test_displayed_sample_does_not_double_count_impulse():
    obs,clock,w=traces()
    clock[7]=clock[8]
    obs[8]=obs[7]
    x=impact(obs,clock,w,np.array([8]))
    np.testing.assert_allclose(x[0,:,-5],.01*obs[3:8,12:16].sum(0))


def test_contact_estimate_requires_position_history():
    obs,clock,w=traces()
    w[6,1]=0
    with pytest.raises(ValueError):
        impact(obs,clock,w,np.array([8]))


def test_small_model_reloads_deterministically(tmp_path):
    x=np.random.default_rng(12).normal(size=(128,6))
    model=train(x,(x[:,0]>0).astype(int))
    np.savez(tmp_path/'parameters.npz',**model)
    with np.load(tmp_path/'parameters.npz') as f:
        np.testing.assert_array_equal(infer(x,model),infer(x,f))


def test_placement_veto_keeps_zero_weight_proposal():
    from workbench.research.analysis.go2_robust_contact_estimate import support_only
    phases=np.array(['transfer','place_RL','transfer','place_FR','place_FR','place_RR'])
    a=support_only(phases,np.arange(2,7))
    assert np.where(~a)[0].tolist()==[3]
    assert not a[3,1] and a[3,3]
