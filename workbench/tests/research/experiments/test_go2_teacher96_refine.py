import numpy as np
import pytest
from workbench.research.experiments import go2_teacher96_refine as r


def test_three_knot_ramp_and_even_decision():
    knots=np.ones((3,6))
    knots[1]=-1
    cmd=r.commands(knots)
    assert cmd.shape==(24,9)
    assert not cmd[1::2].any() and not cmd[:,6:].any()
    np.testing.assert_allclose(cmd[[6,14,22],:6],knots*r.LIMITS[:6])
    with pytest.raises(ValueError):
        r.commands(knots*2)


def test_fixed_proposal_checks_only_delivered_restart_prefix(tmp_path):
    from workbench.research.experiments import go2_teacher96_scale as study
    obs=np.zeros((500,52))
    obs[392:449,:3]=[-.8,0.,.8]
    obs[447:449,[12,15]]=40.
    phase=np.full(len(obs),"walk")
    study.onset(obs,phase)
    obs[449:,:]=np.nan
    study.onset(obs,phase)
    obs[447,12]=0.
    with pytest.raises(ValueError,match="support"):
        study.onset(obs,phase)
    f=tmp_path/"altered.json"
    f.write_text("{}")
    with pytest.raises(ValueError,match="proposal"):
        study.proposal(f)


def test_search_uses_antithetic_noise_and_explicit_mean():
    trials=[]
    def cost(g,i,x):
        trials.append((g,i,x.copy()))
        return np.sum((x-.4)**2)
    best=r.search(np.zeros((3,6)),cost)
    assert len(trials)==99 and best[0]<cost(0,0,np.zeros((3,6)))
    assert best[0]==min(np.sum((k-.4)**2) for g,i,k in trials)
    assert [i for g,i,_ in trials[:33]]==list(range(33))
    np.testing.assert_allclose(trials[2][2],-trials[17][2])
    assert r.search(np.zeros((3,6)),lambda g,i,x:np.inf) is None


def test_short_cost_ignores_later_states_and_denies_unexpected_reversals():
    t=r.BEGIN+r.HORIZON
    z=dict(rows=np.zeros((t+8,59)),arm_target=np.zeros((t+7,4)),fault="lost_support",
           domain_contacts=np.array([[t+1,1,2]]),
           gen2_material=np.ones((t+7,4)),g2_applied=np.zeros(0),domain_force=np.zeros(0),
           robust_phase=np.full(t+7,"walk"),write=np.ones((t+7,19)),robust_targets=np.zeros((t+7,50)))
    z["rows"][:,3]=.3
    z["rows"][:,56]=.8
    original=r.score(z)
    assert original and not r.score(dict(z,rows=z["rows"][:t+1]))
    assert not r.score(dict(z,domain_contacts=np.array([[t,1,2]])))
    z["rows"][t+1:,4]=60.
    assert r.score(z)==original
    z["rows"][t-1,4]=16.
    assert r.score(z) is None
    z["arm_target"][t-1,0]=.1
    with pytest.raises(ValueError):
        r.score(z)
