"""The hinds' static reach must be independent of any subsequent safety event."""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def rise(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_rise
    return go2_gen2_deadline_rise


@pytest.mark.parametrize("gaps,expected", [([],10),([0,3,12],140),([22],240),([23],None)])
def test_trailing_start(rise,gaps,expected):
    mask = np.ones(24,dtype=bool)
    mask[gaps] = False
    assert rise.cohort.trailing_start(mask)==expected


@pytest.mark.parametrize("bad",[np.ones(24),np.ones(25,dtype=bool),np.zeros((24,2),dtype=bool)])
def test_trailing_start_rejects_other_clocks(rise,bad):
    with pytest.raises(ValueError):
        rise.cohort.trailing_start(bad)


def test_translation_and_attitude_do_not_change_the_foot_goal(rise):
    before = np.array([0,0,0,.31,2.,5.])
    after = np.array([0,0,0,.35,-4.,11.])
    q = np.array([[0.,.7,-1.4],[0.,.7,-1.4],[.1,.8,-1.65],[-.1,.75,-1.75]])
    record = rise.static(before,after,q)
    for part,z,axis in (("grid",.35,after),("z",.31,after),("angle",.35,before),("both",.31,before)):
        _, grid = rise.cohort.entry.lowest(z,rise.up(axis),q)
        np.testing.assert_allclose(record[part],1000.*grid[2:],rtol=0.,atol=1.e-12)
    assert np.all((record["grid"]-record["lower"])<.06)
    assert np.all(record["grid"]>record["lower"])
    assert record["dz"] == pytest.approx(40.)
    assert rise.timing(None)=="–" and rise.timing(0)=="240" and rise.timing(7)=="310"


def test_sample_uses_last_pre_handoff_torque_target_and_measured_link_clock(rise,monkeypatch):
    t = 10
    rows = np.zeros((40,59))
    rows[:,0] = np.arange(len(rows))
    rows[t,3],rows[t+24,3] = .31,.34
    y = np.zeros((39,50))
    q = np.arange(12,dtype=float).reshape(3,4).T/30.
    y[t+23,26:38] = q.T.ravel()
    y[t+24,26:38] = np.nan
    monkeypatch.setattr(rise,"center",lambda z,x: x[:,:3]+np.arange(len(x))[:,None]*.001)
    obs = rise.sample({"rows":rows,"robust_targets":y,"robust_feedback":np.zeros((39,52))},t)
    np.testing.assert_allclose(obs["grid"],rise.static(rows[t],rows[t+24],q)["grid"])
    assert obs[-3]==pytest.approx(-3.) and obs[8]==pytest.approx(8.)
    rows[t-1,0] -= 1
    with pytest.raises(ValueError):
        rise.sample({"rows":rows,"robust_targets":y,"robust_feedback":np.zeros((39,52))},t)


def test_opportunity_uses_delivered_history_and_global_even_clock(rise):
    f = np.zeros((50,52))
    f[:,8] = .1
    f[:,[12,15]] = 7.1
    assert rise.available(f,11)==10
    assert rise.available(f,12)==0
    f[11,15] = 7.
    assert rise.available(f,12)==20
    f[12:21:2,8] = 0.
    assert rise.available(f,12) is None
    f[20,8] = .3
    assert rise.available(f,12)==80
    f[19,15] = 6.
    f[19,14] = 9.
    assert rise.available(f,12) is None
    f[21:] = np.nan
    assert rise.available(f,12) is None


def test_vertical_force_budget_sign_contact_and_constant_acceleration(rise):
    from workbench.research.analysis import go2_gen2_deadline_lift_budget as budget
    j = np.zeros((8,4,3))
    j[:,:,1] = [.2,-.2,.2,-.2]
    dq = np.zeros_like(j)
    dq[:,:,1]=.01
    loads = np.tile([12.,12.,5.,6.],(8,1))
    # Positive J has .03 rad left, negative J has .05. Last leg is load limited.
    np.testing.assert_allclose(budget.effort(j,dq,loads),3.+5.+0.+1.)
    np.testing.assert_allclose(budget.equivalent(np.full(8,10.),20.),[.04,1.6])
    dq[0,0,0] = .041
    with pytest.raises(ValueError):
        budget.effort(j,dq,loads)


def test_jacobian_is_foot_height_derivative(rise):
    from workbench.research.analysis import go2_gen2_deadline_lift_budget as budget
    q = np.array([[[.1,.7,-1.5]]*4])
    axis = np.array([[0.,0.,1.]])
    j = budget.jacobian(q,axis)
    for i,eps in enumerate(np.eye(3)*1.e-6):
        height = rise.cohort.entry.feet(q+eps)-rise.cohort.entry.feet(q-eps)
        np.testing.assert_allclose(j[:,:,i],height[:,:,2]/2.e-6,atol=1.e-9)
