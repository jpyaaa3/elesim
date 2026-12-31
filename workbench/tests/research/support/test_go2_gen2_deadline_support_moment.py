import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_support_moment as control


def sample():
    x = np.zeros(52)
    x[3:6] = [.04, .09, .75]
    x[9:12] = [.2, .32, -.3]
    x[12:16] = [75., 53., 35., 23.]
    x[20:24] = .79
    x[24:28] = -1.76
    return x


def compute(x, sign=1., previous=None):
    return control.effort(x, x[12:16], np.zeros(12), np.zeros(12) if previous is None else previous, sign)


def test_couple_and_slew():
    x = sample()
    delta, ground, moment = compute(x)
    rotation, feet, _ = control.geometry(x[3:5], x[16:28])
    up = rotation.apply([0., 0., 1.])
    err = rotation.apply(x[9:12])[:2] + np.array([-up[1], up[0]])/.08
    assert err@moment < 0. and abs(ground.sum()) < 1.e-10
    assert 0. < np.abs(delta).max() <= .00500000001
    np.testing.assert_allclose(np.cross(feet, np.outer(-ground,[0.,0.,1.])).sum(0), [*moment,0.], atol=1.e-12)
    assert np.all(abs(ground) <= .06*(x[12:16]-7.)+1.e-12)
    for a, b in zip((delta,ground,moment),compute(x,-1)):
        np.testing.assert_allclose(a, -b)
    for a, b in zip((delta,ground,moment),compute(x, previous=np.full(12, .009))):
        assert np.abs(b).max() < np.abs(a).max()
        np.testing.assert_allclose(b, a*.001/np.abs(delta).max(), atol=1.e-12)


def test_two_foot_rank_and_release():
    x = sample()
    x[12:16] = [65., 3., 7., 101.]
    _, force, moment = compute(x)
    assert force[0] and not force[1:3].any() and force[3]
    _, feet, _ = control.geometry(x[3:5],x[16:28])
    assert abs(moment @ (feet[0]-feet[3])[:2]) < 1.e-12
    _, f, _ = control.effort(x,np.array([124.,3.,7.,101.]), np.zeros(12), np.zeros(12), 1.)
    assert not f.any()
    x[12] = 0.
    assert not compute(x)[0].any()


@pytest.mark.parametrize("u", [[0., 0., 0.],[-.8,0.,.8],[0.,.35,0.],[.8,.35,.8],[.8,0.,0.]])
def test_other_stops_unchanged(u):
    assert not control.eligible(u)


def test_repeat_and_replay_without_privileged_observations():
    c = control.SupportMoment("moment-damp")
    obs = np.tile(sample(), (58, 1))
    phase = np.full(58, "decel", dtype="U12")
    phase[[0,25,26,27,28,29,30,31]] = "walk"
    obs[0,:3] = [0., .35, .8]
    obs[25:32,:3] = [.8, 0., -.8]
    phase[56:] = "place_FL"
    out = np.zeros((58,50))
    out[:,0] = np.arange(58)
    out[56:,1] = 1
    for i, x in enumerate(obs):
        out[i,26:38] = c.apply(i,phase[i],bool(out[i,1]),x,np.zeros(12),np.zeros(12))
    active = np.flatnonzero(np.asarray(c.log).any(axis=1))
    np.testing.assert_array_equal(active, np.r_[2:24,32:54])
    z = dict(robust_feedback=obs, robust_phase=phase, robust_targets=out,
             cts_moment_ground=np.asarray(c.forces), cts_swing_step=np.asarray(c.steps),
             cts_swing_extra=np.asarray(c.log), cts_swing_base=np.asarray(c.bases))
    args = dict(scene=0, split="screen"), z, ("moment-damp", set(range(16)))
    obs[:,5:9] += 33.
    obs[:,28:] -= 10.
    control.verify(*args)
    z["cts_moment_ground"][2,1] += .1
    with pytest.raises(ValueError,match="records"):
        control.verify(*args)
