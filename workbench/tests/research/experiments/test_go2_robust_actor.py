"""Actor, option credit assignment and realistic negative controls."""
import numpy as np
import pytest

from workbench.research.experiments.go2_robust_actor import Actor, SHAPE, save, read
from workbench.research.experiments.go2_robust_control import RobustControl
from workbench.research.experiments.go2_robust_reward import reward, labels
from workbench.tests.research.experiments.test_go2_robust_control import sample


def initial(tmp_path):
    path = tmp_path/"actor.npz"
    return dict(mode="actor", path=str(path), sha256=save(path, np.zeros(SHAPE), np.zeros(SHAPE)))


def execute(spec, release=51):
    s = sample()
    c = RobustControl(spec, s.feet[0].copy())
    s.omega[0, 2] = .1
    s.world_velocity[0, 0] = .5
    s.feet[0, 1, 0] += .004
    for k in range(150):
        phase = ("walk" if k < release else "decel" if k < 76 else
                 "place_FL" if k < 90 else "settle" if k < 100 else "hold")
        u = [.8, 0., -.8] if k < release else [0., 0., 0.]
        c.actor.observe(k, max(0, k-2), np.zeros(12), np.zeros(12))
        c.target(k, s, u, np.zeros(12), k >= 76, phase)
    return c.export()


def test_checkpoint_sealed_and_zero_exact(tmp_path):
    spec = initial(tmp_path)
    r = execute(spec)
    assert not np.any(r["robust_targets"][:, 2:26])
    assert set(range(SHAPE[0])) == set(r["rl_options"][:, 1])
    assert np.all(r["rl_index"][50:] == -1)
    with pytest.raises(ValueError):
        read(spec["path"], "0"*64)
    with pytest.raises(ValueError):
        Actor(dict(spec, release_tick=120))


def test_opposite_noise_and_causal_release(tmp_path):
    spec = dict(initial(tmp_path), noise=128, sigma=.25)
    a, b, c = execute(spec), execute(dict(spec, sign=-1)), execute(spec, release=68)
    np.testing.assert_array_equal(a["rl_options"][:, 2], -b["rl_options"][:, 2])
    np.testing.assert_array_equal(a["robust_targets"][:51], c["robust_targets"][:51])
    targets = a["robust_targets"][:, 14:26]
    assert np.max(abs(np.diff(targets, axis=0))) <= .010000001
    assert np.max(abs(targets)) <= .04 and np.any(targets[52:98])
    assert not np.any(targets[110:])
    assert not np.any(a["rl_sensors"][:, 1] > np.arange(len(targets)))


def trajectory():
    r = np.zeros((151,59))
    r[:, 0] = np.arange(len(r))
    r[:, 1] = np.minimum(50, r[:, 0])*.008
    r[:, 10:14] = 45.
    r[0, 9] = 1.
    r[51:, 9] = 1.
    r[:50, 56] = .8
    return r


def score(r, fault="", truncated=False):
    return reward(r, np.full((len(r),4), .2), np.zeros((len(r)-1,50)),
                  fault=fault, horizon=150, truncated=truncated)


@pytest.mark.parametrize("problem", ["static","drag","slow","late","revoke","fault","turn"])
def test_reward_cheats(problem):
    r = trajectory()
    optimal = score(r).sum()
    if problem == "fault":
        assert score(r[:31], fault="lost_support").sum() < optimal
        return
    if problem == "static":
        r[:, 1] = 0
    if problem == "drag":
        r[:, 44] = r[:, 1]
    if problem == "slow":
        r[:, 1] *= .81
    if problem == "late":
        r[51:61, 9] = 0.
    if problem == "revoke":
        r[76, 9] = 0.
    if problem == "turn":
        r[:, 6] = r[:, 0]
    assert score(r).sum() < optimal


def test_fixed_tail_credit_including_reexit(tmp_path):
    z = execute(dict(initial(tmp_path), sigma=.3, noise=31), release=50)
    r = trajectory()
    def target():
        return labels(z["rl_options"], z["rl_index"], r, score(r), fault="")
    a = target()
    r[131, 9] = 0.
    b = target()
    assert np.all(b["advantage"] < a["advantage"])
    assert not b["terminal"][b["start"]==50].any()
    assert b["terminal"][-1] and not b["failure"].any()
    x = labels(z["rl_options"], z["rl_index"][:60], r[:121], score(r[:121], truncated=True),
               fault="", truncated=True, bootstrap=2.)
    assert not x["terminal"].any() and x["timeout"][-1]


@pytest.mark.parametrize("role", ["off","off_walk","off_prebrake","off_decel","off_land"])
def test_phase_mask_only_sees_registered_tick(role, tmp_path):
    from workbench.research.experiments.go2_robust_control import Intervention
    from workbench.research.analysis.go2_robust_acceptance_trials import masked_requests
    # Delay may make a contact switch fall on an odd tick.
    release = 73
    gate = Intervention(role, release)
    path = tmp_path/"fixed.npz"
    sha = save(path, np.full(SHAPE,.1), np.zeros(SHAPE))
    spec = dict(mode="actor", path=str(path), sha256=sha)
    s = sample()
    c = RobustControl(spec, s.feet[0].copy(), intervention=gate)
    s.world_velocity[0, 0] = .4
    s.omega[0, 2] = .05
    for k in range(177):
        u = [.8, 0., -.8] if k < release else [0., 0., 0.]
        phase = "walk" if k<release else "decel" if k<99 else "settle" if k<115 else "hold"
        c.actor.observe(k,k,np.zeros(12),np.zeros(12))
        c.target(k,s,u,np.zeros(12),k>=99,phase)
    d = c.export()
    requested, affected = masked_requests(d["robust_policy_raw"], d["robust_targets"], release, role)
    np.testing.assert_array_equal(requested, d["robust_targets"][:, 2:14])
    assert len(affected) > 0
    assert bool(d["robust_targets"][:,14:26].any()) == (role != "off")


@pytest.mark.parametrize("ch", [0,1,2,3,4,5,6])
def test_discrete_motor_bases_with_paired_returns(tmp_path, ch):
    from workbench.research.experiments.go2_robust_binary import save as binary_save, improve, credit
    path = tmp_path/"binary.npz"
    w = np.zeros(SHAPE)
    sha = binary_save(path,w,w)
    results = []
    for sign in [1,-1]:
        import json
        spec = dict(mode="binary", path=str(path), sha256=sha, noise=123, explore=ch, sign=sign)
        z = execute(spec, release=50)
        z.update(rows=trajectory(), knee_z=np.full((151,4),.2), boot=True, prep=np.zeros(5),
                 attempts=[], fault="", write=np.column_stack((np.ones(150),np.zeros((150,18)))))
        c = dict(n=50, tail=100, robust=spec)
        z["case"] = json.dumps(c)
        data = credit(z,w,w)
        assert len(data["experiment"])==1
        j = int(data["experiment"][0])
        assert (z["rl_options"][j,2]==1.) == bool(np.any(z["robust_targets"][:,14:26]))
        results.append((c,data))
    delta, value, stats = improve(results, w, w)
    assert stats[ch,0]==1. and np.linalg.norm(value[ch])>0
    assert not delta[np.arange(len(delta))!=ch].any()
