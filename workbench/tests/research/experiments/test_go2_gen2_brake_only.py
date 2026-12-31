"""Signed Gen2 brake exploration on a synthetic, delivered sensor timeline."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_screen import replay
from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments import go2_robust_train as train
from workbench.research.experiments.go2_robust_control import RobustControl
from workbench.tests.research.experiments.test_go2_robust_control import sample


@pytest.fixture(scope="module")
def parent(tmp_path_factory):
    path = tmp_path_factory.mktemp("brake")/"parent.npz"
    weights = np.full(actor.SHAPE, .007)
    critic = np.full(actor.SHAPE, -.02)
    sha = actor.save(path, weights, critic, updates=9)
    return dict(mode="gen2", path=str(path), sha256=sha)


def case(parent, sign):
    tag = "nom226101"
    return dict(name=f"test-{sign}", split="train", path="D2", branch=tag,
                train_parent=dict(branch=tag, updates=9, sha256=parent["sha256"]),
                parent_source=tag, train_block=0, train_budget=11520,
                stratum="load_arm", credit_version=2, credit_mode="same_tick",
                gen2_stage_two=True, gen2_ideal=True, gen2_walk_support="gravity",
                gen2_terminal="angular135", arm_diagnostics=True, n=421, tail=300,
                gen2_brake_only=True,
                robust=dict(parent, brake_only=True, sigma=.12, noise=112, sign=sign))


def rollout(c):
    s = sample()
    s.q = s.q.astype(np.float32)
    s.world_velocity = np.array([[.5, 0., 0.]], dtype=np.float32)
    s.omega[0, 2] = .1
    control = RobustControl(c["robust"], s.feet[0].copy())
    s.feet[0, 1, 0] += .004
    n = c["n"]
    count = n+c["tail"]
    rows = np.zeros((count+1, 59))
    rows[:, 0] = np.arange(count+1)
    rows[:, 1] = np.minimum(n, rows[:, 0])*.008
    rows[:, 10:14] = s.loads[0]
    rows[0, 9] = 1.
    rows[n+80:, 9] = 1.
    rows[:n, 56:59] = [.8, 0., -.8]
    for k in range(count):
        age = k-n
        phase = ("walk" if age < 0 else "decel" if age < 24 else
                 "place_FL" if age < 40 else "settle" if age < 60 else "hold")
        control.actor.observe(k, k, np.zeros(12), np.zeros(12))
        control.target(k, s, rows[k, 56:59], np.zeros(12), age >= 24, phase)
    write = np.zeros((count, 19))
    write[:, 0] = 1.
    return dict(**control.export(), case=json.dumps(c), rows=rows,
                knee_z=np.full((count+1, 4), .2), boot=True, prep=np.zeros(5),
                attempts=[], fault="", write=write, rl_arm_source=np.zeros((count, 24)))


@pytest.fixture(scope="module")
def pair(parent):
    return [rollout(case(parent, sign)) for sign in (1, -1)]


def test_only_brake_draws_change_and_replay_exactly(parent, pair):
    spec = case(parent, 1)
    plain = rollout(dict(spec, robust=parent))
    left, right = pair
    first = spec["n"]+1  # Odd-tick release holds the last parent output.
    for z in pair:
        replay(z, parent["path"], sample().feet[0])
        np.testing.assert_array_equal(z["robust_targets"][:first], plain["robust_targets"][:first])
        o = z["rl_options"]
        assert set(o[:, 1]) == set(range(7))
        fixed = o[:, 1] != actor.BRAKE
        np.testing.assert_array_equal(o[fixed], plain["rl_options"][fixed])
        assert np.all(o[~fixed, 4] == .12) and o[~fixed, 0].min() == first
    assert np.any(left["robust_targets"][first, 38:] != right["robust_targets"][first, 38:])
    np.testing.assert_allclose(left["rl_options"][:, 2]+right["rl_options"][:, 2],
                               2.*plain["rl_options"][:, 2], rtol=0., atol=1.e-14)


def test_registered_gradient_freezes_other_actor_and_critic_rows(parent, pair):
    w, v, updates = actor.read(parent["path"], parent["sha256"])
    assert updates == 9
    batch = []
    for z in pair:
        c = json.loads(z["case"])
        rows = z["rows"].copy()
        if c["robust"]["sign"] < 0:
            rows[c["n"]+5, 5] = 9.  # Different post-release outcome on the same prefix.
        data = train.episode(dict(z, rows=rows), w, v)
        batch.append((c, data))
    new, value, stats = train.gradient(batch, w, v)
    fixed = np.arange(len(w)) != actor.BRAKE
    assert new[fixed].tobytes() == w[fixed].tobytes()
    assert value[fixed].tobytes() == v[fixed].tobytes()
    assert not stats[fixed].any() and stats[actor.BRAKE, 0] == 2
    assert np.any(new[actor.BRAKE] != w[actor.BRAKE])
    assert np.any(value[actor.BRAKE] != v[actor.BRAKE])


def test_unmasked_exploration_still_samples_every_channel(parent):
    c = case(parent, 1)
    del c["gen2_brake_only"], c["robust"]["brake_only"]
    z = rollout(c)
    assert np.all(z["rl_options"][:, 4] == .12)
    train.episode(z, *actor.read(parent["path"], parent["sha256"])[:2])
    replay(z, parent["path"], sample().feet[0])


@pytest.mark.parametrize("bad", [dict(brake_only=False), dict(brake_only=1),
                                 dict(sigma=0.), dict(sign=True), dict(noise=None)])
def test_invalid_or_inference_mask_rejected(parent, bad):
    with pytest.raises(ValueError):
        actor.Actor(dict(parent, brake_only=True))
    with pytest.raises(ValueError):
        actor.Actor(case(parent, 1)["robust"] | bad)


@pytest.mark.parametrize("bad", [None, "initial", "motor", "motion", "support", "wait", "position"])
def test_first_physical_pair_before_remaining_training(bad):
    def trace():
        return dict(rows=np.zeros((41, 59)), write=np.zeros((40, 19)),
                    robust_phase=np.full(40, "decel"), rl_index=np.zeros((20, 7)))

    a, b = trace(), trace()
    k = 12
    b["write"][k, 7] = 1.
    b["rows"][k+1, 14] = 1.
    b["rows"][k+4, 10] = 1.
    if bad is None:
        assert train._brake_response(a, b, 11, actor.BRAKE) == k
        return
    if bad == "initial":
        b["rows"][11, 1] = .1
    if bad == "motor":
        b["write"][k, 7] = 0.
    if bad == "motion":
        b["rows"][k+1, 14] = 0.
    if bad == "support":
        b["rows"][k+4, 10] = 0.
    if bad == "wait":
        b["rl_index"][k//2, actor.BRAKE] = -1
    if bad == "position":
        b["write"][k, 1] = 1.
    with pytest.raises(ValueError):
        train._brake_response(a, b, 11, actor.BRAKE)


@pytest.mark.parametrize("bad", ["case", "actor", "mixed", "split", "screen", "stage"])
def test_bad_registration_stops_before_rollout(parent, tmp_path, bad):
    c = case(parent, 1)
    if bad in ("case", "mixed"):
        del c["gen2_brake_only"]
    if bad in ("actor", "mixed"):
        del c["robust"]["brake_only"]
    if bad == "split":
        c["split"] = "test"
    if bad == "screen":
        c["gen2_screen"] = "dr226101"
    if bad == "stage":
        del c["gen2_stage_two"]
    with pytest.raises(ValueError):
        train.train([c, case(parent, -1)], tmp_path, pytest.fail, "plan")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bad", ["raw", "scale", "logp", "wrong_draw", "phase"])
def test_corrupt_options_rejected(parent, pair, bad):
    z = pair[0]
    o = z["rl_options"].copy()
    phases = z["robust_phase"].copy()
    brake = o[:, 1] == actor.BRAKE
    if bad == "phase":
        phases[int(o[brake, 0].min())] = "walk"
    elif bad == "wrong_draw":
        o[brake, 2] = 2.*o[brake, 3]-o[brake, 2]  # Same log density, opposite draw.
    else:
        o[~brake, {"raw": 2, "scale": 4, "logp": 5}[bad]] += .01
    with pytest.raises((ValueError, AssertionError)):
        train.episode(dict(z, rl_options=o, robust_phase=phases),
                      *actor.read(parent["path"], parent["sha256"])[:2])
