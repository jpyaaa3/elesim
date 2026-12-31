from types import SimpleNamespace
import numpy as np
import pytest
from workbench.research.experiments import go2_gen2_actor as actor
from workbench.research.experiments.go2_gen2_stop import bounded_stop


def test_only_expired_live_teleop():
    motion = ((0., 0., 0.), None, 8, None, None)
    last = dict(t=1, lease_ok=True, body=dict(source="go2_teleop", go2_vel=(.8,0,0)),
                effective=(None, None, 8, "teleop-forward"))
    ctx = dict(active=True, lease_live=True, safety_stop=False, last=last, now_ns=500000001)
    assert bounded_stop(motion, **ctx) == (motion[0], "brake", 8, "teleop-brake", None)
    for change in [dict(active=False), dict(lease_live=False), dict(safety_stop=True),
                   dict(now_ns=500000000), dict(last=None), dict(last=dict(last, lease_ok=False)),
                   dict(last=dict(last, body=dict(last["body"], source="auto"))),
                   dict(last=dict(last, body=dict(last["body"], go2_vel=(0.,0.,0.)))),
                   dict(last=dict(last, effective=(None,None,7,"teleop-forward")))]:
        assert bounded_stop(motion, **(ctx | change)) is motion


def test_actor_support_and_checkpoint(tmp_path):
    p = tmp_path/"a.npz"
    sha = actor.save(p, np.zeros(actor.SHAPE), np.zeros(actor.SHAPE))
    with pytest.raises(ValueError):
        actor.base.read(p, sha)
    a = actor.Actor(dict(mode="gen2", path=p, sha256=sha))
    s = SimpleNamespace(loads=np.array([[50.,0.,0.,20.]]), rpy=np.zeros((1,3)),
                        omega=np.zeros((1,3)))
    a.observe(0, 0, np.zeros(12), np.zeros(12))
    a.update_support(0,s,"walk")
    f = a.features(0,s,1)
    assert len(f) == actor.SHAPE[1] and a.choose(0,1,f) == (0,0.)
    a.update_support(1,s,"walk")
    assert not a.options and a.pair == 1
    a.observe(1, 1, np.r_[-.130,np.zeros(11)], np.zeros(12))
    assert a.features(1,s,1)[18] == -1.
    a.choose(1,1,f)
    s.loads = s.loads[:,::-1].copy()
    s.loads[:] = [[0.,40.,50.,0.]]
    a.update_support(2,s,"walk")
    assert a.options
    a.update_support(3,s,"walk")
    assert not a.options and a.pair == -1


def test_matched_training_schedule():
    from collections import Counter
    from workbench.research.support.go2_gen2_block import make, SEEDS, COMMANDS
    pool = [{k:dict(key=k,dynamic=True) for k in COMMANDS} for _ in range(3)]
    for seed in SEEDS:
        nominal, random = [make(seed, pool, b) for b in (False,True)]
        assert len(nominal) == len(random) == 132
        assert len({c["name"] for c in random}) == 132
        for a,b in zip(nominal,random,strict=True):
            for field in ("key","cmd","switch","n","tail","train_block","train_budget","robust"):
                assert a.get(field) == b.get(field)
            assert not a.get("dynamic") and bool(b.get("dynamic")) == (b["stratum"]=="arm")
        for block in range(3):
            primary = random[block*44:block*44+40]
            assert sum(c["n"]+c["tail"] for c in primary) == 25600
            assert Counter(c["stratum"] for c in primary) == dict(arm=12,switch=12,retain=8,failure=8)
            for a,b in zip(primary[::2],primary[1::2],strict=True):
                assert a["robust"] == dict(b["robust"],sign=1)
                assert b["robust"]["sign"] == -1
                assert a["n"] == b["n"]


def test_supported_block_preserves_matched_training_schedule():
    from workbench.research.experiments.go2_compound_trial import supported_training
    from workbench.research.support.go2_gen2_block import make, SEEDS, COMMANDS
    from workbench.research.support.go2_gen2_supported_block import supported_cases

    pool = [{k:dict(key=k,dynamic=True) for k in COMMANDS} for _ in range(3)]
    for seed in SEEDS:
        for randomized in (False, True):
            original = make(seed, pool, randomized)
            updated = supported_cases(original)
            for old, new in zip(original, updated, strict=True):
                assert supported_training(new)
                support = (dict(gen2_dynamic_support="carriage") if old.get("dynamic")
                           else dict(gen2_walk_support="gravity"))
                assert new == dict(old, gen2_terminal="angular135", credit_mode="same_tick", **support)
            with pytest.raises(ValueError):
                supported_cases(updated)
            with pytest.raises(ValueError):
                supported_cases([dict(original[0], split="A")])


def test_common_brake_training_requires_delivered_arm_path():
    from workbench.research.experiments.go2_compound_trial import supported_training

    common = dict(split="train", gen2_terminal="angular135", arm_diagnostics=True,
                  robust=dict(mode="gen2"), train_block=0)
    home = dict(common, gen2_walk_support="gravity", gen2_ideal=True)
    sweep = dict(common, gen2_dynamic_support="inverse", dynamic=True, gen2_first=True)
    assert supported_training(home)
    assert supported_training(sweep)
    for case in (home, sweep):
        for change in (dict(split="A"), dict(robust=dict(mode="actor")), dict(ablate="off"),
                       dict(arm_diagnostics=False), dict(gen2_terminal=True)):
            assert not supported_training(dict(case, **change))
    assert not supported_training(dict(home, gen2_walk_support="restore"))
    assert not supported_training(dict(sweep, gen2_walk_support="gravity"))
    assert not supported_training(dict(sweep, gen2_dynamic_support="unknown"))


def test_same_tick_credit_excludes_earlier_motion_and_preserves_faults():
    from workbench.research.experiments.go2_robust_train import aligned_credit

    def sample(sign, ticks, rewards):
        c = dict(n=3, tail=2, split="train", credit_mode="same_tick",
                 robust=dict(noise=2, sign=sign, mode="gen2"))
        rt = np.array(rewards, float)
        return c, dict(empty=False, options=np.array([[k, 3] for k in ticks]),
                       failure=False, timeout=False, reward=rt,
                       returns=np.cumsum(rt[::-1])[::-1][ticks],
                       advantage=np.full(len(ticks), 9.0))
    a = sample(1, [0, 2], [4, 3, 1, 2, 3])
    b = sample(-1, [0], [500, 600, 1, 0, 1])
    x, y = aligned_credit([a, b])
    np.testing.assert_array_equal(x[1]["advantage"], [9., 2.])
    np.testing.assert_array_equal(y[1]["advantage"], [9.])
    np.testing.assert_array_equal(a[1]["advantage"], [9., 9.])
    for issue in (dict(failure=True), dict(timeout=True), dict(reward=np.ones(4))):
        c = (b[0], dict(b[1], **issue))
        np.testing.assert_array_equal(aligned_credit([a, c])[0][1]["advantage"], [9., 9.])
    with pytest.raises(ValueError):
        aligned_credit([a, (dict(b[0], n=2), b[1])])
    with pytest.raises(ValueError):
        aligned_credit([a, a])
