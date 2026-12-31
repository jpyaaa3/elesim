import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_gen2_actor as parent
from workbench.research.experiments import go2_gen2_deadline as deadline
from workbench.research.analysis.go2_gen2_deadline_probe import audit


@pytest.fixture
def policy(tmp_path):
    path = tmp_path/"seed.npz"
    weights = np.random.default_rng(10).normal(0., .018, parent.SHAPE)
    pin = parent.save(path, weights, weights/2, 10)
    return dict(mode="gen2", deadline=deadline.VERSION, anchor=weights[2].tolist(),
                path=str(path), sha256=pin)


def _simulate(spec, *, side=1, crossing=-1, unloaded=-1, switch=20, pure=False):
    actor = (deadline.Actor if "deadline" in spec else parent.Actor)(spec)
    n = 60
    rows = np.zeros((n+1, 59))
    rows[:, 0] = np.arange(n+1)
    rows[:, 10:14] = [70., 0., 0., 70.]
    initial = [0., -.35*side, .8]
    after = [0., .35*side, .8] if not pure else [0., 0., -.8]
    rows[:switch, 56:] = initial
    rows[switch:n, 56:] = after
    state = np.zeros(12)
    raw, obs = [], []
    for k in range(n):
        x = rows[k]
        x[15] = (.3 if crossing == k else -.3)*side
        if unloaded == k:
            x[13] = 7.
        s = SimpleNamespace(world_velocity=x[None,14:17], loads=x[None,10:14],
                            omega=x[None,17:20], q=x[None,20:32], rot=Rotation.identity(1),
                            rpy=x[None,4:7], feet=np.array([[[.2,.1,0],[.2,-.1,0],
                                                           [-.2,.1,0],[-.2,-.1,0]]]))
        actor.observe(k, k, np.zeros(12), np.zeros(12))
        action = actor.step(k, s, x[56:], "walk", None)
        if action is not None:
            state = action
        raw.append(state.copy())
        obs.append(np.r_[x[56:], x[4:7], x[14:20], x[10:14]])
    w = np.zeros((n, 19))
    w[:, 0], w[:, 7:] = 1, np.array(raw)*20.
    target = np.zeros((n, 50))
    target[:, 38:] = raw
    rows[1:, 14] = np.array(raw)[:, 0]
    c = dict(name="example", cmd=initial, n=n, switch=[[switch, after]], robust=spec)
    return dict(rows=rows, write=w, robust_policy_raw=np.asarray(raw), robust_targets=target,
                robust_feedback=np.asarray(obs), attempts=[], prep=np.zeros(1), boot=True,
                case=json.dumps(c), **actor.export())


def _original(spec):
    return {k: v for k,v in spec.items() if k not in ("anchor", "deadline")}


@pytest.mark.parametrize("side", [1, -1])
def test_early_signed_response_and_parent_parity(policy, side):
    old, same = [_simulate(s, side=side) for s in (_original(policy), policy)]
    plus, minus = [_simulate(dict(policy, probe_early=True, noise=23, sign=i, sigma=.12), side=side)
                   for i in (1, -1)]
    assert audit(old, same, plus, minus)["latency_ms"] == 0
    minus["write"][:] = plus["write"]
    with pytest.raises(ValueError, match="lost at servo"):
        audit(old, same, plus, minus)


def test_early_exit_and_no_permanent_option(policy):
    data = _simulate(policy, unloaded=20, crossing=23)
    assert data["rl_index"][10, 2] < 0
    assert data["rl_index"][11, 2] >= 0
    assert (data["rl_index"][12:15, 2] == -1).all()
    assert data["rl_index"][15, 2] != data["rl_index"][11, 2]
    assert not _simulate(policy, pure=True)["rl_early"].any()
    assert _simulate(policy, switch=21)["rl_index"][11, 2] >= 0


def test_regular_stream_and_frozen_channels(policy):
    spec = dict(policy, noise=350, sign=1, sigma=.12)
    new = _simulate(spec)
    old = _simulate(_original(spec))
    for channel in (1, 2):
        opts = new["rl_options"]
        np.testing.assert_array_equal(opts[(opts[:,1] == channel) & ~new["rl_early"]],
                                      old["rl_options"][old["rl_options"][:,1] == channel])
    frozen = new["rl_options"][new["rl_options"][:,1] == 0]
    assert len(frozen) and not frozen[:,4:6].any()
    with pytest.raises(ValueError, match="anchor"):
        deadline.Actor(dict(policy, anchor=[0.]*30))
