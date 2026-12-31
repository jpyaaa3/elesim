"""Motor geometry, temporal contact vetoes and complete signed controls."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_swing_brake as probe
from workbench.research.experiments import go2_robust_context as context
from workbench.tests.research.experiments.test_go2_robust_control import sample


def run(folder, *, side=1, sign=1, yaw=1, drop=False, repeated=False):
    path = folder/f"weights-{side}-{sign}.npz"
    sha = context.save(path, np.zeros(context.SHAPE), np.zeros(context.SHAPE))
    spec = dict(mode="context", path=str(path), sha256=sha)
    s = sample()
    s.world_velocity[0, 1] = .22*side
    s.loads[0, 3 if side > 0 else 2] = 0.
    worker = probe.SwingBrake(spec, s.feet[0], intervention=None, sign=sign)
    leg = "place_RR" if side > 0 else "place_RL"
    for k, phase in enumerate(["walk", "walk", "decel", "decel", leg, leg, "transfer", leg]):
        cmd = np.array([0., .35*side, .8*side*yaw]) if k < 2 else np.zeros(3)
        if drop and k == 3:
            s.loads[0, 1] = 12.
        worker.actor.observe(k, max(0, k-2+int(repeated and k == 2)), np.zeros(12), np.zeros(12))
        worker.target(k, s, cmd, np.zeros(12), k >= 4, phase)
    return worker.export(), dict(robust=spec, swing_brake=sign), path


def test_zero_and_reverse_mirror_first_swing_only(tmp_path):
    outputs = []
    for side, sign in ((1, 1), (1, -1), (1, 0), (-1, 1)):
        raw, case, path = run(tmp_path, side=side, sign=sign)
        probe.replay_support(raw, case, path)
        outputs.append(raw["swing_brake_log"][:, 12:])
    plus, minus, zero, mirror = outputs
    np.testing.assert_array_equal(plus, -minus)
    assert not zero.any() and not plus[:3].any() and not plus[6:].any()
    assert np.all(plus[3:6, [1, 2]] > 0)
    assert not plus[:, [0, 3, 4, 7, 8, 11]].any()
    mirrored = plus.reshape(-1, 3, 4)[:, :, [1, 0, 3, 2]].copy()
    mirrored[:, 0] *= -1
    np.testing.assert_allclose(mirrored.reshape(-1, 12), mirror)
    # In this symmetric pose the commanded moment arms cancel the yaw couple.
    arm = np.array([.1934, -.1934])-.213*(np.sin(.8)+np.sin(-.7))
    assert abs(plus[4, [1, 2]] @ arm) < 1.e-12


@pytest.mark.parametrize("option", [dict(drop=True), dict(repeated=True), dict(yaw=-1)])
def test_rejects_falling_stale_or_wrong_direction(tmp_path, option):
    raw, _, _ = run(tmp_path, **option)
    assert not raw["swing_brake_log"][3, 12:].any()


def test_replay_rejects_extra_support_even_if_base_matches(tmp_path):
    z, c, path = run(tmp_path)
    z["swing_brake_log"][0, 12] = z["robust_targets"][0, 26] = .001
    with pytest.raises(ValueError, match="unconfirmed"):
        probe.replay_support(z, c, path)


def test_plan_preserves_every_public_parent(tmp_path, monkeypatch):
    folder = tmp_path/"xe01/plans"
    folder.mkdir(parents=True)
    weights = folder/"actor.npz"
    weights.write_bytes(b"weights")
    parents = []
    for i, key in ((0, "AQ"), (1, "AQ"), (3, "DE")):
        for actor in ("off", "xc01", "xc02"):
            parents.append(dict(name=f"xe01-{i}-{actor}", key=key, split="development",
                                command_history=True, guarded_landing=True, reflect_current=True,
                                reflect=key == "DE", robust=dict(path="/trial/plans/actor.npz",
                                                               sha256=probe.fingerprint(weights))))
    path = folder/"xe01.json"
    path.write_text(json.dumps(parents))
    monkeypatch.setattr(probe, "XC_PLAN", probe.fingerprint(path))
    plan = probe.plan(tmp_path)
    assert len({r["name"] for r in plan}) == len(plan) == 54
    for p in parents:
        for mirror in ("mirror", "original"):
            rows = [r for r in plan if r["name"].startswith(p["name"]+"--"+mirror)]
            assert {r["swing_brake"] for r in rows} == {-1, 0, 1}
            for row in rows:
                x = deepcopy(row)
                x.pop("swing_brake")
                x["name"] = p["name"]
                if mirror == "mirror":
                    x["key"] = "AQ" if x["key"] == "DE" else "DE"
                    x["reflect"] = not x["reflect"]
                assert x == p


def test_independent_inverse_jacobian_rejects_a_wrong_force_or_moment(tmp_path):
    raw, _, _ = run(tmp_path)
    obs = raw["robust_feedback"][3]
    old = raw["robust_feedback"][2]
    dq = raw["swing_brake_log"][3, 12:].copy()
    probe.verify_wrench(obs, old, 2, False, 1, dq)
    with pytest.raises(ValueError, match="wrench"):
        probe.verify_wrench(obs, old, 2, False, -1, dq)
    dq[2] *= .5
    with pytest.raises(ValueError, match="wrench"):
        probe.verify_wrench(obs, old, 2, False, 1, dq)
