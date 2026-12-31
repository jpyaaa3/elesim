import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_practice_credit as credit
from workbench.research.analysis.go2_gen2_screen import _recorded_outputs
from workbench.research.experiments import go2_gen2_actor as actor, go2_robust_train as train
from workbench.research.support import go2_gen2_practical_grip as grip


def _inputs(monkeypatch, parent, tag):
    # Keep the real signing, parent, reward and gradient paths. Replace the
    # large phase790 acquisition with a disposable eight-scene draw.
    rows = [dict(n=495, tail=300, key="W", split="train", path="D2", scene=str(i),
                 gen2_stage_two=True, gen2_stage_three=True, dynamic=True,
                 stratum="friction_load_arm") for i in range(8)]
    group = [dict(nominal_scene="nom"+r["scene"]) for r in rows]
    monkeypatch.setattr(grip, "_sources", lambda tag, phase790: (rows, group))
    pin = actor.save(parent, np.zeros(actor.SHAPE), np.zeros(actor.SHAPE), updates=10)
    monkeypatch.setitem(grip.V10, tag, pin)
    return grip._batch(tag, None)


def _trace(case, steps, fault=""):
    n, spec = case["n"], case["robust"]
    rows = np.zeros((steps+1, 59))
    rows[:, 0] = np.arange(steps+1)
    rows[:, 1] = np.minimum(rows[:, 0], n)*(.008 if spec["sign"] > 0 else .003)
    rows[:, 3], rows[:, 9], rows[:, 10:14] = .3, 1., 50.
    rows[:, 56:] = credit.commanded(case, steps)
    if fault == "body_envelope":
        rows[-1, 3] = .18
    write = np.zeros((steps, 19))
    write[:, 0], write[:, 7] = 1., spec["sign"]*.1
    stages = np.full(steps+1, "walk", dtype="U8")
    stages[n:], stages[n+24:] = "decel", "hold"
    targets = np.zeros((steps, 50))
    targets[:, 0] = np.arange(steps)
    draw = spec["sign"]*np.random.default_rng([spec["noise"], 0, 0]).normal()
    sigma = spec["sigma"]
    logp = -.5*draw**2-np.log(sigma*np.sqrt(2.*np.pi))
    options = np.zeros((1, 7+actor.SHAPE[1]))
    options[0, 2:8] = sigma*draw, 0., sigma, logp, 0., 1.
    index = np.full(((steps+1)//2, actor.SHAPE[0]), -1)
    index[0, 0] = 0
    return dict(case=json.dumps(case), rows=rows, write=write, stages=stages, fault=fault,
                robust_targets=targets, robust_phase=stages[:-1], knee_z=np.full((steps+1, 4), .2),
                boot=True, prep=np.zeros(5), boundary=np.zeros(3), ms=np.zeros((steps, 5)),
                attempts=[], source=np.tile([2, 0, -1, -1, -1, 0, 0], (steps, 1)),
                rl_checkpoint=case["train_parent"]["sha256"], rl_updates=10,
                rl_options=options, rl_index=index)


@pytest.mark.parametrize("tag", ["nom226101", "dr226102"])
def test_private_clock_uses_archive_only_when_original_absent(monkeypatch, tmp_path, tag):
    parent, mount = tmp_path/"archive.npz", tmp_path/"parent.npz"
    c = _inputs(monkeypatch, parent, tag)[0]
    c.update(boot=True, training_limit=c["n"]+c["tail"])
    c["robust"].update(path=str(mount), sha256=grip.V10[tag])
    z = _trace(c, c["training_limit"])
    fn = credit._reward_function(None, parent)
    args = c, z["rows"], z["knee_z"], z["robust_targets"], z["robust_phase"], "", False
    rt = fn(*args)
    assert rt.shape == (c["training_limit"],) and np.isfinite(rt).all()
    assert bool(rt[-80:].any()) == tag.startswith("dr")
    with pytest.raises(ValueError):
        credit.clock.training_reward(*args)
    mount.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="changed practical grip input"):
        fn(*args)


def test_protection_must_be_measured_after_release(monkeypatch, tmp_path):
    c = _inputs(monkeypatch, tmp_path/"parent.npz", "dr226102")[0]
    c.update(training_limit=c["n"]+c["tail"])
    record = dict(steps=c["n"]+1, fault="body_envelope", budget_cut=False)
    z = _trace(c, record["steps"], record["fault"])
    assert credit._history(z, c, record) == ("body_envelope", False)
    z["rows"][-1, 3] = .3
    with pytest.raises(ValueError, match="unexplained"):
        credit._history(z, c, record)
    record["steps"] = c["n"]
    with pytest.raises(ValueError, match="clock"):
        credit._history(_trace(c, c["n"], record["fault"]), c, record)


def test_real_actor_replay_matches_signed_draw_and_physically_applied_delta(monkeypatch, tmp_path):
    parent = tmp_path/"parent.npz"
    c = _inputs(monkeypatch, parent, "dr226101")[17]
    steps, feet = 10, np.zeros((4, 3))
    c.update(boot=True, training_limit=steps)
    c["robust"].update(path=str(parent), sha256=grip.V10[c["branch"]])
    before = credit.checkpoint(parent, c["robust"]["sha256"])
    z = _trace(c, steps)
    z.update(plan_hash="plan", robust_feedback=np.zeros((steps, 52)),
             rl_sensors=np.zeros((steps, 26)), arm_measured=np.zeros((steps, 12)),
             arm_log=np.zeros((steps, 1, 12)))
    z["rl_sensors"][:, :2] = np.arange(steps)[:, None]
    z["robust_feedback"][:, :3] = z["rows"][:-1, 56:]
    z["robust_feedback"][:, 12:16] = z["rows"][:-1, 10:14]
    z.update(_recorded_outputs(z, parent, feet))
    order = np.arange(12).reshape(3, 4).T.ravel()
    z["write"][:, 7:] = 20*z["robust_targets"][:, 38:][:, order]
    reward = credit._reward_function(None, parent)
    ticks = reward(c, z["rows"], z["knee_z"], z["robust_targets"], z["robust_phase"], "", True)
    data = train._option_credit(c, z, *before[:2], ticks, "", True)
    record = dict(steps=steps, options=len(z["rl_options"]), budget_cut=True, fault="",
                  reward=float(ticks.sum()))
    np.savez(tmp_path/"credit.npz", **data)

    def inspect():
        np.savez(tmp_path/"raw.npz", **z)
        with np.load(tmp_path/"raw.npz") as raw, np.load(tmp_path/"credit.npz") as saved:
            return credit._episode(raw, saved, c, record, "plan", parent, before, feet, reward)

    assert inspect()[1] == 8
    z["rl_options"][0, 2] *= -1
    with pytest.raises(AssertionError):
        inspect()


def test_one_real_update_replayed_with_reserve_and_tamper_detection(monkeypatch, tmp_path):
    tag = "nom226101"
    work = tmp_path/"work/trials"
    out = work/"results"
    out.mkdir(parents=True)
    parent, plan = work/"parent.npz", tmp_path/"plan.json"
    cases = _inputs(monkeypatch, parent, tag)
    pin = grip.V10[tag]
    plan.write_text(json.dumps(cases))
    for c in cases:
        c["robust"].update(path="/bench/run/trials/parent.npz", sha256=pin)
    effective = work/"effective.json"
    effective.write_text(json.dumps(cases))
    sha = credit.fingerprint(effective)
    (work/"engine.json").write_text(json.dumps(dict(engine=credit.NATIVE)))
    stand = tmp_path/"stand.npz"
    np.savez(stand, feet=np.zeros((4, 3)))
    monkeypatch.setattr(credit, "STAND_FILE", stand)
    monkeypatch.setattr(credit, "STAND", credit.fingerprint(stand))
    inputs = dict(cases={".": dict(sha256=credit.fingerprint(plan))}, parent={".": dict(sha256=pin)})
    meta = dict(complete=True, accepted=True, inputs=inputs, executor=dict(gpu_uuid=credit.GPU))
    monkeypatch.setattr(credit, "verify", lambda job: meta)
    monkeypatch.setattr(credit, "audit_targets", lambda z, c, role: dict(effective_ticks=len(z["write"])))
    monkeypatch.setattr(credit, "replay", lambda z, path, feet: None)

    def collect(case):
        first = case["name"] == cases[0]["name"]
        z = _trace(case, case["training_limit"]-int(first)*90, "body_envelope" if first else "")
        np.savez_compressed(out/(case["name"]+".npz"), plan_hash=sha, **z)

    # Simulate the isolated worker with the actual training entry point.
    with monkeypatch.context() as worker:
        worker.setattr(actor, "read", lambda p, h: credit.checkpoint(parent, h))
        worker.setattr(credit.clock, "contract", lambda c: grip.practical_clock(
            c, credit.clock.criteria(c), replay_parent=parent))
        train.train(cases, out, collect, sha)

    def receipt():
        files = {p.name: credit.fingerprint(p) for p in out.glob("*.npz")}
        (work/"receipt.json").write_text(json.dumps(dict(accepted=True, files=files)))

    receipt()
    result = credit.inspect(tmp_path, plan)
    assert result["steps"] == grip.BUDGET and result["episodes"] == 17
    assert result["reserve_ticks"] == 90 and result["changed_pairs"] == 8
    assert result["update"] == 11 and result["actor_change"] > 0 and result["critic_change"] > 0
    assert result["training_only"] and not result["promote"]
    assert result["interruptions"][cases[16]["name"]] == dict(ticks=90, reason="budget_cut")
    json.dumps(result, allow_nan=False)
    path = out/(cases[0]["name"]+".credit.npz")
    with np.load(path, allow_pickle=False) as raw:
        fields = dict(raw)
    fields["advantage"][0] += 1
    np.savez(path, **fields)
    receipt()
    with pytest.raises(ValueError, match="advantage"):
        credit.inspect(tmp_path, plan)
