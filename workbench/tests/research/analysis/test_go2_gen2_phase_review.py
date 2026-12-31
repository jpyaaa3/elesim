"""Acquisition, role and protection boundaries for inference-only phase790."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_phase_review as review
from workbench.research.analysis.go2_compound_score import commanded
from workbench.tests.research.support.go2_gen2_phase_fixture import registered_inputs
from workbench.tests.research.analysis.test_go2_gen2_phase_screen import panel, sign


PROFILE = dict(gen2_planted_ticks=0, gen2_reach_ticks=10, gen2_brake_lead=1,
               gen2_bearing_hind=True, gen2_margin_choice=True,
               gen2_trunk_reserve=True, gen2_hold_damping=True)


@pytest.fixture(scope="module")
def sources():
    return {(c["seed"], c["key"]): c for c in registered_inputs()}


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
    return review.fingerprint(path)


def history(case, pin):
    n = case["n"]+case["tail"]
    rows = np.zeros((n+1, 59))
    command = commanded(case, n)
    rows[:, 0], rows[:, 56:], rows[:, 14], rows[:, 19] = np.arange(n+1), command, command[:, 0], command[:, 2]
    trace = np.zeros((n, 39))
    trace[:, :3] = command[:-1]*case["scales"]
    write = np.zeros((n, 19))
    write[:, 0], write[-3:, 1] = 1., 1.
    stages = np.full(n+1, "zero")
    stages[-4:-1] = "hold"
    terminal = np.zeros((3, 39))
    terminal[:, 0], terminal[:, 1] = np.arange(n-3, n), -1.
    return dict(case=json.dumps(dict(case, boot=True)), plan_hash=pin,
                rl_checkpoint=case["robust"]["sha256"], rows=rows, write=write, trace=trace,
                stages=stages, terminal_trace=terminal, robust_phase=stages[:-1],
                robust_targets=np.zeros((n, 50)))


@pytest.fixture
def capture(tmp_path, sources, monkeypatch):
    # The independent trial, actor and trim verifiers have their own numerical
    # fixtures. Exercise their call boundaries with the real panel and receipts.
    transport, roles = review.transport, review.roles
    monkeypatch.setattr(roles, "_checkpoint", lambda tag, ver, path, pin:
                        dict(mode="gen2", path=path, sha256=pin))
    parents = {tag: str(tmp_path/(tag+"-v10.npz")) for tag in roles.WEIGHTS}
    samples = panel(sources, controls=True)

    def measure(case, path, *, registered, sha256, stand):
        assert registered == sources[case["seed"], case["key"]]
        assert review.fingerprint(path) == sha256
        return sign(dict(samples[case["name"]], sha256=sha256))

    def actor(z, path, feet):
        spec = json.loads(str(z["case"]))
        assert str(path) == parents[spec["gen2_screen"]] and feet.shape == (4, 3)
        assert "gen2_brake_clock" not in spec

    def trim(data, stand, *, bound308):
        assert bound308
        return dict(lead=json.loads(data["case"]).get("gen2_brake_lead"))

    monkeypatch.setattr(review.phase, "measure_file", measure)
    monkeypatch.setattr(transport, "replay", actor)
    monkeypatch.setattr(review.landing, "check", trim)
    ref = tmp_path/"stand.npz"
    np.savez(ref, feet=np.zeros((4, 3)), kp=np.full(12, 90.))
    monkeypatch.setattr(transport, "STAND_FILE", ref)
    monkeypatch.setattr(transport, "STAND", review.fingerprint(ref))

    def prepare(batch, change=None):
        name = "phase845"+batch
        job = tmp_path/("jobs-"+name)/"optimized"
        trials, plans = job/"work/trials", tmp_path/name/"plans"
        results = trials/"results"
        results.mkdir(parents=True)
        plans.mkdir(parents=True)
        public = list(sources.values())
        plan = roles.expand(public, parents, batch=batch)
        public_pin = save(plans/"public.json", public)
        pin = save(plans/"d2.json", plan)
        files = {}
        for i, case in enumerate(plan):
            path = results/(case["name"]+".npz")
            z = history(case, pin)
            if not i and change:
                change(z)
            np.savez_compressed(path, **z)
            files[path.name] = review.fingerprint(path)
        save(trials/"receipt.json", dict(accepted=True, files=files))
        save(trials/"engine.json", dict(native=transport.NATIVE))
        inputs = {k: {".": dict(sha256=v)} for k, v in dict(roles.WEIGHTS, cases=pin).items()}
        inputs.update(research={}, engine={}, model={}, sim_yaml={}, sim_source={
            "elesim_sim/robot/go2/home_gait/loaded_stand.npz": dict(sha256=transport.STAND)})
        meta = dict(inputs=inputs, accepted=True, complete=True,
                    executor=dict(gpu_uuid=review.GPU, roles=dict(sim=dict(image_id="image"))))
        monkeypatch.setattr(transport, "verify", lambda path: meta if path == job else None)
        auth = dict(trial=name, gpu_uuid=review.GPU, image="image", public=public_pin,
                    parents=parents, weights=roles.WEIGHTS)
        auth["screen_bundle"] = transport._batch_inputs(meta, auth, pin)
        return tmp_path, name, auth

    return prepare


def test_independent_replay_keeps_screen_rows_intact(capture):
    both = {}
    for batch in ("overlap", "control"):
        args = capture(batch)
        report = review.review(*args, PROFILE, batch=batch)
        result = json.loads(json.dumps(report, allow_nan=False))
        assert not result["training"] and not result["promote"] and result["analysis_only"]
        assert len(result["records"]) == len(result["replay"]) == 16
        for key, proof in result["replay"].items():
            row = result["records"][key]
            assert proof["sha256"] == row["sha256"] == proof["landing"]["sha256"]
            assert proof["tracking"]["ticks"] == proof["physical_ticks"]-300
            assert proof["landing"]["ticks"] == 3 and proof["damping"]["ticks"] == 0
            assert proof["landing"]["lead"] == 1 and not proof["protected"]
        both.update(result["records"])
        gate = review.phase.screen(both)
        assert gate["status"] == ("PENDING" if batch == "overlap" else "OBSERVED")


@pytest.mark.parametrize("change", [
    lambda z: z.update(plan_hash="9"*64),
    lambda z: z.update(rl_checkpoint="9"*64),
    lambda z: z.update(case=json.dumps(dict(json.loads(z["case"]), boot=False))),
    lambda z: z["trace"].__setitem__((1, 0), 2.),
    lambda z: z["terminal_trace"].__setitem__((0, 0), 2.),
])
def test_wrong_raw_inputs_despite_matching_receipt(capture, change):
    with pytest.raises(ValueError):
        review.review(*capture("overlap", change), PROFILE, batch="overlap")


def test_wrong_batch_actor_bundle_or_extra_result(capture):
    top, name, auth = capture("control")
    with pytest.raises(ValueError, match="actor panel"):
        review.review(top, name, auth, PROFILE, batch="overlap")
    with pytest.raises(ValueError, match="plant"):
        review.review(top, name, dict(auth, screen_bundle="a"*64), PROFILE, batch="control")
    (top/("jobs-"+name)/"optimized/work/trials/results/extra.npz").touch()
    with pytest.raises(ValueError, match="records"):
        review.review(top, name, auth, PROFILE, batch="control")


def test_hold_loss_checks_prefix_and_keeps_the_trigger(sources, monkeypatch):
    src = sources[226101, "WQ"]
    z = history(dict(src, robust=dict(sha256="a"*64)), "b"*64)
    z["terminal_trace"] = z["terminal_trace"][:-1]
    z["rows"][-2, 10:14] = [50., 5., 50., 50.]
    n = len(z["write"])
    row = dict(hold_loss=True, stop=dict(ticks=n, release=src["n"]), sha256="c"*64)

    def trim(data, ref, *, bound308):
        assert bound308 and len(data["write"]) == n-1 and len(data["rows"]) == n
        assert json.loads(data["case"])["gen2_brake_lead"] == 2
        return {}

    monkeypatch.setattr(review.landing, "check", trim)
    ref = dict(kp=np.full(12, 90.))
    profile = dict(gen2_planted_ticks=0, gen2_brake_lead=2, gen2_bearing_hind=True)
    proof, damping = review._hold_prefix(z, row, ref, profile)
    assert len(z["write"]) == n and proof["ticks"] == 2 and damping["ticks"] == 0
    assert proof["hold_loss"]["trigger_tick"] == n-1 and proof["hold_loss"]["loads_n"][1] == 5.
    with pytest.raises(ValueError, match="unverified"):
        review._hold_prefix(z, dict(row, hold_loss=False), ref, PROFILE)
