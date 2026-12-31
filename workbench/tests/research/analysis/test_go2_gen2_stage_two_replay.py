"""Prior-stage replay must be independent of the fresh development verdict."""
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_stage_two_replay as replay


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return replay.fingerprint(path)


def successful(pin):
    return dict(sha256=pin, profile="flat", criteria_version=2, execution="finished",
                command_hash="command", initial_hash="initial", environment_hash="environment",
                transport=dict(bounded=True, support=dict(readback_confirmed=True),
                               tracking=dict(maximum_error=1.e-10, ticks=420), trim={}, damping={}),
                independent=True, solver_free=True, reached=True, release=420, ticks=640,
                status="PASS", passed=True, violations=[], fault="", reason="", first_violation=None,
                roll=4., pitch=3., final_hold=80, stable_tick=141, tracking_error=9.5, unloaded_ms=0,
                brake_peak_mm=100., brake_slip_mm=19., brake_net_deg=1.2)


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path
    stand = root/"stand.npz"
    np.savez(stand, feet=np.zeros((4, 3)))
    monkeypatch.setattr(replay, "STAND_FILE", stand)
    monkeypatch.setattr(replay, "STAND", replay.fingerprint(stand))
    calibration = root/"jobs-supportempty03/optimized/work/trials/results/supportempty.npz"
    calibration.parent.mkdir(parents=True)
    calibration.write_bytes(b"static")
    monkeypatch.setattr(replay, "CALIBRATION", replay.fingerprint(calibration))
    parents = {}
    for tag in replay.LABELS:
        if tag == "base" or tag.startswith("off"):
            continue
        name = "dr"+tag[4:]+"-v3.npz" if tag.startswith("prev") else tag+"-v9.npz"
        path = root/name
        path.write_bytes(tag.encode())
        parents[tag] = str(path)
    weights = {k: replay.fingerprint(Path(p)) for k, p in parents.items()}
    cases = [dict(name=f"d2-WQ-{i}", key="WQ", n=420, tail=220, gen2_ideal=True,
                  gen2_walk_support="gravity", gen2_terminal="angular135") for i in range(78)]
    recipe = dict(cases=cases, parents={k: h for k, h in weights.items() if k.startswith("prev")})
    source = root/"retention.json"
    pin = save(source, recipe)
    approval = dict(gpu_uuid="gpu", weights=weights, retention_sha256=pin)
    manifests, scored = {}, {}
    for i, trial in enumerate(replay.TRIALS):
        subset = cases[i*8:i*8+8]
        save(root/trial/"plans/public.json", subset)
        stamp = save(root/trial/"plans/d2.json", replay.expand(subset, parents))
        inputs = {k: {".": {"sha256": h}} for k, h in dict(weights, cases=stamp).items()}
        inputs.update(research={}, model={}, engine={}, sim_yaml={}, sim_source={
            "elesim_sim/robot/go2/home_gait/loaded_stand.npz": dict(sha256=replay.STAND)})
        meta = dict(complete=True, accepted=True, inputs=inputs, executor=dict(
            gpu_uuid="gpu", roles={"sim": {"image_id": "image"}}))
        manifests[trial] = meta
        approval.setdefault("screen_bundle", replay._batch_inputs(meta, approval, stamp))
        work = root/("jobs-"+trial)/"optimized/work/trials"
        save(work/"engine.json", dict(native=replay.NATIVE))
        roles, files = {}, {}
        for tag in replay.LABELS:
            roles[tag] = {}
            for c in subset:
                name = tag+"-"+c["name"]+".npz"
                files[name] = save(work/"results"/name, name)
                roles[tag][c["name"]] = successful(files[name])
        save(work/"receipt.json", dict(files=files))
        scored[trial] = dict(trial=trial, weights=weights, plan=stamp, analysis_only=True,
                             summary={}, records=dict(d2=roles))

    def previous(path):
        assert path == root/"prior"
        return recipe

    def compare(top, name, actors, measure, *, previous):
        assert top == root and actors == weights and previous
        return dict(scored[name])

    monkeypatch.setattr(replay, "verify", lambda path: manifests[path.parent.name[5:]])
    monkeypatch.setattr(replay, "_registration", lambda *args: {})
    monkeypatch.setattr(replay, "_screen", lambda *args: None)
    monkeypatch.setattr(replay, "calibration", lambda top, dynamic: {})
    monkeypatch.setattr(replay, "plan", previous)
    monkeypatch.setattr(replay, "compare", compare)
    monkeypatch.setattr(replay, "checkpoints", lambda top: parents)
    monkeypatch.setattr(replay, "rescore", lambda *args, **kwargs: dict(criteria_version=2))
    path = root/"approval.json"
    return [root, path, save(path, approval), source, pin], scored, manifests


def test_all_ten_batches_and_reproducible_prefix(study):
    args, _, _ = study
    first = replay.decision(*args, [])
    assert first["next_trial"] == "keep2-00" and first["missing"] == 78 and not first["retained"]
    for name in replay.TRIALS:
        result = replay.audit(args[0], name, *args[1:])
        assert result["public_only"] and not result["stop"] and result["split"] == "retention"
    assert len(result["records"]["d2"]["base"]) == 6
    before = replay.decision(*args, replay.TRIALS)
    assert before["retained"] and before["missing"] == 0 and not before["promote"]
    assert all(x["passed"] == 78 for x in before["seeds"].values())
    replay.audit(args[0], "keep2-09", *args[1:])
    assert before == replay.decision(*args, replay.TRIALS)


@pytest.mark.parametrize("reason, unsafe", [("tracking", False), ("stand_revoked", True),
                                             ("tilt", True), ("recovery", True)])
def test_fail_even_if_previous_dr_and_controls_now_fail(study, reason, unsafe):
    args, scored, _ = study
    rows = scored["keep2-00"]["records"]["d2"]
    for tag in ("dr226101", "base", "prev226101", "off226101"):
        rows[tag]["d2-WQ-0"].update(violations=[[450, reason]], reason=reason,
                                    first_violation=450, status="FAIL", passed=False)
    assert replay.audit(args[0], "keep2-00", *args[1:])["stop"]
    state = replay.decision(*args, ["keep2-00"])
    assert state["next_trial"] is None and state["stop"] and not state["retained"]
    assert bool(state["seeds"]["226101"]["unsafe"]) is unsafe
    assert state["seeds"]["226101"]["lost"]["d2-WQ-0"]["reason"] == reason
    assert not state["seeds"]["226102"]["reject"]
    with pytest.raises(ValueError, match="prior retention failure"):
        replay.audit(args[0], "keep2-01", *args[1:])


@pytest.mark.parametrize("issue", ["order", "approval", "actor", "recipe", "calibration", "gpu",
                                   "model", "role", "support", "tracking", "hold", "plan", "slice"])
def test_incomplete_evidence_cannot_advance(study, issue):
    args, scored, meta = study
    root, trial = args[0], "keep2-00"
    roles = scored[trial]["records"]["d2"]
    row = roles["dr226101"]["d2-WQ-0"]
    if issue == "order":
        with pytest.raises(ValueError, match="order"):
            replay.decision(*args, ["keep2-01"])
        return
    if issue == "approval":
        args[2] = "0"*64
    elif issue == "actor":
        (root/"dr226101-v9.npz").write_bytes(b"changed")
    elif issue == "recipe":
        args[4] = "0"*64
    elif issue == "calibration":
        path = root/"jobs-supportempty03/optimized/work/trials/results/supportempty.npz"
        path.write_bytes(b"other")
    elif issue == "gpu":
        meta[trial]["executor"]["gpu_uuid"] = "other"
    elif issue == "model":
        meta[trial]["inputs"]["model"]["revision"] = "changed"
    elif issue == "role":
        roles.pop("prev226102")
    elif issue == "tracking":
        row["transport"]["tracking"]["maximum_error"] = .2
    elif issue == "support":
        row["transport"]["support"]["readback_confirmed"] = False
    elif issue == "hold":
        row["final_hold"] = 79
    else:
        path = root/trial/"plans"/("public.json" if issue == "slice" else "d2.json")
        save(path, replay.read(path)[::-1])
    with pytest.raises(ValueError):
        replay.audit(root, trial, *args[1:])
    assert not (root/("jobs-"+trial)/"transport.json").exists()


def test_combined_review_rescores_raw(study, monkeypatch):
    args, _, _ = study
    replay.audit(args[0], "keep2-00", *args[1:])
    monkeypatch.setattr(replay, "rescore", lambda *a, **kw: dict(status="FAIL"))
    with pytest.raises(ValueError, match="different v2"):
        replay.decision(*args, ["keep2-00"])


@pytest.mark.parametrize("tag,actor", [("base", None), ("prev226101", "prev226101"),
                                       ("off226102", "dr226102")])
def test_static_measurement_calls_all_checks(monkeypatch, tag, actor):
    called = []
    monkeypatch.setattr(replay, "intervention", lambda *a: dict(readback_confirmed=True))
    monkeypatch.setattr(replay, "tracking", lambda *a: "tracking")
    monkeypatch.setattr(replay, "check", lambda *a: "trim")
    monkeypatch.setattr(replay, "replay_trace", lambda *a: "damping")
    monkeypatch.setattr(replay, "replay", lambda z, path, feet: called.append(path))
    raw = {"fault": ""}
    if actor:
        raw["rl_arm_source"] = []
    result = replay._measure(raw, {}, tag, {"feet": []}, {actor: actor}, {})
    assert result["bounded"] and all(result[k] == k for k in ("tracking", "trim", "damping"))
    assert called == ([Path(actor)] if actor else [])
    monkeypatch.setattr(replay, "intervention", lambda *a: dict(readback_confirmed=False))
    with pytest.raises(ValueError, match="gravity"):
        replay._measure(raw, {}, tag, {"feet": []}, {actor: actor}, {})
