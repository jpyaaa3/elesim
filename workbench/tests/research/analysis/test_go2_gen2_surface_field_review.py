"""Synthetic decision chains only. Never materialize field inputs or run Sim."""
from copy import deepcopy
import json

import pytest

from workbench.research.analysis import go2_gen2_surface_field_review as review
from workbench.research.analysis.go2_gen2_public_record import frozen
from workbench.research.analysis.go2_robust_acceptance_registry import digest, fingerprint
from workbench.research.support.go2_gen2_surface_field_registration import SEEDS, _worker_record
from workbench.tests.research.analysis.test_go2_gen2_surface_field_admission import _completed, _device
from workbench.tests.research.analysis.test_go2_gen2_surface_field_gate import _fail


def _store(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    frozen(file, data)
    return fingerprint(file)


def _chain(root, monkeypatch, length, *, stop=False, forged=None):
    """Replay the real gates on synthetic observations in place of the NPZ reader."""
    source = root/"calibration"
    device, history_pin = _device(), digest("history")
    paths = {tag: source/tag for tag in device["weights"]}
    history = dict(weights=device["weights"], controller=device["controller"],
                   excluded=[digest("prior")], promote=False)
    excluded_pin = digest(history)

    def verified(path, pin, *, brake):
        assert brake == "first248"
        assert path == source and pin == history_pin
        return history, excluded_pin

    monkeypatch.setattr(review, "_verified_history", verified)
    order = list(review.batches())
    prior = _completed(length)
    if stop:
        _fail(prior[-1][2][0], prior=True)
    # Unexecuted batches have IDs only. Opening their plans would fail.
    scenes = {s: [digest([s, i]) for i in range(96)] for s in SEEDS}
    plans = {b.name: digest(["future", b.name]) for b in order}
    for i, (trial, _, observations) in enumerate(prior):
        start = i*8 % 96
        scenes[order[i].split][start:start+8] = [o.case["scene"] for o in observations]
        plans[trial] = _store(root/trial/"plans/public.json", [o.case for o in observations])
    manifest = dict(stage=3, version=15, criteria_version=2, seeds=SEEDS, plans=plans,
                    panels={b.name: digest(b.name) for b in order}, weights=device["weights"],
                    history_sha256=history_pin, controller=device["controller"], promote=False,
                    scenes=scenes, excluded_sha256=excluded_pin)
    if forged == "order":
        scenes["A"][:2] = scenes["A"][1::-1]
    if forged == "reuse":
        scenes["B"][-1] = history["excluded"][0]
    pin = device["registration_sha256"] = _store(root/"registration.json", manifest)
    device["receipt_sha256"] = _store(root/review.RECEIPT, _worker_record(manifest, pin))
    identity = review._identity(device, history_pin)
    approvals = [review.decision(identity, [])]
    if forged == "initial":
        approvals[0]["eligible_for_B"] = True
    previous_pin = _store(root/"approvals/00.json", approvals[0])
    completed, raw, calls = [], {}, []
    for i, (trial, _, observations) in enumerate(prior, 1):
        plan = _store(root/trial/"plans/d2.json", dict(synthetic=trial))
        result = dict(identity, trial=trial, plan=plan, decision_sha256=previous_pin,
                      prior_inputs=approvals[-1]["inputs"], scores=[o.scores for o in observations])
        if forged == "prior":
            result["decision_sha256"] = "0"*64
        if forged == "inputs":
            result["prior_inputs"] = {"bypass": digest("bypass")}
        raw[trial] = (deepcopy(result), observations)
        pin = _store(root/("jobs-"+trial)/"transport.json", result)
        completed.append((trial, pin, observations))
        state = review.decision(identity, completed)
        if forged == "verdict" and i == 1:
            state["splits"]["A"]["seeds"]["226101"]["passed"] += 1
        if forged == "omit" and i == length:
            state["inputs"].pop(trial)
        approvals.append(state)
        previous_pin = _store(root/f"approvals/{i:02}.json", state)

    def audit(folder, trial, **kwargs):
        number = len(calls)
        path = root/f"approvals/{number:02}.json"
        assert folder == root and order[number].name == trial
        assert kwargs == dict(source=source, device=device, paths=paths, history_pin=history_pin,
                              authorization=(path, fingerprint(path)))
        calls.append(trial)
        result, observations = raw[trial]
        if forged == "raw":
            result["scores"][0]["base"]["pitch"] += 1.
        if forged == "changed":
            path.write_text("{}")
        return result, observations

    monkeypatch.setattr(review, "audit", audit)
    return dict(source=source, device=device, paths=paths, history_pin=history_pin,
                approvals=approvals), calls


@pytest.mark.parametrize("count", [12, 24])
def test_full_replay_and_exact_boundary_are_read_only(tmp_path, monkeypatch, count):
    args, calls = _chain(tmp_path, monkeypatch, count)
    state = args["approvals"][-1]
    pins = {p: fingerprint(p) for p in tmp_path.rglob("*.json")}
    result = review.review(tmp_path, **args)
    json.dumps(result, allow_nan=False)
    assert pins == {p: fingerprint(p) for p in tmp_path.rglob("*.json")}
    assert calls == list(state["inputs"])
    assert len(result["approval_pins"]) == count+1
    assert result["splits"] == state["splits"] and result["inputs"] == state["inputs"]
    assert result["physical_runs"] == count*72 and result["executed"] == count*8
    assert result["can_enter_B"] is (count == 12)
    assert result["motion_passed"] is result["paired_motion"] is (count == 24)
    assert result["next_action"] == ("evaluate_B" if count == 12 else "retention")
    assert result["analysis_only"] and result["retention_required"]
    assert not result["stop"] and not result["promote"] and not result["final_accepted"]


def test_rejected_prefix_cannot_open_another_batch(tmp_path, monkeypatch):
    args, calls = _chain(tmp_path, monkeypatch, 1, stop=True)
    result = review.review(tmp_path, **args)
    assert result["stop"] and result["next_action"] == "stop" and result["executed"] == 8
    assert not result["motion_passed"] and not result["can_enter_B"] and not result["promote"]
    assert result["splits"]["A"]["seeds"]["226101"]["action"] == "rollback"
    assert result["splits"]["B"]["executed"] == 0 and len(calls) == 1
    calls.clear()
    args["approvals"].append(args["approvals"][-1])
    with pytest.raises(ValueError, match="continued"):
        review.review(tmp_path, **args)
    assert len(calls) == 1


def test_eligible_but_unfinished_prefix_is_not_a_review(tmp_path, monkeypatch):
    args, _ = _chain(tmp_path, monkeypatch, 1)
    with pytest.raises(ValueError, match="unfinished"):
        review.review(tmp_path, **args)
    for bad in ([], args["approvals"][:1], args["approvals"]*13):
        with pytest.raises(ValueError, match="decisions"):
            review.review(tmp_path, **dict(args, approvals=bad))


@pytest.mark.parametrize("forged,pattern", [
    ("order", "scene order"), ("reuse", "reused"), ("initial", "initial"),
    ("prior", "unbound"), ("inputs", "unbound"), ("raw", "replay disagrees"),
    ("verdict", "cumulative"), ("omit", "sequence"), ("changed", "fingerprint"),
])
def test_rejects_tampered_prefix_even_with_fresh_hashes(tmp_path, monkeypatch, forged, pattern):
    args, calls = _chain(tmp_path, monkeypatch, 2, stop=True, forged=forged)
    with pytest.raises(ValueError, match=pattern):
        review.review(tmp_path, **args)
    if forged in ("initial", "reuse", "prior", "inputs"):
        assert not calls
    if forged == "verdict":
        assert len(calls) == 1


@pytest.mark.parametrize("file", ["approvals/00.json", "approvals/01.json", "registration.json",
                                   "jobs-dev3Afriction0/transport.json", "dev3Afriction0/plans/d2.json",
                                   "dev3Afriction0/plans/public.json"])
def test_rejects_changed_bytes_even_when_decoded_json_is_identical(tmp_path, monkeypatch, file):
    args, _ = _chain(tmp_path, monkeypatch, 1, stop=True)
    with (tmp_path/file).open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="fingerprint"):
        review.review(tmp_path, **args)


def test_rejects_indirect_or_omitted_approval(tmp_path, monkeypatch):
    args, calls = _chain(tmp_path, monkeypatch, 1, stop=True)
    path = tmp_path/"approvals/01.json"
    _store(path.with_name("02.json"), args["approvals"][-1])
    with pytest.raises(ValueError, match="stale"):
        review.review(tmp_path, **args)
    calls.clear()
    moved = path.rename(tmp_path/"elsewhere")
    path.symlink_to(moved)
    with pytest.raises(ValueError, match="symlink"):
        review.review(tmp_path, **args)
    assert not calls


@pytest.mark.parametrize("tag,brake", [("toe413", "joint413"), ("toe370", "buffer370")])
def test_independent_review_uses_selected_brake(tmp_path, monkeypatch, tag, brake):
    identity = review._identity(dict(_device(), controller=tag), digest("history"))
    history = dict(controller=tag, weights=identity["weights"], excluded=[digest("held")], promote=False)
    scenes = {key: [digest([key, i]) for i in range(review.SIZE)] for key in ("A", "B")}
    manifest = dict(excluded_sha256=digest(history), scenes=scenes)
    monkeypatch.setattr(review, "_registry", lambda *args: manifest)

    def verify(source, pin, **kwargs):
        assert kwargs == {"brake": brake} and pin == digest("history")
        return history, digest(history)

    monkeypatch.setattr(review, "_verified_history", verify)
    assert review._registration(tmp_path, tmp_path, identity) == manifest
