"""Physical yaw changes, registered gripper paths and paired v2 turn gates."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_turn_review as review
from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_robust_acceptance_trials import movement
from workbench.research.support.go2_gen2_turn_panel import materialize
from workbench.tests.research.analysis.test_go2_gen2_brake_comparison import trial
from workbench.tests.research.support.go2_gen2_phase_fixture import registered_inputs
from workbench.tests.research.support.test_go2_gen2_turn_panel import _ideal_body


@pytest.fixture(scope="module")
def public():
    return materialize(registered_inputs())


def test_time_to_measured_reversal_and_held_translation(public):
    for c in public:
        at = c["switch"][0][0]
        u = commanded(c, c["n"]+c["tail"])
        u[at:at+7, 2] *= -1.
        rows = _ideal_body(u)
        rows[:, 56:] = commanded(c, c["n"]+c["tail"])
        rows[at+1, 1:3] = rows[at, 1:3]
        ready = (np.arange(len(rows)) == 0) | (np.arange(len(rows)) > c["n"])
        _, errors = movement(rows, c, ready, rules=review.RANDOM)
        turn = review._response(rows, c, dict(violations=errors))
        assert turn["first_new_sign_ms"] == 80 and turn["confirmed_new_sign_ms"] == 120
        assert turn["observed_after_ticks"] == c["n"]-at
        assert turn["held_axis"] == ("x" if c["key"][0] in "WS" else "y")
        assert turn["translation_ticks"] == 40 and turn["interrupted_ticks"] == 1
        assert turn["first_interruption_tick"] == at+1 and turn["minimum_along_mps"] == 0.
        with pytest.raises(ValueError, match="interruption"):
            review._response(rows, c, dict(violations=[]))


def test_no_extrapolation_or_confirmation_from_a_single_yaw_sample(public):
    c = public[0]
    at = c["switch"][0][0]
    rows = _ideal_body(commanded(c, c["n"]))
    before = review._response(rows[:at+1], c, dict(violations=[]))
    assert before["observed_after_ticks"] == 0 and before["first_new_sign_ms"] is None
    short = review._response(rows[:at+2], c, dict(violations=[]))
    assert short["first_new_sign_ms"] == 10 and short["confirmed_new_sign_ms"] is None
    assert short["translation_ticks"] == 11


@pytest.mark.parametrize("label,batch", [
    ("dr226101", "overlap"), ("off226102", "control"), ("prev226101", "overlap")])
def test_replay_uses_switched_walk_and_original_arm(public, monkeypatch, tmp_path, label, batch):
    registry = review.roles if label.startswith("dr") else review.roles.controls
    monkeypatch.setattr(review.roles, "_checkpoint", lambda tag, v, path, pin: dict(path=path, sha256=pin))
    weights = {tag: str(tmp_path/(tag+".npz")) for tag in registry.WEIGHTS}
    plan = registry.expand(public, weights, batch=batch)
    case = next(c for c in plan if c["gen2_screen"] == label)
    source = public[0 if batch == "overlap" else 8]
    n, at = source["n"], source["switch"][0][0]
    path = tmp_path/(case["name"]+".npz")
    np.savez(path, case=json.dumps(dict(case, boot=True)), plan_hash="p",
             rl_checkpoint=case["robust"]["sha256"], rows=_ideal_body(commanded(source, n+300)))
    pin = review.fingerprint(path)
    motion, row = trial(source, case["name"])
    initial, command, environment, _ = motion["identity"]
    raw = dict(criteria_version=2, profile="random", release=n, ticks=n+300, fault="",
               status="PASS", violations=[], solver_free=True, independent=True, reason="", windows=[],
               initial_hash=initial, command_hash=command, environment_hash=environment)

    def rescore(file, condition, stand, role, *, v2):
        assert path == file and condition == source and v2
        assert role == ("off" if label.startswith("off") else "candidate")
        return raw

    def arm(actual, z, registered, q):
        assert actual == case and registered == source
        np.testing.assert_array_equal(q, review.commanded_path(review.roles.source(source)))
        return dict(observed_ticks=n+300, release=n, complete=True, fault="",
                    overlap_planned=batch == "overlap", motion_verified=True)

    dispatch = dict(physical_ticks=n+300, release=n, complete=True, fault="", switch_tick=at,
                    dispatch_tick=at)
    calls = []
    monkeypatch.setattr(review, "rescore", rescore)
    monkeypatch.setattr(review, "_motion", lambda z, c, r, s: calls.append((c, r)))
    monkeypatch.setattr(review.audit.phase.arm, "_measure", arm)
    monkeypatch.setattr(review.audit.phase, "_exposure",
                        lambda m: dict(four_axis=True, during_brake=batch == "overlap"))
    monkeypatch.setattr(review, "measure_stop", lambda c, z, s: row["stop"])
    monkeypatch.setattr(review.audit.transport, "tracking", lambda z, c: {})
    monkeypatch.setattr(review.audit.transport, "replay", lambda z, p, f: calls.append(str(p)))
    monkeypatch.setattr(review.audit.transport, "replay_trace", lambda z, s: {})
    monkeypatch.setattr(review.ramp, "check", lambda *args, **kw: dispatch)
    monkeypatch.setattr(review.audit.landing, "audit_file", lambda *args, **kw: dict(sha256=pin))
    args = (case, source, dict(feet=[]), {}, registry)
    proof, measured = review._trial(path, pin, "p", *args)
    assert calls == [(source, raw), case["robust"]["path"]]
    assert measured["passed"] and proof["actor"] == label and proof["precise"]
    assert proof["evidence_sha256"] == review.digest({k: v for k, v in proof.items()
                                                    if k != "evidence_sha256"})
    with pytest.raises(ValueError, match="plan or actor"):
        review._trial(path, pin, "other", *args)
    dispatch["physical_ticks"] -= 1
    with pytest.raises(ValueError, match="clocks"):
        review._trial(path, pin, "p", *args)


def _add(part, registry, c, actor, **kwargs):
    k = actor+"-"+c["name"]
    motion, row = trial(c, k, **kwargs)
    row.update(actor=actor, weight=registry.WEIGHTS[registry.ACTORS[actor]])
    row["evidence_sha256"] = review.digest(row)
    part["motions"][k], part["records"][k] = motion, row


@pytest.fixture
def groups(public):
    def collect(registry, bundle):
        parts = []
        for batch, pairs in review.roles.BATCHES.items():
            part = dict(batch=batch, records={}, motions={}, public="p", profile={},
                        screen_bundle=bundle, gpu_uuid="g")
            for c in public:
                if (c["seed"], c["key"]) in pairs:
                    for actor in registry.ACTORS:
                        _add(part, registry, c, actor)
            parts.append(part)
        return parts

    return *collect(review.roles, "candidate"), collect(review.roles.controls, "control")


def test_complete_paired_halves_required(public, groups):
    first, second, refs = groups
    assert review.assess(public, first)["next_step"] == "second_half"
    assert review.assess(public, first, second)["next_step"] == "controls"
    out = review.assess(public, first, second, references=refs)
    assert out["checked"] == 96 and out["practical_pass"] and not out["promote"]
    with pytest.raises(ValueError):
        review.assess(public, second, first)
    with pytest.raises(ValueError):
        review.assess(public, first, second, references=refs[:1])
    next(iter(first["records"].values()))["weight"] = "other"
    with pytest.raises(ValueError, match="changed turn evidence"):
        review.assess(public, first)


def test_incomplete_exposure_and_protection_are_distinct(public, groups):
    first, second, refs = groups
    _add(refs[1], review.roles.controls, public[9], "off226101", bounded=False)
    held = review.assess(public, first, second, references=refs)
    assert held["status"] == "HOLD" and all("lost" not in seed for seed in held["seeds"].values())
    _add(first, review.roles, public[0], "dr226102", bounded=False, fault="unloaded_stand")
    failed = review.assess(public, first)
    assert failed["status"] == "FAIL" and failed["protected"]


def test_lost_control_success_blocks_passing_aggregate(public, groups):
    first, second, refs = groups
    _add(first, review.roles, public[0], "dr226101", tracking=True)
    assert review.assess(public, first, second)["next_step"] == "controls"
    result = review.assess(public, first, second, references=refs)
    assert result["status"] == "FAIL" and not result["practical_pass"]
