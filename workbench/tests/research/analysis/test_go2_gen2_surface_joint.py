"""Join synthetic field and retention gate outputs, without any physical runs."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from workbench.research.analysis import go2_gen2_surface_joint as joint
from workbench.research.analysis.go2_gen2_surface_field_admission import decision
from workbench.research.analysis.go2_gen2_surface_field_review import _outcome
from workbench.research.support.go2_gen2_surface_keep_sequence import _decision
from workbench.tests.research.analysis.test_go2_gen2_surface_field_admission import _completed
from workbench.tests.research.analysis.test_go2_gen2_surface_field_gate import _fail as field_fail
from workbench.tests.research.analysis.test_go2_gen2_surface_keep_gate import _fail, _group, recipe


def _pin(value):
    return sha256((json.dumps(value, indent=2, allow_nan=False)+"\n").encode()).hexdigest()


def _device(index, controller, screen):
    weights = {tag: joint.digest(tag) for tag in sorted(joint.ACTORS)}
    weights.update(joint.PARENTS)
    return dict(screen=screen,
                controller=controller, weights=weights,
                gpu_uuid=next(k for k, i in joint.GPUS.items() if i == index),
                screen_bundle=joint.digest([index, "bundle"]),
                registration_sha256=joint.digest([index, "registration"]),
                receipt_sha256=joint.digest([index, "receipt"]))


def _field(fb, length=24, fail=None):
    identity = joint._identity(fb["device"], fb["history"])
    complete = _completed(length)
    if fail:
        fail(complete[-1][2][0])
    state = decision(identity, complete)
    prefix = [fb["first"]]+[joint.digest(["field", i]) for i in range(length)]
    pins = {f"approvals/{i:02d}.json": value for i, value in enumerate(prefix)}
    return dict(identity, **_outcome(state, length), prefix=prefix, approval_pins=pins,
                binding=joint.digest(fb), retention_required=True, analysis_only=True,
                **{k: state[k] for k in ("inputs", "splits", "stop", "unexecuted", "executed",
                                          "physical_runs", "paired_motion")})


def _retention(kb, recipe, *, stop=False):
    cases = recipe["cases"][:8] if stop else recipe["cases"]
    scores = {c["name"]: _group(c) for c in cases}
    if stop:
        _fail(scores["flat1"]["dr226101"], reason="support_loss")
    trials = kb["order"][:1] if stop else kb["order"]
    inputs = {name: joint.digest(name) for name in trials}
    prefix = [kb["first"]]+[joint.digest(["keep", i]) for i in range(len(inputs))]
    return dict(_decision(kb, recipe, scores, inputs), binding=_pin(kb), prefix=prefix,
                independently_rescored=True, field_review_required=True)


@pytest.fixture(scope="module", params=[
    ("toe259f", 2, "arc222tip", 1, "first248arm"),
    ("toe370", 1, "bow223tip", 2, "buffer370arm"),
    ("toe413", 1, "bow223tip", 2, "joint413arm"),
])
def bindings(request):
    tag, primary, screen, replay, prior = request.param
    paths = {tag: "/synthetic/"+("dr"+tag[4:]+"-v9.npz" if tag.startswith("prev")
                                 else tag+"-v15.npz") for tag in sorted(joint.ACTORS)}
    fb = dict(history=joint.digest("history"), actors=joint.digest("actors"), device=_device(primary, tag, screen),
              paths=paths, controller=tag, training=False, promote=False, first=joint.digest("A"))
    kb = dict(device=_device(replay, tag, prior), field=_pin(fb), keep=joint.digest("keep"), paths=paths,
              order=[f"keep3-{i:03d}" for i in range(14)], actors=fb["actors"],
              training=False, promote=False, first=joint.digest("retention"))
    return fb, kb


@pytest.fixture(scope="module")
def motion(bindings):
    return _field(bindings[0])


@pytest.fixture
def reports(bindings, motion, recipe):
    fb, kb = bindings
    # Preserve original file key order and emulate the JSON reader's lists.
    return json.loads(json.dumps([motion, _retention(kb, recipe), fb, kb]))


def _join(reports):
    return joint.summarize(*reports, field_pin=_pin(reports[2]), keep_pin=_pin(reports[3]))


def test_two_successes_grant_review_only_and_keep_the_common_deltas(reports):
    result = _join(reports)
    assert result["eligible_for_promotion"] and not result["stop"]
    assert result["retained"] and result["paired_motion"]
    assert not result["promote"] and not result["final_accepted"]
    assert result["executed"] == result["total"] == 192+111
    assert result["physical_runs"] == 9*result["executed"]
    assert result["fingerprint"] == joint.digest(result["evidence"])
    for seed, row in result["seeds"].items():
        assert row["eligible"] and row["responded"] == 192 and row["lost"] == 0
        assert row["safe_and_stand"] == row["executed"] == row["completed"] == row["passed"] == 303
        assert row["recovered"]["off"+seed] == 0
        assert row["B"]["comparisons"]["off"+seed]["median_delta"]["tracking_error"] == -1.
    reports[1]["inputs"]["keep3-013"] = joint.digest("different acquisition")
    assert _join(reports)["fingerprint"] != result["fingerprint"]


def test_a_boundary_alone_cannot_advance(reports):
    reports[0] = _field(reports[2], length=12)
    result = _join(reports)
    assert not result["stop"] and not result["eligible_for_promotion"]
    assert result["executed"] == 96+111 and not result["paired_motion"]


def test_policy_loss_on_first_field_batch_is_not_missing_evidence(reports):
    reports[0] = _field(reports[2], length=1, fail=lambda o: field_fail(o, prior=True))
    result = _join(reports)
    assert result["stop"] and not result["eligible_for_promotion"] and result["retained"]
    assert result["seeds"]["226101"]["lost"] == 1 and result["executed"] == 8+111


def test_new_failure_in_retention_overrides_both_successful_splits(reports, recipe):
    reports[1] = _retention(reports[3], recipe, stop=True)
    result = _join(reports)
    assert result["paired_motion"] and not result["retained"] and result["stop"]
    assert not result["eligible_for_promotion"] and result["executed"] == 192+8
    seed = result["seeds"]["226101"]
    assert seed["retention"]["historical_lost"] == seed["retention"]["unsafe"] == ["flat1"]
    assert seed["safe_and_stand"] == seed["completed_at_least"] == 192+7
    assert seed["completed"] is None and seed["executed"] == 192+8


def test_tracking_shortfall_without_prior_loss_and_actual_recovery(reports):
    reports[0] = _field(reports[2], fail=field_fail)
    result = _join(reports)
    assert result["eligible_for_promotion"]
    assert result["seeds"]["226101"]["B"]["passed"] == 95
    assert result["seeds"]["226102"]["recovered"]["off226102"] == 1
    assert result["seeds"]["226101"]["lost"] == 0


@pytest.mark.parametrize("edit", [
    lambda f, r: f.update(binding=_pin(f)),
    lambda f, r: r.update(binding=joint.digest(r)),
    lambda f, r: r.update(field=joint.digest("wrong field")),
    lambda f, r: f.update(physical_runs=191*9),
    lambda f, r: f["prefix"].pop(),
    lambda f, r: f["splits"]["A"]["seeds"].pop("226101"),
    lambda f, r: r["inputs"].pop("keep3-001"),
    lambda f, r: r.update(independently_rescored=False),
    lambda f, r: r.update(promote=True),
    lambda f, r: r["seeds"]["226102"].update(previous_required=78),
    lambda f, r: r["seeds"]["226101"].update(unsafe=["lost"]),
    lambda f, r: r["seeds"]["226101"]["comparisons"]["base"].update(common=3),
    lambda f, r: r["prefix"].__setitem__(1, f["prefix"][1]),
])
def test_invalid_receipts_or_evidence_are_not_policy_rejections(reports, edit):
    edit(*reports[:2])
    with pytest.raises(ValueError):
        _join(reports)


@pytest.mark.parametrize("edit", [
    lambda s: s.update(physical_response=[], responded=0),
    lambda s: s["direction"]["WQ"].update(passed=10),
    lambda s: s["stratum"]["friction"].update(passed=30),
    lambda s: s.update(lost=["x"]),
    lambda s: s["comparisons"]["prev226101"]["worst_delta"].pop("stable_tick"),
    lambda s: s["comparisons"]["off226101"].update(lost=[joint.digest("omitted")]),
])
def test_a_single_seed_cannot_hide_a_failed_b_gate(reports, edit):
    edit(reports[0]["splits"]["B"]["seeds"]["226101"])
    with pytest.raises(ValueError):
        _join(reports)


def test_keep_cannot_replace_an_actor_even_with_a_new_file_pin(reports):
    report, keep, _, kb = reports
    original = deepcopy(report["weights"])
    kb["device"]["weights"]["dr226101"] = joint.digest("replacement")
    keep["weights"] = kb["device"]["weights"]
    keep["binding"] = _pin(kb)
    assert report["weights"] == original
    with pytest.raises(ValueError):
        _join(reports)


def test_wrong_retention_device_with_recomputed_binding_is_rejected(reports):
    _, keep, fb, kb = reports
    kb["device"]["gpu_uuid"] = fb["device"]["gpu_uuid"]
    keep["binding"] = _pin(kb)
    with pytest.raises(ValueError, match="acquisition devices"):
        _join(reports)
