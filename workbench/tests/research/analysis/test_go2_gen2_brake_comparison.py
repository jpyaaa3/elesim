from hashlib import sha256
import json

import pytest

from workbench.research.analysis import go2_gen2_brake_comparison as audit
from workbench.research.analysis.go2_gen2_brake_screen import COMMANDS, SEEDS, digest, screen, verdict
from workbench.research.analysis.go2_robust_acceptance_trials import check_condition


def trial(case, name, *, bounded=True, fault="", tracking=False):
    n = case["n"]
    tick = n+(144 if fault else 300)
    proof = dict(observed=tick-n, required=100, tail=0 if fault else 118,
                 margin=-100 if fault else 18, ok=not fault, relapse=False, revoked_tick=None)
    stop = dict(strict=proof.copy(), functional=proof.copy(), fault=fault, release=n,
                profile="random", ticks=tick, complete=not fault, tilt=3., first_excess_tick=None,
                worst_tilt_tick=84, final_writer=dict(owner=2, mode="position", tick=tick-1,
                                                     non_single=dict(ticks=0)))
    for k in ("low_body", "support_loss", "recovery", "reposition"):
        stop[k] = dict(first_tick=None, ticks=0)
    pin = digest(name)
    replay = dict(sha256=pin)
    events = [(tick, "early_termination"), (tick, fault)] if fault else []
    if fault == "unloaded_stand":
        replay.update(status="FAIL", fault=fault, complete=False, promote=False, physical_ticks=tick,
                      hold_loss=dict(trigger_tick=tick-1, hold_tick=n+120, loads_n=[5., 6., 8., 9.]))
    if fault in ("body_envelope", "lost_support"):
        field = "low_body" if fault == "body_envelope" else "support_loss"
        stop[field] = dict(first_tick=tick, ticks=1)
    if tracking:
        events.append((350, "tracking"))
    raw = dict(criteria_version=2, profile="random", release=n, ticks=tick, fault=fault,
               status="FAIL" if events else "PASS", violations=events, solver_free=True, independent=True)
    record = verdict(raw, stop, bounded)
    identity = [digest(case["name"]), *check_condition(case, case, tail=300), n]
    record.update(identity=identity, public_sha256=digest(case), sha256=pin,
                  violations=events, stop=stop, replay=replay)
    motion = dict(motion=raw["status"], reason=min(events, default=(0, ""))[1],
                  identity=identity.copy(), sha256=pin, bounded=bounded, passed=bounded and not events)
    return motion, record


@pytest.fixture
def panel():
    public = [dict(key=key, scene=digest(i), name=f"case-{i}", n=420+i, tail=300, dynamic=True)
              for i, key in enumerate(list(COMMANDS)*2)]
    motion, rows = {}, {}
    for c in public:
        for role in ("dr", "off", "prev"):
            for seed in SEEDS:
                k = role+seed+"-"+c["name"]
                motion[k], rows[k] = trial(c, k)
    return public, motion, rows


@pytest.mark.parametrize("tag", ["dr", "off", "prev"])
def test_unconfirmed_delivery_blocks_comparison_on_either_side(panel, tag):
    cases, motion, rows = panel
    k = tag+"226101-case-0"
    motion[k], rows[k] = trial(cases[0], k, bounded=False)
    assert screen(cases, rows, halves=2, controls=True)["practical_pass"] is (tag != "dr")
    out = audit.compare(*panel)
    assert out["held"] == {k:"unconfirmed_delivery"} and out["status"] == "HOLD"
    assert not out["practical_pass"] and not out["promote"]


@pytest.mark.parametrize("fault", ["unloaded_stand", "lost_support", "body_envelope"])
def test_protected_failure_requires_physical_corroboration(panel, fault):
    cases, motion, rows = panel
    k = "prev226102-case-10"
    motion[k], rows[k] = trial(cases[10], k, bounded=False, fault=fault)
    result = audit.compare(*panel)
    assert result["protected"] == {k:fault} and result["status"] == "PASS"
    if fault == "unloaded_stand":
        rows[k]["replay"]["hold_loss"]["loads_n"][0] = 5.01
    else:
        field = "low_body" if fault == "body_envelope" else "support_loss"
        rows[k]["stop"][field]["first_tick"] -= 1
    assert audit.compare(*panel)["held"] == {k:"unverified_interruption"}


def test_candidate_protection_is_a_failure_and_unknown_fault_is_held(panel):
    cases, motion, rows = panel
    k = "dr226102-case-3"
    motion[k], rows[k] = trial(cases[3], k, bounded=False, fault="unloaded_stand")
    assert audit.compare(*panel)["status"] == "FAIL"
    motion[k], rows[k] = trial(cases[3], k, bounded=False, fault="unknown")
    assert audit.compare(*panel)["status"] == "HOLD"


def test_no_masking_of_lost_control_success(panel):
    cases, motion, rows = panel
    k = "dr226101-case-2"
    motion[k], rows[k] = trial(cases[2], k, tracking=True)
    assert audit.compare(*panel)["status"] == "FAIL"
    for role in ("prev", "off"):
        k = role+"226101-case-2"
        motion[k], rows[k] = trial(cases[2], k, tracking=True)
    assert audit.compare(*panel)["practical_pass"]


@pytest.mark.parametrize("field", ["sha256", "passed", "reason", "release", "clock", "stop"])
def test_incompatible_evidence_cannot_be_counted(panel, field):
    _, motion, rows = panel
    k = "off226101-case-0"
    if field == "release":
        motion[k]["identity"][-1] += 1
    elif field == "clock":
        rows[k]["stop"]["ticks"] -= 1
    elif field == "stop":
        rows[k]["stop"]["functional"]["margin"] -= 1
    else:
        motion[k][field] = False
    with pytest.raises(ValueError):
        audit.compare(*panel)


def test_completed_review_and_inner_pins(tmp_path, monkeypatch, panel):
    def save(name, data):
        raw = (data if isinstance(data, str) else json.dumps(data)).encode()
        (tmp_path/name).write_bytes(raw)
        return sha256(raw).hexdigest()

    def sums(name, pins):
        return save(name, "".join(f"{pin}  {k}\n" for k, pin in pins.items()))

    cases, motion, rows = panel
    monkeypatch.setattr(audit, "PUBLIC", save("public.json", cases))
    review, preflight = {}, {}
    for i in (0, 1):
        half = {c["name"] for c in cases[8*i:8*i+8]}
        for batch in ("dr", "off_prev"):
            name = f"screen788{batch}{i}"
            auth = dict(trial=name, public=audit.PUBLIC, gpu_uuid="gpu1", image="sim",
                        screen_bundle=digest("bundle"), weights={})
            preflight[name+".auth.json"] = save(name+".auth.json", auth)
            keys = [k for k in rows if k.split("-", 1)[1] in half
                    and k.startswith("dr") == (batch == "dr")]
            a, b = name+".motion.json", name+".rows.json"
            one = save(a, dict(records={k:motion[k] for k in keys}, analysis_only=True, promote=False))
            review[b] = save(b, {k:rows[k] for k in keys})
            review[name+".ok"] = sums(name+".ok", {a:one, b:review[b]})
    review["preflight.ok"] = sums("preflight.ok", preflight)
    review["gate3.json"] = save("gate3.json", screen(cases, rows, halves=2, controls=True))
    pin = sums("review.ok", review)
    result = audit.audit_panel(tmp_path, tmp_path/"public.json", review_sha256=pin)
    assert result["checked"] == 96 and result["practical_pass"] and not result["promote"]
    save("screen788off_prev0.motion.json", {})
    with pytest.raises(ValueError, match="fingerprint"):
        audit.audit_panel(tmp_path, tmp_path/"public.json", review_sha256=pin)
