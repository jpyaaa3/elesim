"""Two independent stage-two motion panels and the evidence binding at admission."""
import json

import pytest

from workbench.research.analysis import go2_gen2_stage_two_admission as gate
from workbench.research.support.go2_gen2_stage_two_development import scene_id


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))
    return gate.fingerprint(path)


def family(split="A"):
    result = []
    for s in gate.STRATA[2]:
        for i in range(4):
            for d in gate.COMMANDS:
                name = f"{split}-{s}-{i}-{d}"
                scores, mask = {}, {}
                for tag in gate.LABELS:
                    scores[tag] = dict(passed=True, reached=True, independent=True,
                                       solver_free=True, execution="finished", ticks=720,
                                       sha256=gate.digest([name, tag]), effect=dict(applied=True, next_tick=True),
                                       first_violation=None, reason="", violations=[], roll=7., pitch=5.,
                                       tracking_error=2., brake_peak_mm=20., brake_slip_mm=17.,
                                       brake_net_deg=0., stable_tick=201, unloaded_ms=5, fault="")
                    mask[tag] = (False,)*200 + (True,)*100
                result.append(gate.Observation(dict(scene=gate.digest(name), split=split,
                                                    key=d, name=name, stratum=s, n=420),
                                               scores, mask))
    return result


def tracking_failure(row, seed="226101"):
    for role in ("dr"+seed, "prev"+seed, "off"+seed, "base"):
        row.scores[role].update(passed=False, violations=[[350, "tracking"]],
                                first_violation=350, reason="tracking")


def test_both_splits_at_exact_limit():
    panels = []
    for split in "AB":
        rows = family(split)
        for index in (0, 33, 66):
            tracking_failure(rows[index])
        result, pair = gate.summarize(split, rows, gate.digest("bundle"))
        assert not result["stop"] and result["missing"] == 0
        assert result["seeds"]["226101"]["passed"] == 93
        assert result["seeds"]["226102"]["passed"] == 96
        assert result["seeds"]["226101"]["comparisons"]["off226101"]["common"] == 93
        panels.extend(pair)
    assert sorted(gate.paired_motion(2, panels, gate.SEEDS).values()) == [93, 93, 96, 96]


@pytest.mark.parametrize("fault", ["direction", "stratum", "stand", "revoked", "tilt",
                                   "recovery", "exposure", "previous", "off", "aborted"])
def test_stop_at_first_decisive_batch(fault):
    rows = family()[:40]
    if fault in ("direction", "stratum", "previous", "off"):
        tracking_failure(rows[0])
        if fault in ("direction", "stratum"):
            tracking_failure(rows[32 if fault == "direction" else 1])
        else:
            rows[0].scores[("prev" if fault == "previous" else "off")+"226101"]["passed"] = True
    elif fault in ("stand", "revoked"):
        first = (True,)*5 if fault == "revoked" else ()
        last = 100 if first else 99
        rows[0].stand["dr226101"] = first+(False,)*(300-last-len(first))+(True,)*last
    else:
        rows[0].scores["dr226101"].update({
            "tilt": dict(pitch=15.01), "exposure": dict(reached=False),
            "recovery": dict(violations=[[238, "recovery"]]), "aborted": dict(execution="aborted"),
        }[fault])
    report, _ = gate.summarize("A", rows, "id")
    assert report["stop"] and report["executed"] == 40 and report["missing"] == 56
    assert report["seeds"]["226101"]["reject"]
    expected = {"direction": "half_step", "stratum": "hold"}.get(fault, "rollback")
    assert report["seeds"]["226101"]["action"] == expected
    assert not report["seeds"]["226102"]["reject"]


def test_one_seed_without_credit_and_partial_panel():
    rows = family()
    for o in rows:
        o.scores["dr226102"]["effect"]["next_tick"] = False
    assert not gate.summarize("A", rows[:95], "id")[0]["stop"]
    report, _ = gate.summarize("A", rows, "id")
    assert report["stop"] and report["seeds"]["226102"]["responded"] == 0
    rows[0].scores.pop("prev226101")
    with pytest.raises(ValueError, match="incomplete pairs"):
        gate.summarize("A", rows, "id")


def test_check_both_registrations_even_when_only_a_requested(tmp_path):
    exposed = [gate.digest("exposed")]
    registry = dict(stage=2, criteria_version=2, attempt=0, panel_sha256={}, splits={}, seeds={},
                    history={k:{gate.digest(k):exposed.copy()} for k in ("train", "screen", "regression")},
                    exposed=exposed)
    for split in "AB":
        combined = []
        registry["splits"][split] = {}
        for batch in gate.development_batches(0):
            if batch.split != split:
                continue
            cases = []
            for d in gate.COMMANDS:
                n = (400 if split == "A" else 550) + len(combined)
                c = dict(name=batch.name+d, n=n, tail=300, key=d, split=split, stratum=batch.stratum)
                if batch.stratum != "arm_switch":
                    c["gen2_carry"] = {"expected": {"mode":"G"}}
                else:
                    c["switch"] = [[200, [0., 0., .8]]]
                if batch.stratum != "load":
                    c.update(dynamic=True, gen2_probe={"q":[[0., 0., 0., 0.]]})
                c["scene"] = scene_id(c)
                cases.append(c)
                combined.append(c)
            registry["seeds"][split] = batch.seed
            registry["splits"][split][batch.name] = save(tmp_path/batch.name/"plans/public.json", cases)
        registry["panel_sha256"][split] = save(tmp_path/(split+".json"), combined)
    approval = dict(weights={k:gate.digest(k) for k in gate.ACTORS}, gpu_uuid=gate.GPU,
                    stage=2, criteria_version=2,
                    registration_sha256=save(tmp_path/"registration.json", registry))
    assert len(gate._registration(tmp_path, approval)) == 24
    registry["exposed"].append(cases[-1]["scene"])
    registry["exposed"].sort()
    registry["history"]["train"][gate.digest("train")].append(cases[-1]["scene"])
    approval["registration_sha256"] = save(tmp_path/"registration.json", registry)
    with pytest.raises(ValueError, match="exposed"):
        gate._registration(tmp_path, approval)
    registry["exposed"].remove(cases[-1]["scene"])
    registry["history"]["train"][gate.digest("train")].remove(cases[-1]["scene"])
    approval["registration_sha256"] = save(tmp_path/"registration.json", registry)
    (tmp_path/"B.json").write_text("[]")
    with pytest.raises(ValueError, match="fingerprint"):
        gate._registration(tmp_path, approval)


def test_device_and_source_binding():
    weights = {tag:gate.digest(tag) for tag in gate.ACTORS}
    plan = gate.digest("schedule")
    inputs = {k:{".":{"sha256":v}} for k,v in dict(weights, cases=plan).items()}
    inputs.update(research={}, sim_source={}, engine={}, model={}, sim_yaml={})
    meta = dict(complete=True, accepted=True, inputs=inputs,
                executor=dict(gpu_uuid=gate.GPU, roles={"sim":{"image_id":"A"}}))
    approval = dict(weights=weights, gpu_uuid=gate.GPU)
    bundle = gate._batch_inputs(meta, approval, plan)
    meta["inputs"]["research"]["new"] = "B"
    assert bundle != gate._batch_inputs(meta, approval, plan)
    meta["executor"]["gpu_uuid"] = next(g for g in gate.GPU_IDS if g != gate.GPU)
    with pytest.raises(ValueError, match="GPU"):
        gate._batch_inputs(meta, approval, plan)
    approval.update(gpu_uuid=meta["executor"]["gpu_uuid"])
    assert bundle != gate._batch_inputs(meta, approval, plan)
    with pytest.raises(ValueError, match="input changed"):
        gate._batch_inputs(meta, approval, "wrong")


def test_screen_public_inputs_must_be_preregistered(tmp_path):
    plans = tmp_path/"review"/"plans"
    save(plans/"public.json", [dict(name="screen", n=400, key="SE")])
    plan = save(plans/"d2.json", [])
    report = save(tmp_path/"jobs-review/transport.json", dict(
        public_only=True, promote=False, trial="review", weights={}, plan=plan))
    decision = save(tmp_path/"review-decision.json", dict(
        weights={}, promote=False, inputs={"review":report}))
    prereg = save(tmp_path/"registration.json", dict(history={"screen":{}}))
    approval = dict(screen="review", screen_sha256=decision, weights={}, registration_sha256=prereg)
    with pytest.raises(ValueError, match="screen omitted"):
        gate._screen(tmp_path, approval, set())


def test_order_public_evidence_and_non_promotion(tmp_path, monkeypatch):
    groups = {"A":family(), "B":family("B")}
    cases = {s:[o.case for o in rows] for s,rows in groups.items()}
    pin = save(tmp_path/"approval.json", dict(gpu_uuid=gate.GPU, weights={}, registration_sha256="pin"))
    monkeypatch.setattr(gate, "_screen", lambda *_: None)
    monkeypatch.setattr(gate, "_registration", lambda *_: cases)
    monkeypatch.setattr(gate, "_load", lambda _, name, *args: ("bundle", groups[name]))
    monkeypatch.setattr(gate, "fingerprint", lambda _: gate.STAND)
    def result(*prefix):
        return gate.audit(tmp_path, tmp_path/"approval.json", pin, prefix)
    assert result()["unexecuted"] == ["A", "B"]
    with pytest.raises(ValueError, match="out-of-order"):
        result("B")
    assert result("A")["eligible_for_B"]
    assert result("A")["next_trial"] == "B"
    pair = result("A", "B")
    assert pair["paired_motion"] and pair["retention_required"] and not pair["promote"]
    groups["A"][0].scores["dr226101"]["pitch"] = 19.
    assert result("A")["stop"] and result("A")["next_trial"] is None
    with pytest.raises(ValueError, match="after rejection"):
        result("A", "B")


@pytest.mark.parametrize("delta", [{"public_only": True}, {"split": "B"}, {"promote": True},
                                   {"analysis_only": False}, {"weights": {}}, {"plan": "stale"}])
def test_development_rejects_public_or_unmatched_transport(tmp_path, monkeypatch, delta):
    name = "dev2Aload0"
    job = tmp_path/("jobs-"+name)
    pin = save(tmp_path/name/"plans/d2.json", [])
    save(job/"optimized/work/trials/engine.json", {"native": gate.NATIVE})
    summary = dict(trial=name, split="A", public_only=False, promote=False,
                   analysis_only=True, weights={"tag":"pin"}, plan=pin)
    save(job/"transport.json", {**summary, **delta})
    monkeypatch.setattr(gate, "verify", lambda *_: {})
    monkeypatch.setattr(gate, "_batch_inputs", lambda *_: "bundle")
    with pytest.raises(ValueError, match="public or unregistered"):
        gate._load(tmp_path, name, [{"split":"A"}], {"weights":summary["weights"]}, {})


def test_restart_is_not_covered_by_a_final_stand():
    ev = dict(bounded=True, delivery=dict(reached=True), torque=dict(readback=True),
              rates=dict(complete=True), restart=dict(restarted_on_time=False))
    with pytest.raises(ValueError, match="restart"):
        gate._delivery(dict(stratum="arm_switch", gen2_restart="stand"), dict(transport=ev, reached=True))


def test_validated_motion_rejects_different_assembly_and_rail():
    case = dict(stratum="load_arm", gen2_carry=dict(
        expected=dict(mode="H", payload=dict(mass_kg=.5), model_sha256="model"),
        certificate=dict(rail=dict(span_mm=65))))
    ev = dict(bounded=True, mode="H", load_kg=.5, plant_sha256="model",
              geometry=dict(bounded=True), arm=dict(readback_confirmed=True),
              rates=dict(complete=True), rail_error_mm=.2, span_mm=64.)
    row = dict(transport=ev, reached=True)
    gate._delivery(case, row)
    ev["span_mm"] = 32.
    with pytest.raises(ValueError, match="rail"):
        gate._delivery(case, row)
    ev["plant_sha256"] = "other"
    with pytest.raises(ValueError, match="payload"):
        gate._delivery(case, row)
