"""A common braking recovery must not be counted as an RL-only win."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_brake_pairs as brake
from workbench.tests.research.analysis.test_go2_gen2_stage_two_admission import save
from workbench.tests.research.analysis.test_go2_gen2_stage_two_review import samples


def _study(root, label, *, error=None):
    fixed = label == "fixed"
    seed = "226101"
    panel = list(samples().values())[:16]
    inputs, checks, groups = {}, {}, {}
    weights = {tag: brake.digest(tag) for tag in brake.ACTORS}
    for i in range(2):
        trial = label+str(i)
        job = f"jobs-{trial}"
        opt = job+"/optimized/"
        cases, rows, files = [], [], {}
        records = {tag: {} for tag in brake.LABELS}
        for offset, (case, score) in enumerate(panel[i*8:i*8+8]):
            case.update(tail=300, n=420+i*10+offset, gen2_carry={"expected": dict(
                mode="H", payload={"mass_kg": .2}, model_sha256=brake.digest("mass"))})
            case["scene"] = brake.scene_id(case)
            key = case["name"]
            cases.append(case)
            for tag, record in score.items():
                name = tag+"-"+key
                spec = dict(case, name=name, gen2_screen=tag, gen2_stage_two=True)
                if tag != "base":
                    actor = "dr"+tag[3:] if tag.startswith("off") else tag
                    spec["robust"] = dict(mode="gen2", path=actor, sha256=weights[actor])
                    if tag.startswith("off"):
                        spec["ablate"] = "off"
                rows.append(spec)
                record.update(status="PASS", criteria_version=2, ticks=case["n"]+300, release=case["n"],
                              sha256=brake.digest([trial, name]), command_hash=brake.digest(key),
                              initial_hash=brake.digest("initial"), environment_hash=brake.digest("world"),
                              transport=dict(bounded=True, mode="H", load_kg=.2, plant_sha256=brake.digest("mass"),
                                             geometry=dict(bounded=True), arm=dict(readback_confirmed=True)))
                record["authority"]["walk"]["ticks"] = case["n"]
                if i == 0 and not fixed and not offset:
                    record.update(passed=False, status="FAIL", reason="tilt", violations=[[500, "tilt"]])
                if i == 0 and fixed and offset == 1 and tag == "dr"+seed:
                    record.update(passed=False, status="FAIL", reason="tracking", violations=[[350, "tracking"]])
                files[name+".npz"] = record["sha256"]
                records[tag][key] = record
            groups[key] = case["key"], deepcopy(score)
        table = dict(analysis_only=True, public_only=True, promote=False, trial=trial, weights=weights,
                     summary={"load": {str(s): {"passed": sum(r["passed"] for r in records[f"dr{s}"].values())}
                                       for s in brake.SEEDS}}, records={"load": records})
        if error == "reference":
            rows[0]["n"] += 1
        if error == "pair":
            records["base"][cases[0]["name"]]["initial_hash"] = brake.digest("other")
        if error == "pins":
            files[next(iter(files))] = brake.digest("unrelated")
        if error == "inactive":
            records["off226101"][cases[0]["name"]]["authority"]["walk"]["active"] = 1
        if error == "missing":
            del records["prev226102"]
        if error == "effect":
            records["dr226102"][cases[0]["name"]]["effect"]["first_response"] = 2
        save(root/trial/"plans/public.json", cases)
        plan = table["plan"] = save(root/trial/"plans/d2.json", rows)
        inputs[trial] = save(root/job/"transport.json", table)
        checks[job+"/transport.json"] = inputs[trial]
        receipt = save(root/opt/"work/trials/receipt.json", dict(accepted=True, files=files))
        checks[opt+"work/trials/receipt.json"] = receipt
        artifacts = {"work/trials/receipt.json": dict(sha256=receipt)}
        artifacts.update({"work/trials/results/"+key: dict(sha256=h) for key, h in files.items()})
        physical = {k: {".": {"sha256": pin}} for k, pin in dict(weights, cases=plan).items()}
        physical.update(research={"go2_repair_finish.py": {"sha256": brake.digest(label)}},
                        model={}, sim_source={}, sim_yaml={}, engine={"extra": error == "engine"})
        meta = dict(accepted=True, complete=True, inputs=physical, artifacts=artifacts, executor=dict(
            gpu_uuid=sorted(brake.GPU_IDS)[int(fixed)], roles={"sim": {"image_id": "same-image"}}))
        checks[opt+"manifest.json"] = save(root/opt/"manifest.json", meta)
    decision = brake.inspect(groups)
    decision.update(promote=False, diagnostic_only=True, inputs=inputs)
    report = root/label/"decision.json"
    pin = save(report, decision)
    (report.parent/"review.ok").write_text(f"{pin}  decision.json\n"+"".join(
        f"{h}  ../{name}\n" for name, h in checks.items()))
    return str(report.relative_to(root))


def test_paired_losses_controls_exposure_and_no_promotion(tmp_path):
    before = _study(tmp_path, "original")
    after = _study(tmp_path, "fixed")
    result = brake.compare(tmp_path, before, after)
    assert result["analysis_only"] and not result["promote"] and result["paired_scenes"] == 16
    assert result["before"]["gpu"] != result["after"]["gpu"]
    assert result["before"]["raw_replayed"] == []
    a, b = result["seeds"].values()
    assert a["before"]["unsafe"] == a["dr_change"]["recovered"] == a["also_recovered_off"]
    assert len(a["also_recovered_off"]) == 1 and not a["after"]["unsafe"]
    assert len(a["dr_change"]["lost"]) == 1 and a["after"]["failed"] == a["after"]["lost_to_controls"]
    assert len(a["after"]["physical_response"]) == 15
    assert b["after"]["passed"] == 16 and not b["after"]["versus_off"]["recovered"]
    with pytest.raises(ValueError, match="missing or empty file"):
        brake.compare(tmp_path, before, after, raw=True)


@pytest.mark.parametrize("error", ["reference", "pins", "pair", "inactive", "missing", "effect", "engine"])
def test_reject_malformed_even_with_fresh_digest(tmp_path, error):
    before = _study(tmp_path, "original")
    after = _study(tmp_path, "fixed", error=error)
    with pytest.raises((ValueError, KeyError)):
        brake.compare(tmp_path, before, after)


def test_reject_overwritten_summary(tmp_path):
    before = _study(tmp_path, "original")
    after = _study(tmp_path, "fixed")
    p = tmp_path/after
    data = json.loads(p.read_text())
    data["stop"] = False
    save(p, data)
    with pytest.raises(ValueError, match="different decision"):
        brake.compare(tmp_path, before, after)


@pytest.mark.parametrize("first, response", [(4, 5), (3, 4), (4, 4)])
def test_separate_brake_response_after_release(tmp_path, first, response):
    def arm(name, changed):
        rows, write = np.zeros((8, 59)), np.zeros((7, 19))
        if changed:
            write[first, 7] = .2
            rows[response, 10] = 1.
        np.savez(tmp_path/name, rows=rows, write=write, stand=0, arm0=0, history0=0, mu=.8, servo_gain=1.)
        return brake.Arm({"K": ({"n": 4}, {})}, "", "", "", {},
                         {"K": {"dr226101": name, "off226101": name}})

    before = arm("before.npz", False)
    after = arm("after.npz", True)
    if first < 4 or first >= response:
        with pytest.raises(ValueError, match="earlier change"):
            brake._brake_changes(tmp_path, before, after, "226101")
        return
    effect = brake._brake_changes(tmp_path, before, after, "226101")["K"]
    assert effect["dr"]["first_write"] == 4
    assert effect["off"]["first_load_response"] == 5
