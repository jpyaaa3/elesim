"""Synthetic paired receipts for a stopped four-batch static load prefix."""
from copy import deepcopy

import pytest

from workbench.research.analysis import go2_gen2_field248_brake as field
from workbench.research.analysis import go2_gen2_brake_pairs as pairs
from workbench.tests.research.analysis.test_go2_gen2_stage_two_admission import save
from workbench.tests.research.analysis.test_go2_gen2_stage_two_review import samples


def _study(root, monkeypatch, fault=None):
    weights = {tag: pairs.digest(tag) for tag in pairs.ACTORS}
    gpu = sorted(pairs.GPU_IDS)[0]
    original, half = [], []
    for i in range(6):
        panel = []
        for j, key in enumerate(pairs.COMMANDS):
            name = f"A-load-{key}-{i}" if i < 4 else f"half-{key}-{i}"
            expected = dict(mode="H", payload={"mass_kg": .5 if i < 4 else .25},
                            model_sha256=pairs.digest("mass"))
            case = dict(name=name, key=key, stratum="load", n=421+i*8+j,
                        gen2_carry={"expected": expected}, tail=300)
            case["scene"] = pairs.scene_id(case)
            panel.append(case)
        (original if i < 4 else half).append(panel)
    witness = next(iter(samples().values()))[1]
    decision = dict(stage=2, criteria_version=2, inputs={}, weights=weights, gpu_uuid=gpu,
                    promote=False, stop=True, next_trial=None, approval_sha256=pairs.digest("ok"),
                    splits=dict(A=dict(executed=32, seeds={str(s): dict(passed=31, failed=[
                        dict(name=field.FIELD248_FAILURE, tick=550, reason="tilt")]) for s in pairs.SEEDS}),
                                B=dict(executed=0)))
    pins = {}

    def record(trial, cases, part):
        job = f"jobs-{trial}"
        opt = job+"/optimized/"
        rows, files, groups = [], {}, {}
        records = {tag: {} for tag in pairs.LABELS}
        for c in cases:
            key, n = c["name"], c["n"]
            group = deepcopy(witness)
            for tag, row in group.items():
                name = tag+"-"+key
                spec = dict(c, name=name, gen2_screen=tag, gen2_stage_two=True)
                if tag != "base":
                    actor = "dr"+tag[3:] if tag.startswith("off") else tag
                    spec["robust"] = dict(mode="gen2", path=actor, sha256=weights[actor])
                    if tag.startswith("off"):
                        spec["ablate"] = "off"
                rows.append(spec)
                row.update(status="PASS", criteria_version=2, ticks=n+300, release=n,
                           sha256=pairs.digest([trial, name]), command_hash=pairs.digest(key),
                           initial_hash=pairs.digest("initial"), environment_hash=pairs.digest("world"),
                           transport=dict(bounded=True, mode="H", plant_sha256=pairs.digest("mass"),
                                          load_kg=c["gen2_carry"]["expected"]["payload"]["mass_kg"],
                                          geometry=dict(bounded=True), arm=dict(readback_confirmed=True)))
                row["authority"]["walk"]["ticks"] = n
                if ((part == "before" and key == field.FIELD248_FAILURE)
                        or (part == "half" and fault == "unsafe" and key == half[0][0]["name"])
                        or (part == "low" and fault == "loss" and key == original[1][1]["name"])):
                    row.update(passed=False, status="FAIL", reason="tilt",
                               first_violation=550, violations=[[550, "tilt"]])
                files[name+".npz"] = row["sha256"]
                records[tag][key] = row
            groups[key] = c["key"], group
        public = save(root/trial/"plans/public.json", cases)
        plan = save(root/trial/"plans/d2.json", rows)
        receipt = save(root/opt/"work/trials/receipt.json", dict(accepted=True, files=files))
        artifacts = {"work/trials/receipt.json": dict(sha256=receipt)}
        artifacts.update({"work/trials/results/"+key: dict(sha256=h) for key, h in files.items()})
        physical = {k: {".": {"sha256": pin}} for k, pin in dict(weights, cases=plan).items()}
        law = "old" if part == "before" else "altered" if fault == "swap" and part == "high" else "new"
        physical.update(research={"go2_repair_finish.py": {"sha256": pairs.digest(law)}},
                        model={}, sim_source={}, sim_yaml={}, engine={})
        meta = dict(accepted=True, complete=True, inputs=physical, artifacts=artifacts, executor=dict(
            gpu_uuid=gpu, roles={"sim": {"image_id": "same-image"}}))
        manifest = save(root/opt/"manifest.json", meta)
        table = dict(analysis_only=True, public_only=part != "before", promote=False, trial=trial,
                     plan=plan, weights=weights, records={"load": records},
                     summary={"load": {str(s): {"passed": sum(r["passed"] for r in records[f"dr{s}"].values())}
                                       for s in pairs.SEEDS}})
        if part == "before":
            decision["bundle"] = pairs._batch_inputs(meta, decision, plan)
            table.update(approval_sha256=decision["approval_sha256"], bundle=decision["bundle"])
            pins[trial] = dict(public=public, manifest=manifest)
        transport = save(root/job/"transport.json", table)
        return groups, transport, {job+"/transport.json": transport, opt+"manifest.json": manifest,
                                   opt+"work/trials/receipt.json": receipt}

    for trial, cases in zip(field.TRIALS, original):
        decision["inputs"][trial] = record(trial, cases, "before")[1]
    prefix = save(root/"select/development-04.json", decision)
    monkeypatch.setattr(field, "PREFIX", prefix)
    monkeypatch.setattr(field, "INVENTORY", pairs.digest(pins))
    monkeypatch.setattr(field, "FIELD248_PANELS", tuple(
        field.sha256(field._serialize(panel)).hexdigest() for panel in half))
    for part, panels in (("half", half), ("low", original[:2]), ("high", original[2:])):
        groups, inputs, checks = {}, {}, {}
        for i, cases in enumerate(panels):
            trial = f"{part}{i}"
            scores, pin, ledger = record(trial, cases, part)
            groups.update(scores)
            inputs[trial] = pin
            checks.update(ledger)
        gate = pairs.inspect(groups)
        gate.update(diagnostic_only=True, inputs=inputs)
        pin = save(root/part/"decision.json", gate)
        (root/part/"review.ok").write_text(f"{pin}  decision.json\n"+"".join(
            f"{h}  ../{name}\n" for name, h in checks.items()))
    return {k: k+"/decision.json" for k in ("half", "low", "high")}


def test_independent_half_and_full_pairs(tmp_path, monkeypatch):
    args = _study(tmp_path, monkeypatch)
    report = field.assess(tmp_path, **args)
    assert report["motion"] and report["half"]["motion"] and not report["promote"]
    assert [r["seeds"]["226101"]["passed"] for r in report["original"]] == [16, 15]
    assert all(x["passed"] == 32 and x["repaired"] for x in report["seeds"].values())
    assert report["full"][1]["seeds"]["226101"]["also_recovered_off"] == ["A-load-WE-3"]
    with pytest.raises(ValueError, match="missing or empty file"):
        field.assess(tmp_path, raw=True)
    with pytest.raises(ValueError, match="wrong recovery panel"):
        field.assess(tmp_path, half=args["high"])
    with pytest.raises(ValueError, match="both full"):
        field.assess(tmp_path, half=args["half"], high=args["high"])
    (tmp_path/"dev2Aload2/plans/public.json").write_text("[]")
    with pytest.raises(ValueError, match="inventory"):
        field.assess(tmp_path)
    (tmp_path/"select/development-04.json").write_text("{}")
    with pytest.raises(ValueError, match="fingerprint"):
        field.assess(tmp_path)


@pytest.mark.parametrize("fault", ["unsafe", "loss", "swap"])
def test_reject_recovery_with_changed_evidence(tmp_path, monkeypatch, fault):
    args = _study(tmp_path, monkeypatch, fault)
    if fault == "unsafe":
        assert not field.assess(tmp_path, half=args["half"])["half"]["motion"]
        with pytest.raises(ValueError, match="half-step"):
            field.assess(tmp_path, **args)
    elif fault == "swap":
        with pytest.raises(ValueError, match="changed brake"):
            field.assess(tmp_path, **args)
    else:
        result = field.assess(tmp_path, **args)
        assert not result["motion"] and all(x["lost"] for x in result["seeds"].values())
