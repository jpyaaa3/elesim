"""Synthetic public M2 scores. No registration or simulator is needed."""
import json
import sys
import pytest

from workbench.research.analysis import go2_gen2_deadline_fresh_report as report


def samples():
    panels, proof, rows = {}, [], {}
    for i, side in enumerate(("weak", "new")):
        batch = []
        for key in report.fresh.KEYS:
            scene = side + key
            item = dict(scene=scene, side=side, key=key, group="m2", mode="G" if i else "H", kg=.5 if i else 1.)
            proof.append(item)
            case = dict(scene=scene, key=key, name=scene, n=500)
            pauses = []
            if not i:
                case.update(gen2_restart="stand", switch=[[160, []], [380, []]])
                pauses.append(dict(ok=True, release=160, restart=380, first_fresh_cts=380))
            batch.append(case)
            rows[scene] = dict(key=key, scene=scene, role="dr226101-v10", checkpoint=report.V10[226101],
                updates=10, fault="", balance=True, command=True, stand=True, passed=True, observed=True,
                precise_stand=False, violations=[], first_violation=None, first_motion_violation=None,
                tracking=dict(pauses=pauses), material=dict(reached=True), impact=[], ticks=800,
                writer=dict(owner="D2", solver_calls=0, writes=800),
                stop=dict(functional=dict(ok=True), strict=dict(ok=False), fault="", ticks=800,
                          complete=True, release=500, promote=False),
                calibration=dict.fromkeys("writer motor sensor_clock commanded force arm arm_motion floor complete".split(), True),
                arm=dict(mode=item["mode"], payload_kg=item["kg"], tracking=True, reached=True,
                         simultaneous_ticks=20*i, braking_four_axes_ticks=10*i),
                evidence=dict(name="actor-"+scene, plan=report.identity(side), job=f"control118210b{i}",
                              code="code", gpu=report.GPU, receipt=report.identity(i), engine="0"*64,
                              hash=report.identity(scene)))
        panels["m2-"+side] = batch
    return panels, proof, rows


def test_solo_does_not_qualify():
    _, proof, rows = samples()
    for command_misses in range(3):
        result = report.decide(226101, proof, rows)
        assert result["first"] == ("pass" if command_misses <= 1 else "reject")
        assert result["qualification"]["decision"] == ("hold" if command_misses <= 1 else "reject")
        assert not result["promote"] and not result["freeze"]
        rows[proof[command_misses]["scene"]].update(command=False, passed=False)


def test_unknown_exposure_hold_but_early_collapse_reject():
    _, proof, rows = samples()
    scene = proof[-1]["scene"]
    rows[scene]["arm"]["braking_four_axes_ticks"] = 0
    result = report.decide(226101, proof, rows)
    assert result["first"] == "hold"
    assert result["qualification"]["roles"]["candidate"]["unverified"] == [scene]
    rows[scene].update(balance=False, observed=False, fault="body_envelope", passed=False)
    result = report.decide(226101, proof, {scene: rows[scene]})
    assert result["first"] == result["qualification"]["decision"] == "reject"
    assert len(result["qualification"]["roles"]["candidate"]["unrun"]) == 15


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
    path.write_bytes(raw)
    return report.digest(raw)


def build(base, monkeypatch, change=None, *, late=False):
    panels, proof, rows = samples()
    jobs, study, code = ((report.LATE_JOBS, report.LATE_STUDY, report.LATE_CODE) if late
                         else (report.JOBS, report.STUDY, "code"))
    first = next(iter(jobs))
    for i, cases in enumerate(panels.values()):
        for case in cases:
            rows[case["scene"]]["evidence"].update(job=f"control{first}b{i}", code=code)
    if change:
        change(rows)
    source = base / "v2-draw1182"
    folder = source / "v2-qualification1182"
    draw = save(folder / "qualification.json", dict(proof=proof))
    monkeypatch.setattr(report, "DRAW", draw)
    def verify_inputs(root, path, pin):
        assert (root, path, pin) == (source, folder, draw)
        return panels
    monkeypatch.setattr(report.fresh, "panels", verify_inputs)
    seeds = {}
    for number, seed in jobs.items():
        groups = {f"control{number}b{i}": p for i, p in enumerate(panels)}
        spec = dict(board=1, seed=seed, study=study, roles="reference", groups=groups)
        seeds[str(seed)] = dict(spec=spec, inputs={p: report.identity(rows) for p, rows in panels.items()},
                                code=code, plans=[report.identity(s) for s in ("weak", "new")], role="c"*64)
    if late:
        bounds = {s: {k: dict(code=code) for k in ("m2impact-weak", "m2impact-new")} for s in seeds}
        monkeypatch.setattr(report, "LATE_INPUTS", save(base / "v2-frozen1186/inputs.json",
                            dict(seeds=bounds, study="late-m2impact", input_only=True, promote=False)))
    else:
        monkeypatch.setattr(report, "INPUTS", save(base / "v2-frozen1181/inputs.json",
                           dict(seeds={s: {"panel": {"code": "code"}} for s in seeds})))
    frozen = save(base / f"v2-frozen{first[:4]}/inputs.json",
                  dict(seeds=seeds, study=study, input_only=True, promote=False, sealed=False, draw=draw))
    if not late:
        monkeypatch.setattr(report, "FROZEN", frozen)
    name = "v2-control"+first
    kit = base / name
    queue = base / "v2-deadline968" / name
    spec = seeds["226101"]["spec"]
    groups = spec["groups"]
    request = save(kit / "request.json", spec)
    files = save(kit / "files.sha256", request + "  request.json\n")
    job = save(queue / "job.json", dict(kit=name, gpu=1, uuid=report.GPU, pin=files, trials=list(groups)))
    save(queue / "intent.json", dict(request=job))
    remote = "/root/go2-gen2-v2/" + name
    tag = "dr226101"
    role = "c"*64
    plans = {trial: report.identity(panel.split("-")[-1]) for trial, panel in groups.items()}
    stage = save(kit / "stage.sha256", f"{role}  {remote}/{tag}/role.json\n" +
                 "".join(f"{h}  {remote}/{tag}/plans/{groups[t]}.json\n" for t, h in plans.items()))
    acquired = save(kit / "acquisition.ok", f"{role}  {remote}/{tag}/role.json\n{stage}  {remote}/stage.sha256\n"
                    f"{files}  {remote}/files.sha256\n" +
                    "".join(f"{h}  /root/go2-gen2-v2-field413/{t}/plans/d2.json\n" for t, h in plans.items()))
    cfg = save(kit / "registration.json", dict(spec, tag=tag, role=role, source=stage, core=name))
    score = save(kit / "scores.json", dict(seed=226101, study=study, records={"parent": rows},
                                         public=True, sealed=False, promote=False))
    marks = {"scores.json": score, "acquisition.ok": acquired, "stage.sha256": stage,
             "registration.json": cfg, "files.sha256": files}
    review = save(kit / "review.ok", "".join(f"{h}  {remote}/{k}\n" for k, h in marks.items()))
    save(queue / "result.json", dict(state="verified", code=0, review=review, request=job))
    return kit


def test_partial_report(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    text = report.report(tmp_path)
    assert "|118210|226101|16/16|" in text and "|충족|hold|" in text
    assert "|118220|226102|0/16|" in text and "|보류|hold|" in text
    assert "정밀 기립" in text


@pytest.mark.parametrize("key", ["digest", "plans", "role", "code", "inputs", "spec"])
def test_wrong_frozen_binding(tmp_path, monkeypatch, key):
    build(tmp_path, monkeypatch)
    path = tmp_path / "v2-frozen1182/inputs.json"
    data = report.read(path)
    entry = data["seeds"]["226101"]
    if key == "digest":
        path.write_bytes(path.read_bytes() + b" ")
    else:
        entry[key] = entry["plans"][::-1] if key == "plans" else "changed"
        monkeypatch.setattr(report, "FROZEN", save(path, data))
    with pytest.raises(ValueError):
        report.report(tmp_path)


def test_early_stop_with_other_seed_missing(tmp_path, monkeypatch):
    def change(rows):
        r = rows["weakWQ"]
        reason = dict(gate="balance", tick=120, reason="body_envelope", writer="D2")
        r.update(ticks=120, observed=False, fault="body_envelope", balance=False, passed=False,
                 first_violation=reason, first_motion_violation=reason, violations=[reason])
        r["writer"]["writes"] = 120
        r["stop"].update(ticks=120, fault="body_envelope", complete=False)
        r["calibration"]["complete"] = False
    build(tmp_path, monkeypatch, change)
    text = report.report(tmp_path)
    assert "|탈락|reject|" in text and "120틱 body_envelope" in text and "|보류|hold|" in text


@pytest.mark.parametrize("target", ["review.ok", "files.sha256", "stage.sha256", "registration.json",
                                    "scores.json", "acquisition.ok", "request.json"])
def test_changed_files(tmp_path, monkeypatch, target):
    kit = build(tmp_path, monkeypatch)
    with (kit / target).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        report.report(tmp_path)


@pytest.mark.parametrize("target", ["code", "plan", "hash", "actor", "clock", "balance", "pause", "calibration"])
def test_bound_row_mismatch(tmp_path, monkeypatch, target):
    def change(rows):
        row = rows["weakWQ"]
        if target in ("code", "plan", "hash"):
            row["evidence"][target] = rows["newSQ"]["evidence"]["hash"]
        elif target == "actor":
            row["checkpoint"] = report.V10[226102]
        elif target == "clock":
            row["ticks"] -= 1
        elif target == "balance":
            row["balance"] = False
        elif target == "pause":
            row["tracking"]["pauses"][0]["restart"] += 1
        else:
            row["calibration"]["floor"] = False
    build(tmp_path, monkeypatch, change)
    with pytest.raises(ValueError):
        report.report(tmp_path)


def test_late_cli_preserves_default_and_distinguishes_jobs(tmp_path, monkeypatch, capsys):
    build(tmp_path, monkeypatch)
    build(tmp_path, monkeypatch, late=True)
    pin = report.digest((tmp_path / "v2-frozen1189/inputs.json").read_bytes())
    _, code, results = report.collect(tmp_path, late_pin=pin)
    assert code == report.LATE_CODE
    assert results[226101]["first"] == "pass" and results[226102]["first"] == "hold"
    assert all(not r["promote"] and not r["freeze"] for r in results.values())
    monkeypatch.setattr(sys, "argv", ["fresh", str(tmp_path), "--late-pin", pin])
    report.main()
    text = capsys.readouterr().out
    assert "# 1189 공개" in text and f"1186 실행 코드 `{code}`" in text and pin in text
    assert "|118910|226101|16/16|" in text and "|118920|226102|0/16|" in text
    assert "|118210|" not in text and "|충족|hold|" in text
    assert "|118210|226101|16/16|" in report.report(tmp_path)
    for wrong in ("", "xyz", report.FROZEN):
        with pytest.raises(ValueError):
            report.collect(tmp_path, late_pin=wrong)


@pytest.mark.parametrize("field", ["draw", "study", "seeds", "spec", "inputs", "plans", "role", "code", "sealed"])
def test_late_external_pin_cannot_replace_scope(tmp_path, monkeypatch, field):
    build(tmp_path, monkeypatch, late=True)
    path = tmp_path / "v2-frozen1189/inputs.json"
    frozen = report.read(path)
    entry = frozen["seeds"]["226101"]
    if field == "seeds":
        del frozen["seeds"]["226102"]
    elif field == "study":
        frozen[field] = report.STUDY
    elif field == "draw":
        frozen[field] = "a"*64
    elif field == "sealed":
        frozen[field] = True
    elif field == "spec":
        frozen["seeds"]["226102"]["spec"]["seed"] = 226101
    elif field == "plans":
        entry[field].reverse()
    else:
        entry[field] = "0"*64
    pin = save(path, frozen)
    with pytest.raises(ValueError):
        report.collect(tmp_path, late_pin=pin)


@pytest.mark.parametrize("field", ["parent", "code", "ledger", "registration", "score", "actor"])
def test_late_rejects_changed_evidence(tmp_path, monkeypatch, field):
    def change(rows):
        if field == "score":
            rows["weakWQ"]["evidence"]["code"] = "a"*64
        if field == "actor":
            rows["weakWQ"]["checkpoint"] = report.V10[226102]
    kit = build(tmp_path, monkeypatch, change, late=True)
    pin = report.digest((tmp_path / "v2-frozen1189/inputs.json").read_bytes())
    if field in ("parent", "code"):
        path = tmp_path / "v2-frozen1186/inputs.json"
        data = report.read(path)
        for bounds in data["seeds"].values():
            for bound in bounds.values():
                bound["code"] = "a"*64
        forged = save(path, data)
        if field == "code":
            monkeypatch.setattr(report, "LATE_INPUTS", forged)
    elif field == "ledger":
        save(tmp_path / "v2-draw1182/v2-qualification1182/qualification.json", {})
    elif field == "registration":
        save(kit / "registration.json", {})
    with pytest.raises(ValueError):
        report.collect(tmp_path, late_pin=pin)
