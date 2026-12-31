"""Local 1186 report invariants using only synthetic receipts and loads."""
import json
import sys

import pytest

from workbench.research.analysis import go2_gen2_deadline_late_report as report


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (value if isinstance(value, str) else json.dumps(value)).encode()
    path.write_bytes(raw)
    return report.digest(raw)


def loads(values, other):
    return dict(load_N=values, opposite_load_N=other, opposite_unsupported=[x <= 5 for x in other],
                confirmed_two_ticks=min(values[:2]) > 5 if len(values) >= 2 else None,
                next_two_loaded=min(values[1:]) > 5 if len(values) == 3 else None)


def job(base, name, seed, study, records):
    kit = base / name
    queue = base / "v2-deadline968" / name
    trials = [name[3:]+"b0", name[3:]+"b1"]
    pins = {k: save(kit / k, k) for k in ("stage.sha256", "acquisition.ok", "files.sha256")}
    cfg = dict(core=name, seed=seed, board=1, study=study, roles="controls", role="dr",
               groups=dict(zip(trials, ("m2impact-weak", "m2impact-new"))), source=pins["stage.sha256"])
    pins["registration.json"] = save(kit / "registration.json", cfg)
    pins["scores.json"] = save(kit / "scores.json", dict(public=True, sealed=False, promote=False,
                                                       seed=seed, study=study, records=records))
    review = save(kit / "review.ok", "".join(f"{p}  /remote/{name}/{k}\n" for k, p in pins.items()))
    request = save(queue / "job.json", dict(kit=name, gpu=1, uuid=report.GPU, trials=trials, pin=pins["files.sha256"]))
    save(queue / "intent.json", dict(request=request))
    save(queue / "result.json", dict(state="verified", code=0, request=request, review=review))
    return review, pins["scores.json"]


def build(base, monkeypatch, jobs=1):
    frozen = dict(refs={}, seeds={})
    for name, seed in list(report.JOBS.items())[:jobs]:
        rows, compared, refs = {r: {} for r in report.ROLES}, {r: {} for r in report.ROLES}, {}
        frozen["seeds"][str(seed)] = dict.fromkeys(("m2impact-weak", "m2impact-new"),
                                                 dict(plan="plan", count=32, role="dr", code="code"))
        for ref, plant, panel in report.prior.JOBS.values():
            if plant != seed:
                continue
            old = {r: {} for r in report.ROLES}
            for role, prefix in report.prior.ROLES.items():
                for i in range(16):
                    scene = panel + str(i)
                    tag = prefix+"-1001-"+scene
                    trial = "b"+str(i % 2)
                    ev = dict(name=tag, plan="plan", code="code", engine="engine", receipt="c"*64,
                              gpu=report.GPU, job=name[3:]+trial, hash=report.digest(tag.encode()))
                    new = dict(scene=scene, key="AE", role="v10", ticks=200, fault="", stop=dict(release=100),
                               checkpoint="model", updates=10, evidence=ev, first_violation=None,
                               **dict.fromkeys(report.prior.FLAGS, True))
                    original = dict(new, evidence=dict(ev, hash="a"*64, job="control"+ref+trial))
                    pair = dict(name=tag, key="AE", release=100, hashes=["a"*64, ev["hash"]], events=[],
                                trace=0, active_ticks=0, peak_extra_m=0., first_phase=None, last_trigger=None,
                                writer=dict(first=None, trigger=None, ticks=200))
                    if panel == "m2" and i == 0:
                        if role == "parent":
                            original.update(passed=False, balance=False, fault="guard",
                                            first_violation=dict(tick=182, reason="tilt"))
                        else:
                            new.update(passed=False, command=False, first_violation=dict(tick=193, reason="tracking"))
                        event = dict(tick=139, leg="RL", step=15, swing_ticks=12, stop_tick=100,
                                     waiting_restart=False, delivered_load_N=17., extra_m=.006,
                                     before=loads([17., 5., 14.], [20., 9., 6.]),
                                     after=loads([17., 8., 13.], [20., 5., 7.]))
                        pair.update(events=[event], trace=3, active_ticks=3, peak_extra_m=.007,
                                    first_phase="place_RL", last_trigger=141,
                                    writer=dict(first=139, trigger=139, ticks=200, mode="position_rad", max_delta=.03))
                    rows[role][scene], old[role][scene] = new, original
                    pair.update({k: [original[k], new[k]] for k in report.prior.FIELDS})
                    compared[role][scene] = pair
            prior = "v2-control"+ref
            refs[prior], frozen["refs"][ref] = job(base, prior, seed, panel, old)
        review, _ = job(base, name, seed, report.STUDY, rows)
        grouped = {role: list(values.values()) for role, values in compared.items()}
        grouped["total"] = grouped["parent"] + grouped["off"]
        data = dict(state="compared", name=name, seed=seed, study=report.STUDY, promote=False, review=review,
                    records=compared, reference_reviews=refs,
                    summary={k: report.prior.count(v) for k, v in grouped.items()})
        path = base / "v2-review1186" / (name+".json")
        save(path.with_suffix(".proof"), save(path, data)+"  "+path.name)
    monkeypatch.setattr(report, "FROZEN", save(base / "v2-frozen1186/inputs.json", frozen))


@pytest.mark.parametrize("jobs", [0, 1, 2])
def test_report_counts(tmp_path, monkeypatch, jobs):
    build(tmp_path, monkeypatch, jobs)
    out = tmp_path / "late.md"
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path), "--out", str(out)])
    report.main()
    text = out.read_text()
    assert f"{64*jobs}/128쌍" in text and f"미집계 {128-64*jobs}쌍" in text
    if not jobs:
        assert "전체 판정 보류" in text and "개별 판정" not in text
        return
    assert "회귀 확인" in text and "명령 상실" in text and "보호 종료 guard → 없음" in text
    assert "|226101|하중|v10|16|1|1|15→16 (+1/−0)" in text
    assert f"|v10|{jobs}|0→{jobs}/{jobs}|0→{jobs}/{jobs}|0→{jobs}/{jobs}|" in text
    assert "RL 139|6.00|3|" in text
    assert ("등록 기록 없음" in text) == (jobs == 1)


def test_missing_and_not_started(tmp_path):
    queue = tmp_path / "v2-deadline968"
    save(queue / "v2-control118610/job.json", {})
    save(queue / "v2-control118620/result.json", {"state": "verified"})
    text = report.report(tmp_path)
    assert "착수 미확인" in text and "결과 수신, 비교 미회수" in text


def test_withheld_is_not_a_measured_failure(tmp_path):
    save(tmp_path / "v2-review1186/follow.log", "16:00 hold: no verified rejection before admission deadline\n")
    assert report.report(tmp_path).count("등록 보류, 미수행") == 2


def test_server_log_hash_without_sidecar(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    folder = tmp_path / "v2-review1186"
    path = folder / "v2-control118610.json"
    path.with_suffix(".proof").unlink()
    pin = report.digest(path.read_bytes())
    save(folder / "follow.log", f"16:00 {path.stem} {pin} {{}}\n")
    assert "64/128쌍" in report.report(tmp_path)
    save(folder / "follow.log", f"16:00 {path.stem} {'0'*64} {{}}\n")
    with pytest.raises(ValueError, match="changed server comparison"):
        report.report(tmp_path)


def test_physical_windows_preserve_unknowns_and_strict_threshold():
    a, b = loads([6., 5.], [0., 0.]), loads([6., 7., 7.], [0., 6., 5.])
    report.window(a, 2)
    report.window(b, 3)
    assert report.opposite_loss(a) is None and report.opposite_loss(b) is True
    assert report.opposite_loss(loads([6.]*3, [0.]*3)) is False
    assert report.mechanism([dict(before=a, after=b)], lambda w: w["next_two_loaded"]) == "0→0/0"
    assert report.mechanism([dict(before=a, after=b)], lambda w: w["confirmed_two_ticks"]) == "0→1/1"


@pytest.mark.parametrize("bad", ["proof", "scores", "inputs", "prior", "summary", "refs", "hashes",
                                  "step", "first", "extra", "window", "load", "opposite", "trace", "result"])
def test_changed_evidence_fails(tmp_path, monkeypatch, bad):
    build(tmp_path, monkeypatch)
    name = "v2-control118610"
    path = tmp_path / "v2-review1186" / (name+".json")
    data = report.read(path)
    pair = data["records"]["parent"]["m20"]
    event = pair["events"][0]
    if bad == "proof":
        save(path.with_suffix(".proof"), "changed")
    elif bad == "scores":
        save(tmp_path / name / "scores.json", {})
    elif bad == "prior":
        save(tmp_path / "v2-control103610/scores.json", {})
    elif bad == "inputs":
        save(tmp_path / "v2-frozen1186/inputs.json", {})
    elif bad == "result":
        result = tmp_path / "v2-deadline968" / name / "result.json"
        save(result, dict(report.read(result), request="bad"))
    else:
        if bad == "summary":
            data["summary"]["parent"]["changed"] += 1
        elif bad == "refs":
            data["reference_reviews"] = {}
        elif bad == "hashes":
            pair["hashes"][1] = "9"*64
        elif bad == "step":
            event["step"] = event["swing_ticks"]
        elif bad == "first":
            pair["writer"]["first"] = 138
        elif bad == "extra":
            event["extra_m"] = .011
        elif bad == "window":
            event["before"]["confirmed_two_ticks"] = True
        elif bad == "load":
            event["after"]["load_N"][0] = 18.
        elif bad == "opposite":
            event["after"]["opposite_unsupported"][1] = False
        else:
            pair["trace"] = 0
        save(path.with_suffix(".proof"), save(path, data)+"  "+path.name)
    with pytest.raises(ValueError):
        report.report(tmp_path)
