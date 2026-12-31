"""Local report checks using synthetic scores and queue receipts."""
import json
import sys

import pytest

from workbench.research.analysis import go2_gen2_deadline_all_stops_report as report


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (data if isinstance(data, str) else json.dumps(data)).encode()
    path.write_bytes(raw)
    return report.digest(raw)


def build(base, monkeypatch, jobs=1):
    references = {}
    for number, (seed, _) in list(report.JOBS.items())[:jobs]:
        name = "v2-control" + number
        queue = base / "v2-deadline968" / name
        trials = [name[3:] + "b" + str(i) for i in range(2)]
        pin = "1"*64
        request = save(queue / "job.json", dict(kit=name, gpu=1, uuid=report.GPU, pin=pin, trials=trials))
        monkeypatch.setitem(report.JOBS, number, (seed, request))
        save(queue / "intent.json", dict(request=request))
        old, records, scores = ({r: {} for r in report.ROLES} for _ in range(3))
        references[seed] = ({"ref": pin}, old)
        for role, prefix in report.prior.ROLES.items():
            for i in range(32):
                scene = str(i)
                panel = "m2" if i < 16 else "impact"
                ev = dict(name=prefix + "-1001-" + scene, gpu=report.GPU, job=trials[i % 2], engine="same",
                          hash="2"*64, plan=pin, receipt=pin)
                a = dict(scene=scene, key="x", role="v10", evidence=dict(ev, hash="3"*64), updates=10,
                         checkpoint=pin, ticks=200, fault="", first_violation=None, stop={"release": 100},
                         **dict.fromkeys(report.prior.FLAGS, True))
                b = dict(a, evidence=dict(ev, hash="4"*64))
                new = dict(a, evidence=ev)
                if i == 0:
                    a.update(passed=False, balance=False)
                if i == 1:
                    new.update(passed=False, precise_stand=False, command=False, fault="guard",
                               first_violation={"tick": 83, "reason": "contact"})
                scores[role][scene] = new
                idle = dict(trigger=None, first=None, ticks=200)
                write = dict(trigger=40, first=40, ticks=200, mode="position_rad", joint=3, max_delta=.001)
                replay = dict(name=ev["name"], key="x", release=100, trace=0, writer=idle,
                              first_phase=None, last_trigger=None, peak_extra_rad=0)
                old[role][scene] = panel, a, b, replay
                if i == 3:
                    replay.update(trace=2, writer=dict(write, trigger=128, first=128), last_trigger=129,
                                  first_phase="transfer", peak_extra_rad=.001)
                pair = dict(replay)
                if i < 2:
                    pair.update(trace=2, writer=write, last_trigger=41, first_phase="transfer", peak_extra_rad=.001)
                mid = 2 if i < 2 else 0
                pair.update(intermediate_ticks=mid, reproduced_1175=not mid,
                            vs_1175=dict(trace=mid, writer=write if mid else idle))
                for r, ref in ((pair, a), (pair["vs_1175"], b)):
                    r.update(hashes=[ref["evidence"]["hash"], ev["hash"]],
                             **{f: [ref[f], new[f]] for f in report.prior.FIELDS})
                records[role][scene] = pair
        score = save(base / name / "scores.json", dict(public=True, sealed=False, promote=False, seed=seed,
                                                       study=report.STUDY, records=scores))
        review = save(base / name / "review.ok", f"{pin}  files.sha256\n{score}  scores.json\n")
        save(queue / "result.json", dict(state="verified", request=request, code=0, review=review))
        groups = {k: list(v.values()) for k, v in records.items()}
        groups["total"] = groups["parent"] + groups["off"]
        data = dict(state="compared", seed=seed, name=name, review=review, reference_reviews={"ref": pin},
                    study=report.STUDY, promote=False, records=records,
                    summary={k: report.prior.count(v) for k, v in groups.items()},
                    summary_1175={k: report.prior.count(x["vs_1175"] for x in v) for k, v in groups.items()})
        save(base / "v2-review1181" / (name + ".json"), data)
    monkeypatch.setattr(report, "references", lambda base: references)


@pytest.mark.parametrize("jobs", [0, 1, 2])
def test_recovered_subset_and_totals(tmp_path, monkeypatch, jobs):
    build(tmp_path, monkeypatch, jobs)
    out = tmp_path / "report.md"
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path), "--out", str(out)])
    report.main()
    text = out.read_text()
    assert f"{jobs*64}/128쌍" in text
    if not jobs:
        assert "전체 판정 보류" in text
        return
    assert "회귀 확인" in text and "정밀 기립 상실" in text and "보호 종료 없음 → guard" in text
    assert "|226101|m2|v10|16|15→15 (+1/−1)" in text
    assert "|226101|m2|v10|16|16→15 (+0/−1)" in text
    assert "|0/1|2|2|14|" in text and "1175 재현" in text
    assert "|0/1|3|2|13|" in text and "원본 재현" in text
    assert ("미회수 작업 118120" in text) == (jobs == 1)


@pytest.mark.parametrize("target", ["job", "intent", "result", "review", "scores", "reference_reviews",
                                    "summary", "summary_1175", "hashes", "trace", "replay", "trigger", "proof"])
def test_reject_mismatch(tmp_path, monkeypatch, target):
    build(tmp_path, monkeypatch)
    name = "v2-control118110"
    path = tmp_path / "v2-review1181" / (name + ".json")
    data = report.read(path)
    row = data["records"]["parent"]["0"]
    if target in ("job", "intent", "result"):
        file = tmp_path / "v2-deadline968" / name / (target + ".json")
        save(file, dict(report.read(file), request="changed"))
    elif target in ("review", "scores"):
        save(tmp_path / name / ("review.ok" if target == "review" else "scores.json"), {})
    elif target == "reference_reviews":
        data[target] = {}
    elif target.startswith("summary"):
        data[target]["total"]["new_faults"] = 99
    elif target == "hashes":
        row["vs_1175"]["hashes"][0] = "changed"
    elif target == "trace":
        row["intermediate_ticks"] += 1
    elif target == "replay":
        data["records"]["parent"]["2"]["first_phase"] = "transfer"
    elif target == "trigger":
        row["writer"]["trigger"] = 102
    else:
        save(path.with_suffix(".proof"), "changed")
    save(path, data)
    with pytest.raises(ValueError):
        report.report(tmp_path)
