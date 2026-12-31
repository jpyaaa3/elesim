"""Synthetic local score/receipt contracts, independent of generated evidence."""
from hashlib import sha256
import json

import pytest

from workbench.research.analysis import go2_gen2_deadline_transfer_report as report
from workbench.research.analysis.go2_gen2_deadline_transfer_pairs import summarize


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (value if isinstance(value, str) else json.dumps(value)).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def panel(base, number, seed, study, failures, change):
    name = "v2-control" + number
    kit, queue = base / name, base / "v2-deadline968" / name
    job = name[3:] + "b0"
    request = save(queue / "job.json", dict(kit=name, gpu=1, uuid=report.GPU, trials=[job]))
    save(queue / "intent.json", dict(request=request))
    records = {}
    for role, prefix in report.ROLES.items():
        records[role] = {}
        for i in range(16):
            scene = study.split("-")[-1] + str(i)
            ev = dict(job=job, name=f"{prefix}-1001-{scene}", hash=number+role+scene,
                      gpu=report.GPU, engine="same")
            violation = failures.get(scene) if role == "parent" else None
            ok = violation is None
            r = dict(scene=scene, role="actor", evidence=ev, passed=ok, updates=10, checkpoint="v10",
                     stand=ok, balance=ok, observed=ok, precise_stand=ok, command=True, fault="",
                     first_violation=violation, stop=dict(release=100), ticks=300, key="WQ")
            if change and role == "parent" and number == "117510" and scene == change[0]:
                r.update(change[1])
            records[role][scene] = r
    pin = save(kit / "scores.json", dict(records=records, public=True, promote=False,
                                         sealed=False, seed=seed, study=study))
    review = save(kit / "review.ok", pin + "  scores.json\n")
    save(queue / "result.json", dict(request=request, review=review, code=0, state="verified"))
    return records, pin, review


def build(base, monkeypatch, change=None):
    cohort = dict(pairs=[], score_pins={}, npz_pins={})
    for number, (old, seed, study) in report.JOBS.items():
        offset = 0 if seed == 226101 else 4
        failures = {"m2"+str(offset+i): dict(reason="tilt", tick=150, servo_phase=phase)
                    for i, phase in enumerate(("decel", "transfer", "place_RL",
                                                "transfer" if not offset else "place_RL"))}
        a, pin, review = panel(base, old, seed, study, failures, None)
        b, _, new = panel(base, number, seed, "transfer-"+study, failures, change)
        cohort["score_pins"][old] = pin
        if study == "m2":
            for i, (scene, violation) in enumerate(failures.items()):
                success = "m2"+str(8+i+offset//2)
                pair = dict(seed=seed, failure_scene=scene, success_scene=success,
                            negative_control=i == 0, failure_phase=violation["servo_phase"])
                for label, key in (("failure", scene), ("success", success)):
                    r = a["parent"][key]
                    pair[label] = dict(source=r["evidence"], release=100, passed=r["passed"],
                                       violation=r["first_violation"])
                cohort["pairs"].append(pair)
        records = {}
        for role, values in a.items():
            records[role] = {}
            for scene, x in values.items():
                y = b[role][scene]
                ev = x["evidence"]
                cohort["npz_pins"][f"{seed}:{role}:{scene}"] = ev["hash"]
                writer = dict(trigger=None, first=None, ticks=300)
                r = dict(trace=0, last_trigger=None, first_phase=None, writer=writer, release=100,
                         peak_extra_rad=0, name=ev["name"], key="WQ", hashes=[ev["hash"], y["evidence"]["hash"]])
                r.update({f: [x[f], y[f]] for f in report.FIELDS})
                if any(u != v for u, v in (r[f] for f in report.FIELDS)):
                    writer.update(trigger=128, first=128, mode="position_rad", max_delta=.001)
                    r.update(trace=2, last_trigger=129, first_phase="transfer", peak_extra_rad=.001)
                records[role][scene] = r
        summary = {role: summarize(rows.values()) for role, rows in records.items()}
        summary["total"] = summarize(r for rows in records.values() for r in rows.values())
        name = "v2-control"+number
        save(base / "v2-review1175" / (name+".json"), dict(state="compared", name=name, seed=seed,
             study="transfer-"+study, promote=False, reference="v2-control"+old,
             reference_review=review, review=new, records=records, summary=summary))
    monkeypatch.setattr(report, "PIN", save(base / "v2-cohort1175/pairs.json", cohort))


def test_complete_and_partial(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    text = report.report(tmp_path)
    assert "128/128쌍" in text and "고유 장면 14개" in text and "전체 판정 보류" not in text
    path = tmp_path / "v2-review1175/v2-control117510.json"
    path.unlink()
    text = report.report(tmp_path)
    assert "96/128쌍" in text and "전체 판정 보류" in text and "미회수 작업 117510" in text


def test_regression_stops_expansion_even_in_partial_report(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch, ("m28", dict(passed=False, stand=False, balance=False, command=False,
          fault="body_envelope", first_violation=dict(reason="tilt", tick=170))))
    (tmp_path / "v2-review1175/v2-control117521.json").unlink()
    text = report.report(tmp_path)
    assert "확대 중단" in text and "통과 상실, 균형 상실, 기립 상실, 명령 상실" in text
    assert "보호 종료 없음 → body_envelope" in text


def test_negative_control_cannot_be_counted_as_recovery(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch, ("m20", dict(passed=True, balance=True, stand=True,
                                             first_violation=None, observed=True)))
    with pytest.raises(ValueError, match="negative control"):
        report.report(tmp_path)


def test_selected_recovery_is_also_in_full_panel(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch, ("m21", dict(passed=True, balance=True, stand=True,
                                             first_violation=None, observed=True)))
    text = report.report(tmp_path)
    assert "회수분 순회복 +1건" in text and "선정분 통과 회복 1건" in text
    assert "감속 대조 확인 2/2건" in text


@pytest.mark.parametrize("target", ["cohort", "receipt", "score", "summary", "pair", "early"])
def test_reject_mismatch(tmp_path, monkeypatch, target):
    build(tmp_path, monkeypatch)
    path = tmp_path / "v2-review1175/v2-control117510.json"
    d = json.loads(path.read_bytes())
    if target == "cohort":
        save(tmp_path / "v2-cohort1175/pairs.json", {})
    elif target == "receipt":
        save(tmp_path / "v2-deadline968/v2-control117510/intent.json", dict(request="changed"))
    elif target == "score":
        save(tmp_path / "v2-control117510/scores.json", {})
    elif target == "summary":
        d["summary"]["total"]["lost"]["balance"] += 1
    elif target == "pair":
        d["records"]["off"]["m21"]["command"][1] = False
    else:
        row = d["records"]["parent"]["m20"]
        row.update(trace=2, last_trigger=129, peak_extra_rad=.001, first_phase="transfer")
        row["writer"].update(trigger=128, first=128, mode="position_rad", max_delta=.001)
        for key in ("total", "parent"):
            d["summary"][key].update(intervened=1, changed=1)
    save(path, d)
    with pytest.raises(ValueError):
        report.report(tmp_path)
