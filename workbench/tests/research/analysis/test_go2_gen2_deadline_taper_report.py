"""Local receipt and taper checks using only synthetic files."""
from hashlib import sha256
import json
import sys

import pytest

from workbench.research.analysis import go2_gen2_deadline_taper_report as report


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (obj if isinstance(obj, str) else json.dumps(obj)).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def panel(base, name, seed, study, records):
    kit = base / name
    queue = base / "v2-deadline968" / name
    pins = {key: save(kit / key, key) for key in ("files.sha256", "acquisition.ok", "stage.sha256", "registration.json")}
    pins["scores.json"] = save(kit / "scores.json", dict(public=True, promote=False, sealed=False, seed=seed,
                                                        study=study, records=records))
    review = save(kit / "review.ok", "".join(f"{h}  /remote/{name}/{f}\n" for f, h in pins.items()))
    job = dict(kit=name, gpu=1, uuid=report.common.GPU, trials=[name[3:]+"b0", name[3:]+"b1"], pin=pins["files.sha256"])
    request = save(queue / "job.json", job)
    save(queue / "intent.json", dict(request=request))
    save(queue / "result.json", dict(request=request, state="verified", code=0, review=review))
    return review, pins["scores.json"]


def ramp():
    old = [.59, .60, .48, .44, .40, .36, .32, .28, .24, .20, .16, .12, .08, 0.]
    new = [*old[:2], .50, .42, *old[4:]]
    return dict(previous_tick=98, ticks=list(range(100, 124, 2)), complete=True, area_verified=True,
                commands=[[[x, 0., -x] for x in values] for values in (old, new)],
                residual_sum=[[sum(old[2:]), 0., -sum(old[2:])]]*2, entry_change=[[.01, 0., .01]]*2,
                max_drop=[[.12, 0., .12], [.10, 0., .10]])


def build(base, monkeypatch, job="v2-control117710", loss=False):
    ref, seed, panel_name = report.pairs.JOBS[job]
    records, left, right = {}, {}, {}
    for role, prefix in report.common.ROLES.items():
        left[role], right[role], records[role] = {}, {}, {}
        for index in range(16):
            scene = panel_name + str(index)
            active = index == 0 and role == "parent"
            n = 90 if index == 1 else 140
            stops = []
            for name, target in ((ref, left), (job, right)):
                changed = active and name == job
                failed = n < 100 or (active and (changed == loss))
                peak = 102. if changed else 100.
                ev = dict(job=name[3:]+"b0", name=f"{prefix}-1001-{scene}", hash=name+role+scene,
                          gpu=report.common.GPU, engine="same")
                target[role][scene] = dict(scene=scene, ticks=n, checkpoint="v10", updates=10, key="WE", role=role,
                    evidence=ev, stop=dict(release=100), balance=not failed, command=True, stand=not failed,
                    precise_stand=not failed, observed=True, passed=not failed, fault="body_envelope" if failed else "",
                    first_violation=dict(reason="body_envelope", tick=n) if failed else None, pitch_deg=12.,
                    clearance=dict(braking=[dict(release=100, peak_mm=peak, peak_tick=119)]))
                stops.append(None if n < 100 else dict(after_ticks=40, window_ticks=24, peak_mm=peak, peak_tick=119,
                    pitch_at_240ms_deg=7. if changed else 8., peak_pitch_240ms_deg=10., rear_low_longest_ms=20,
                    rear_low_total_ms=40, first_over_15_tick=None, first_over_15_ms=None))
            a, b = left[role][scene], right[role][scene]
            writer = dict(trigger=None, first=None, ticks=n)
            row = dict(name=ev["name"], key="WE", hashes=[r["evidence"]["hash"] for r in (a, b)], stops=stops,
                       writer=writer, trace=0, first_phase=None, last_trigger=None, trigger=None, output_delay_ticks=None,
                       release=100, changed_ticks=[], ramp=None)
            row.update({key: [a[key], b[key]] for key in report.common.FIELDS})
            if active:
                writer.update(trigger=102, first=106, mode="torque_Nm", joint=4, max_delta=.002)
                row.update(trigger=102, trace=2, changed_ticks=[102, 104], last_trigger=104,
                           first_phase="decel", output_delay_ticks=4, ramp=ramp())
            records[role][scene] = row
    prior, pin = panel(base, ref, seed, panel_name, left)
    monkeypatch.setitem(report.PINS, ref, pin)
    study = "taper-"+panel_name
    review, _ = panel(base, job, seed, study, right)
    totals = {role: report.pairs.summarize(rows.values()) for role, rows in records.items()}
    totals["total"] = report.pairs.summarize(row for rows in records.values() for row in rows.values())
    path = base / "v2-review1177" / (job + ".json")
    save(path, dict(name=job, seed=seed, study=study, state="compared", promote=False, reference=ref,
                    review=review, reference_review=prior, records=records, summary=totals))
    return path


def test_partial_cli_and_delayed_output(tmp_path, monkeypatch):
    assert "0/128쌍" in report.report(tmp_path)
    path = build(tmp_path, monkeypatch)
    output = path.parent / "report.md"
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path), "--out", str(output)])
    report.main()
    text = output.read_text()
    for token in ("32/128쌍", "전체 판정 보류", "회수분 순회복 +1건", "117720", "해제 미도달",
                  "100|102|106|4|", "0.002 Nm", "100.00 → 102.00 (+2.00)", "8.00 → 7.00 (-1.00)",
                  "+0.01000/+0.01000", "20.00 → 20.00", "기립 회복"):
        assert token in text


def test_complete_and_regression(tmp_path, monkeypatch):
    for job in report.pairs.JOBS:
        build(tmp_path, monkeypatch, job, loss=True)
    text = report.report(tmp_path)
    assert "128/128쌍" in text and "회귀 발생으로 확대 중단" in text and "회수분 순회복 -4건" in text
    assert "기립 상실" in text and "보호 종료 없음 → body_envelope" in text and "226102" in text


@pytest.mark.parametrize("target", ["review", "intent", "parent_pin", "manifest", "parent_scores", "outcome",
                                    "summary", "clock", "entry_change", "area", "sign", "peak", "missing", "low"])
def test_reject_mismatch(tmp_path, monkeypatch, target):
    path = build(tmp_path, monkeypatch)
    data = json.loads(path.read_bytes())
    r = data["records"]["parent"]["m20"]
    if target == "review":
        data["review"] = "changed"
    elif target == "intent":
        save(tmp_path / "v2-deadline968" / data["name"] / "intent.json", dict(request="changed"))
    elif target == "parent_pin":
        monkeypatch.setitem(report.PINS, data["reference"], "wrong")
    elif target == "manifest":
        save(tmp_path / data["name"] / "stage.sha256", "changed")
    elif target == "parent_scores":
        save(tmp_path / data["reference"] / "scores.json", {})
    elif target == "outcome":
        r["passed"][0] = True
    elif target == "summary":
        data["summary"]["total"]["stop"]["peak_mm"]["pairs"] += 1
    elif target == "clock":
        r["writer"]["first"] = 101
    elif target == "entry_change":
        r["ramp"]["entry_change"][0][0] = .02
    elif target == "area":
        r["ramp"]["commands"][1][3] = [.43, 0., -.43]
    elif target == "sign":
        r["ramp"]["commands"][1][3][2] *= -1
    elif target == "peak":
        r["stops"][1]["peak_mm"] += 1.
    elif target == "missing":
        data["records"]["off"]["m21"]["stops"][0] = r["stops"][0]
    else:
        r["stops"][0]["rear_low_longest_ms"] = 50
    save(path, data)
    with pytest.raises(ValueError):
        report.report(tmp_path)
