"""Synthetic public 1193 receipts and pre-write violation clocks."""
import json

import pytest

from workbench.research.analysis import go2_gen2_deadline_exposed_report as report


def score(tick=None, phase="stand_return", ticks=200):
    event = None if tick is None else dict(tick=tick, phase=phase, reason="tilt", gate="balance",
                                           writer="D2", servo_phase="decel")
    return dict(ticks=ticks, passed=event is None, balance=event is None, observed=True,
                command=True, stand=True, precise_stand=True, fault="", first_violation=event,
                tracking=dict(pauses=[dict(release=40, restart=80)]), stop=dict(release=100))


def proof(first=None, trigger=None, ticks=200):
    result = dict(first=first, trigger=trigger, ticks=ticks)
    if first is not None:
        result.update(mode="position_rad", max_delta=.002, joint=3, phase="place_RL")
    return result


def test_relative_clocks_and_unknown_failure():
    assert report.timing(score()) == "통과"
    assert report.timing(score(40, "restart_pause")) == "중간 정지 +0ms tilt"
    assert report.timing(score(80, "restart_pause")) == "중간 정지 +400ms tilt"
    assert report.timing(dict(score(123), fault="body_envelope")) == "최종 정지 +230ms tilt · 보호 종료"
    for bad in (score(39, "restart_pause"), score(81, "restart_pause"), score(99),
                dict(score(), passed=False)):
        with pytest.raises(ValueError):
            report.timing(bad)


def test_observation_precedes_same_tick_write():
    compare = report.compare_screen
    assert compare(score(120), score(120), proof(120, 118)) == "첫 위반 관측 후 +0ms"
    assert compare(score(120), score(120), proof(122, 118)) == "첫 위반 관측 후 +20ms"
    # first_output reports the candidate's length, even when the original ended earlier.
    assert compare(score(120, ticks=120), score(), proof(119, 118)) == "119틱"
    for before, after in [(None, 120), (120, None), (120, 121), (121, 120)]:
        with pytest.raises(ValueError):
            compare(score(before), score(after), proof(120, 118))


def test_identical_writes_require_all_results_and_same_length():
    compare = report.compare_screen
    assert compare(score(), score(), proof()) == "미개입"
    assert compare(score(), score(), proof(trigger=199)) == "출력 동일"
    for key in report.pairs.FIELDS:
        candidate = score()
        candidate[key] = {"fault": "guard", "first_violation": score(125)["first_violation"]}.get(key, False)
        with pytest.raises(ValueError):
            compare(score(), candidate, proof())
    with pytest.raises(ValueError):
        compare(score(ticks=199), score(), proof())


@pytest.mark.parametrize("bad", [proof(trigger=-1), proof(trigger=200), proof(ticks=201),
                                 proof(120, 121), proof(120, 118, 201), proof(120, True),
                                 proof(True, 0), proof(200, 180)])
def test_invalid_output_proof(bad):
    with pytest.raises(ValueError):
        report.compare_screen(score(), score(), bad)


def test_first_write_must_exist_in_both_records():
    with pytest.raises(ValueError):
        report.compare_screen(score(ticks=190), score(), proof(190, 180))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (value if isinstance(value, str) else json.dumps(value)).encode()
    path.write_bytes(raw)
    return report.digest(raw)


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    name, seed = "v2-control119310", 226101
    kit = tmp_path / name
    queue = tmp_path / "v2-deadline968" / name
    path = tmp_path / "v2-review1193" / (name + ".json")
    groups = {name[3:] + "b0": "m2-weak", name[3:] + "b1": "m2-new"}
    spec = dict(groups=groups, seed=seed, board=1, roles="controls", study=report.PUBLIC_REGRESSION)
    entry = dict(spec=spec, role="dr", code=report.BASELINE_CODE, plans=["a"*64, "b"*64])
    frozen = dict(seeds={str(seed): entry, "226102": {}})
    monkeypatch.setattr(report, "INPUTS", save(tmp_path / "v2-frozen1193/inputs.json", frozen))
    prior, data, records = {}, {r: {} for r in report.pairs.ROLES}, []
    for i, key in enumerate(("WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE") * 2):
        scene, arm = report.digest(str(i).encode()), "H" if i < 8 else "G"
        item = dict(score(120 if i == 0 else None), scene=scene, key=key, arm=dict(mode=arm),
                    checkpoint=report.V10[seed], updates=10)
        prior[scene] = item
        rec = dict(scene=scene, key=key, arm=arm, writer=proof(4, 0),
                   late=proof(120, 118) if i == 0 else proof())
        for role, prefix in report.pairs.ROLES.items():
            ev = dict(name=prefix+"-"+scene, gpu=report.pairs.GPU, engine="e"*64, code=entry["code"],
                      job=list(groups)[i % 2], plan=entry["plans"][i % 2])
            row = dict(item, evidence=ev)
            if role == "off":
                row.update(score(120 if i == 1 else None))
            data[role][scene] = row
            rec[role] = {k: row[k] for k in report.pairs.FIELDS}
        records.append(rec)
    monkeypatch.setattr(report, "exposed", lambda base: prior)
    save(kit / "request.json", spec)
    pins = {s: save(kit / s, s) for s in ("stage.sha256", "acquisition.ok", "files.sha256")}
    registration = dict(spec, core=name, tag=f"dr{seed}", role=entry["role"], source=pins["stage.sha256"])
    pins["registration.json"] = save(kit / "registration.json", registration)
    pins["scores.json"] = save(kit / "scores.json", dict(public=True, sealed=False, promote=False,
                                                        seed=seed, study=spec["study"], records=data))
    review = save(kit / "review.ok", "".join(f"{pin}  /remote/{name}/{k}\n" for k, pin in pins.items()))
    request = save(queue / "job.json", dict(kit=name, gpu=1, uuid=report.pairs.GPU, trials=list(groups),
                                            require=["v2-control118910"], pin=pins["files.sha256"]))
    save(queue / "intent.json", dict(request=request))
    save(queue / "result.json", dict(request=request, review=review, state="verified", code=0))
    body = dict(name=name, seed=seed, review=review, public=True, promote=False, rows=records)
    save(path.with_suffix(".log"), name+" "+save(path, body))
    return path


def test_partial_report_preserves_loss_and_recovery(tmp_path, comparison):
    text = report.report(tmp_path)
    assert "|226101|전체|15→15/16|1|1|0|" in text
    assert "|H WQ|상실|" in text and "|H WE|회복|" in text
    assert "첫 위반 관측 후 +0ms" in text
    assert "226102 검산표 미회수" in text and "|226102|" not in text


@pytest.mark.parametrize("change", ["log", "score", "duplicate", "permission", "missing_writer"])
def test_reject_tampered_comparison(tmp_path, comparison, change):
    body = json.loads(comparison.read_bytes())
    rows = body["rows"]
    if change == "log":
        save(comparison.with_suffix(".log"), body["name"]+" "+"0"*64)
    else:
        if change == "score":
            rows[0]["parent"]["passed"] = True
        elif change == "duplicate":
            rows[-1] = rows[0]
        elif change == "permission":
            body["promote"] = True
        else:
            rows[0]["writer"] = proof(trigger=0)
        # Even a matching local log cannot replace the frozen inventory and scores.
        save(comparison.with_suffix(".log"), body["name"]+" "+save(comparison, body))
    with pytest.raises(ValueError):
        report.report(tmp_path)
