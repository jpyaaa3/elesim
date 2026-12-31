"""Synthetic stage-two receipts and histories. No registered study is accessed."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_surface_retention as keep
from workbench.research.analysis import go2_gen2_stage_two_review as review
from workbench.research.analysis.go2_compound_score import commanded
from workbench.tests.research.analysis.test_go2_gen2_stage_two_admission import family


def _motion(restart=True):
    case = dict(name="fake", key="WQ", cmd=[.8, 0, 0], n=600, dynamic=True, path="D2",
                gen2_terminal="angular135", event_stop=True,
                switch=[[180, [0 if restart else -.8, 0, 0]], [400, [.8, 0, 0]]])
    if restart:
        case["gen2_restart"] = "stand"
    ref = dict(body=np.zeros(3), rpy=np.zeros(3), joints=np.zeros(12), feet=np.zeros((4, 3)))
    rows = np.zeros((901, 59))
    u = commanded(case, 900)
    if not restart:
        u[350:400, 0] *= 1.14
    rows[1:, 1] = np.cumsum(u[:-1, 0])*.01
    rows[:, 44:56:3] = rows[:, 1, None]
    rows[:, 10:14] = 20.
    rows[1:740, 14] = .3
    if restart:
        rows[260:401, 14] = 0.
        rows[400, 10] = 5.05
    ready = keep._stand(rows, ref)
    rows[:, 9] = ready
    tracking, issues = keep.movement(rows, case, ready, rules=keep.RANDOM)
    final, errors = keep.RANDOM.stand(ready[601:].tolist(), 600)
    assert not issues and not errors
    score = dict(criteria_version=2, profile="random", independent=True, solver_free=True,
                 passed=True, reached=True, status="PASS", execution="finished", release=600,
                 ticks=900, fault="", violations=[], roll=0., pitch=0., **tracking, **final)
    return case, score, rows, ref


def test_restart_includes_neutral_yaw_and_last_sample_before_reentry():
    case, score, rows, ref = _motion()
    result = keep._margin(case, score, rows, ref)
    assert not score["windows"][1]["ratios"] and result["slack"]["yaw"] == 1
    assert result["limiting"] == "restart_stand" and result["minimum"] == pytest.approx(.01)
    assert result["slack"]["restart_hold"] == .41
    assert result["slack"]["hold"] == .61


def test_narrowest_tracking_is_in_the_middle_window():
    case, score, rows, ref = _motion(False)
    result = keep._margin(case, score, rows, ref)
    assert result["limiting"] == "tracking" and result["minimum"] == pytest.approx(1/15)
    assert "restart_hold" not in result["slack"]


@pytest.mark.parametrize("problem", ["truncated", "neutral", "forged", "dropped", "revoked", "final"])
def test_missing_or_revoked_stand_and_windows_are_not_ranked(problem):
    case, score, rows, ref = _motion()
    if problem == "truncated":
        rows = rows[:-1]
    elif problem == "neutral":
        score["windows"][1]["mean_abs_yaw"] = .01
    elif problem == "forged":
        score["intermediate_stops"][0]["stable_tick"] += 1
    elif problem == "dropped":
        score["windows"].pop()
    else:
        i = 200 if problem == "revoked" else 630
        rows[i:i+5, 14] = 0.
        rows[i:i+5, 9] = 1.
    with pytest.raises(ValueError):
        keep._margin(case, score, rows, ref)


def _panels():
    old = [dict(name=f"old-{i}", key=keep.COMMANDS[i % 8], n=500+i) for i in range(keep.KEEP)]
    recipe = dict(cases=old, by_name={c["name"]: dict(source="legacy", reasons=["history"])
                                      for c in old})
    samples = {s: {r.case["scene"]: (r.case, r.scores) for r in family(s)} for s in "AB"}
    samples["retention"] = {c["name"]: (c, {k: dict(passed=True) for k in keep.LABELS}) for c in old}
    return recipe, samples


def _measure(case, tag, score):
    return {"minimum": .01 if case["stratum"] == "load" else .5}


def test_union_preserves_legacy_order_and_each_reason_for_shared_recovery():
    recipe, samples = _panels()
    samples["retention"]["old-3"][1]["prev226101"]["passed"] = False
    first, group = next(iter(samples["A"].values()))
    for role in ("base", "off226101", "prev226102"):
        group[role]["passed"] = False
    extra, scores = list(samples["B"].values())[-1]
    scores["prev226101"]["passed"] = False
    result = keep._select(recipe, samples, _measure)
    assert result["cases"][:78] == recipe["cases"]
    assert len(result["cases"]) == len(result["by_name"]) == 78+2*8*2+1
    assert result["by_name"]["old-3"]["reasons"] == [
        "history", "recovered/2/prev226101/226101", "retained/2"]
    assert set(result["by_name"][first["name"]]["reasons"]) == {
        "margin/2/A/226101", "margin/2/A/226102", "recovered/2/base/226101",
        "recovered/2/base/226102", "recovered/2/off226101/226101", "recovered/2/prev226102/226102"}
    assert result["by_name"][extra["name"]]["reasons"] == ["recovered/2/prev226101/226101"]


def test_one_seed_cannot_supply_the_other_seeds_success():
    recipe, samples = _panels()
    first, group = next(iter(samples["B"].values()))
    for role in ("dr226101", "base", "off226101", "prev226101"):
        group[role]["passed"] = False
    result = keep._select(recipe, samples, _measure)
    assert result["by_name"][first["name"]]["previous_success"] == ["226102"]
    assert first["name"] not in result["directional"]["B"]["226101"][first["key"]]
    assert len(result["directional"]["B"]["226101"][first["key"]]) == 2
    group["prev226101"]["passed"] = True
    with pytest.raises(ValueError, match="lost"):
        keep._select(recipe, samples, _measure)


def test_incomplete_history_cannot_shrink_the_panel():
    recipe, samples = _panels()
    recipe["cases"].pop()
    with pytest.raises(ValueError, match="historical"):
        keep._select(recipe, samples, _measure)


@pytest.mark.parametrize("study,seal", [("field248", "v2-seal254"), ("field370", "v2-seal374"),
                                         ("field413", "v2-seal417")])
def test_provenance_gates_precede_trajectory_access(tmp_path, study, seal):
    folder = tmp_path/seal/"completed"
    folder.mkdir(parents=True)
    path = folder/"promotion.json"
    path.write_text(json.dumps(dict(approval_sha256="a"*64, promote=False)))
    with pytest.raises(ValueError, match="fingerprint"):
        keep.plan(tmp_path, "a"*64, "f"*64, study=study)
    with pytest.raises(ValueError, match="unapproved"):
        keep.plan(tmp_path, "a"*64, keep.fingerprint(path), study=study)


@pytest.mark.parametrize("screen,registration", [("first248arm", "new"), ("buffer370arm", "old")])
def test_buffer_rejects_cross_study_inputs(tmp_path, monkeypatch, screen, registration):
    path = tmp_path/"v2-seal374/completed/promotion.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(approval_sha256="a"*64, promote=True)))
    pin = keep.fingerprint(path)
    approval = dict(screen=screen, registration_sha256=registration)
    monkeypatch.setattr(keep, "_review", lambda *args: (approval, pin))
    monkeypatch.setattr(keep, "_replacement_registration", lambda *args: "new")
    with pytest.raises(ValueError, match="different field promotion"):
        keep.plan(tmp_path, "a"*64, pin, study="field370")


def test_rejoin_review_output_and_reject_relabelled_pair(tmp_path, monkeypatch):
    """Exercise the actual review writer against synthetic in-memory observations."""
    _, samples = _panels()
    batches = {}
    dev = dict(inputs={}, paired_motion=True, splits={})
    replay = dict(inputs={}, retained=True)
    approval = dict(weights={}, decisions={}, gpu_uuid="synthetic", screen_bundle="fake")
    template = next(iter(samples["A"].values()))[1]["base"]
    for split, entries in samples.items():
        old = split == "retention"
        trial = keep.TRIALS[0] if old else "mock-"+split
        cases, records = [], {}
        for case, group in entries.values():
            case["dynamic"] = not old
            n = case["n"]
            cases.append(case)
            stratum = case.get("stratum", "old")
            roles = records.setdefault(stratum, {t: {} for t in keep.LABELS})
            for tag in group:
                status = dict(template, status="PASS", release=n, profile="flat" if old else "random",
                              ticks=n+(220 if old else 300), stable_tick=121 if old else 201,
                              final_hold=100, criteria_version=2, initial_hash="a", environment_hash="b",
                              command_hash="c", sha256=keep.digest([case["name"], tag]))
                status["authority"] = {p: dict(ticks=k, active=int(not tag.startswith("off")))
                                       for p, k in zip(review.PHASES, (n, 24, 196 if old else 276))}
                status["effect"] = dict(applied=True, next_tick=True, first_request=1,
                                        first_write=2, first_response=3, max_write_delta=.001)
                roles[tag][case["name"]] = status
        batches[trial] = cases
        path = tmp_path/("jobs-"+trial)/"transport.json"
        path.parent.mkdir()
        path.write_text(json.dumps(dict(records=records, weights={}, plan="mock")))
        (replay if old else dev)["inputs"][trial] = keep.fingerprint(path)
        verdict = replay if old else dev["splits"].setdefault(split, {})
        verdict["seeds"] = {str(s): dict(passed=len(entries), reject=False, lost=[], unsafe=[])
                            for s in keep.SEEDS}
        if old:
            public = tmp_path/trial/"plans/public.json"
            public.parent.mkdir(parents=True)
            public.write_text(json.dumps(cases))
    monkeypatch.setattr(review, "_verify", lambda *_: (approval, batches, dev, replay))
    folder = tmp_path/"report"
    report = review.review(tmp_path/"mock", "synthetic", folder)
    joined = keep._samples(folder, report, batches)
    assert [len(v) for v in joined.values()] == [96, 96, 78]
    path = folder/"pairs.jsonl"
    lines = path.read_text().splitlines()
    lines[0] = lines[1]
    path.write_text("\n".join(lines)+"\n")
    report["evidence"][path.name] = keep.fingerprint(path)
    with pytest.raises(ValueError, match="promoted pairs"):
        keep._samples(folder, report, batches)


def test_joint_requires_its_own_replacement_panel(tmp_path, monkeypatch):
    path = tmp_path/"v2-seal417/completed/promotion.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(approval_sha256="a"*64, promote=True)))
    pin = keep.fingerprint(path)
    approval = dict(screen="buffer370arm", registration_sha256="new")
    monkeypatch.setattr(keep, "_review", lambda *args: (approval, pin))

    def registration(root, bank, pins):
        assert bank == "v2-bank415" and pins is keep.JOINT_PREFLIGHT
        return "new"

    monkeypatch.setattr(keep, "_replacement_registration", registration)
    with pytest.raises(ValueError, match="different field promotion"):
        keep.plan(tmp_path, "a"*64, pin, study="field413")
