"""Final policy comparisons use the registered clock, including on failures."""
from types import SimpleNamespace

import pytest

from workbench.research.analysis import go2_robust_acceptance as acceptance
from workbench.research.analysis import go2_robust_acceptance_contribution as credit
from workbench.research.analysis.go2_robust_acceptance_registry import COMPOUND, PHASES
from workbench.research.support.go2_gen2_criteria import FLAT, RANDOM


V2 = {"criteria_version": 2}
CASE = dict(id="one", split="E2", condition=dict(n=385, dynamic=True))


def score(start, rule=RANDOM):
    row = dict(initial_hash="1"*64, command_hash="2"*64, environment_hash="3"*64,
               release=385, ticks=385+rule.tail, criteria_version=2, profile=rule.name)
    timeline = [False if start is None else tick >= start for tick in range(1, rule.tail+1)]
    timing, errors = rule.stand(timeline)
    return dict(row, **timing, status="FAIL" if errors else "PASS")


def pair(left, right, *, case=CASE, freeze=V2):
    scores = {("one", "candidate"): left, ("one", "off"): right}
    return credit.paired([case], scores, "candidate", "off", freeze=freeze)


@pytest.mark.parametrize("tick", [202, 220, 221, 299, 300])
def test_late_final_hold_is_measurable_but_remains_a_failure(tick):
    good, late = score(201), score(tick)
    rescued = pair(good, late)
    assert rescued["wins"] == ["one"] and rescued["pairs"][0]["stand"] == 201-tick
    lost = pair(late, good)
    assert lost["losses"] == ["one"] and not lost["improved"]
    assert lost["pairs"][0]["stand"] == tick-201
    with pytest.raises(ValueError):
        pair(dict(late, status="PASS"), good)


def test_no_hold_and_early_fault_do_not_create_settling_times():
    failed = score(None)
    stopped = dict(failed, ticks=450, fault="body_envelope", final_hold=None)
    for row in (failed, stopped):
        result = pair(score(201), row)
        assert result["wins"] == ["one"] and result["stand_delta_ticks"]["count"] == 0


@pytest.mark.parametrize("change", [
    dict(stable_tick=0), dict(stable_tick=True), dict(stable_tick=301), dict(stable_tick=300.),
    dict(stable_tick=None), dict(ticks=605), dict(ticks=686), dict(release=384),
    dict(final_hold=7), dict(final_hold=True), dict(profile="flat"), dict(criteria_version=1),
])
def test_reject_inconsistent_pair_or_missing_trace(change):
    with pytest.raises(ValueError):
        pair(score(201), dict(score(300), **change))


def test_no_extended_window_on_flat_legacy_or_precision_cases():
    flat = dict(CASE, condition=dict(n=385))
    assert pair(score(141, FLAT), score(220, FLAT), case=flat)["wins"] == ["one"]
    with pytest.raises(ValueError):
        pair(score(141, FLAT), dict(score(220, FLAT), stable_tick=221), case=flat)
    with pytest.raises(ValueError):
        pair(score(201), score(300), case=flat)
    legacy = {k: v for k, v in score(100, FLAT).items() if k not in ("criteria_version", "profile")}
    for case, freeze in ((CASE, None), (CASE, {}), (CASE, {"criteria_version": 1}),
                         (dict(CASE, split="G"), V2), (dict(CASE, group="R"), V2)):
        assert pair(legacy, legacy, case=case, freeze=freeze)["both_pass"] == ["one"]
        with pytest.raises(ValueError):
            pair(legacy, dict(legacy, status="FAIL", stable_tick=221), case=case, freeze=freeze)
        with pytest.raises(ValueError):
            pair(score(201), score(300), case=case, freeze=freeze)


def test_selection_uses_frozen_rules():
    plan = dict(seeds=[1, 2], teacher=False, cases=[dict(CASE, split="select")])
    freeze = dict(V2, selected="dr-1")
    scores = {("one", role): score(201) for role in credit.branches(plan)}
    scores["one", "off"] = score(300)
    assert credit.selection(plan, freeze, scores)["improved"]


def test_e2_controls_and_phase_ablations_use_frozen_rules():
    cases, scores, effects = [], {}, {}
    for block in range(3):
        for family in range(1, 9):
            for key in COMPOUND:
                name = str(len(cases))
                condition = dict(CASE["condition"], block=block, family=family,
                                 delay=(10, 20, "dynamic")[block])
                cases.append(dict(CASE, condition=condition, id=name, key=key,
                                  group=str(family), roles=["candidate", "off", "D2", *PHASES]))
                scores[name, "candidate"] = dict(score(201), tracking_error=2.)
                for role in ("off", "D2", *PHASES):
                    scores[name, role] = dict(score(300), reason="home100", tracking_error=4.)
                    effects[name, role] = dict(applied=True, next_tick=True, first_response=3)
    ctx = SimpleNamespace(plan=dict(cases=cases), freeze=V2, scores=scores, effects=effects)
    result = acceptance._e2(ctx)
    assert result["status"] == "PASS"
    assert all(item["improved_blocks"] == 3 for item in result["controls"].values())
    assert all(item["comparison"]["stand_delta_ticks"]["median"] == -99
               for item in result["phases"].values())
