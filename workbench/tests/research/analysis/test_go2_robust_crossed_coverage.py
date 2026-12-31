"""Check the 144-cell denominator from synthetic decisions and terminations."""
from collections import Counter
from copy import deepcopy
import json

import pytest

from workbench.research.analysis import go2_robust_crossed_coverage as coverage
from workbench.research.analysis.go2_robust_acceptance_contribution import Training
from workbench.research.experiments import go2_robust_context as context
from workbench.research.experiments.go2_robust_crossed_plan import crossed, SEEDS
from workbench.tests.research.experiments.test_go2_robust_context_plan import development, INITIAL
from workbench.tests.research.experiments.test_go2_robust_crossed_plan import index


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    folder = tmp_path_factory.mktemp("crossed")
    p = folder/"jg05/plans/jg05.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(development()))
    return folder


def _measure(c, reason=""):
    return dict(case=c["name"], registration_sha256=coverage.digest(c), command=c["key"],
                suite=c["suite"], target=context.target_name(c["robust"]),
                block=c["train_block"], reserve=c["train_reserve"], family=c["family"],
                steps=c["n"]+220, fault="", issues=[], budget_cut=False,
                used=not reason, discard_reason=reason, motor=None if reason else 3,
                head=index(c)[0], chosen=2, phase="walk")


def _result(plan, rows):
    role = plan[0]["branch"]
    branch, seed = role.split("-")
    discard = Counter(r["discard_reason"] for r in rows if not r["used"])
    n = sum(discard.values())
    report = Training(int(seed), branch == "dr", False, sum(r["steps"] for r in rows),
                      2, 2, len(rows)-n, n, tuple(discard), INITIAL, "b"*64, "c"*64)
    return role, report, rows, {}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dr", [True, False])
def test_every_actual_head_including_later_decisions_and_placements(root, seed, dr):
    plan = crossed(root, seed, dr, INITIAL)
    assert all(coverage.cell(c) == index(c) for c in plan)
    rows = [_measure(c) for c in plan if not c["train_reserve"]]
    out = coverage.summarize(plan, _result(plan, rows))
    assert out["used_cells"] == out["primary_used"] == out["used_pairs"] == 144
    assert out["scheduled_cells"] == out["used_cells_without_physical_issue"] == 144
    assert not out["missing"] and out["randomized"] == dr
    assert all(c["primary"]["lag_ticks"] == 1 and c["reserve"] is None for c in out["cells"])
    json.dumps(out, allow_nan=False)


def test_no_motor_change_unreached_and_real_fault_are_distinct(root):
    plan = crossed(root, SEEDS[0], True, INITIAL)
    rows = [_measure(c) for c in plan if not c["train_reserve"]]
    for r in rows[:2]:
        r.update(used=False, motor=None, discard_reason="no_motor_effect")
    for r in rows[2:4]:
        r.update(used=False, motor=None, discard_reason="decision_unreached")
        del r["chosen"], r["head"], r["phase"]
    rows[4]["issues"] = [(300, "no_transfer")]
    summary = coverage.summarize(plan, _result(plan, rows))
    assert summary["used_pairs"] == summary["used_cells"] == 142
    assert summary["reached_pairs"] == 143
    assert summary["used_cells_without_physical_issue"] == 141
    assert summary["issues"] == {"no_transfer":1}
    assert summary["discarded_trials"] == {"no_motor_effect":2, "decision_unreached":2}
    assert {m["reasons"][0] for m in summary["missing"]} == {"decision_unreached", "no_motor_effect"}


def test_reserve_only_fills_its_own_cell_and_cut_cannot_count(root):
    plan = crossed(root, SEEDS[0], True, INITIAL)
    primary = [c for c in plan if not c["train_reserve"]]
    reserves = [c for c in plan if c["train_reserve"] and not c["train_block"]]
    rows = [_measure(c) for c in primary]
    target = index(reserves[0])
    for c, r in zip(primary, rows, strict=True):
        if index(c) == target:
            r.update(used=False, motor=None, discard_reason="no_motor_effect")
    # Retain four genuine early terminations and allow one complete spare
    # pair followed by only the first sign of the next spare.
    remaining = 2*(reserves[0]["n"]+220)+13
    for i, r in enumerate(rows[:4]):
        loss = remaining//(4-i)
        remaining -= loss
        r["steps"] -= loss
        r.update(fault="body_envelope", issues=[(r["steps"], "body_envelope")])
    spare = [_measure(c) for c in reserves[:2]] + [_measure(reserves[2], "budget_cut")]
    spare[-1].update(steps=13, budget_cut=True)
    count = sum(c["train_block"] == 0 for c in primary)
    rows[count:count] = spare
    out = coverage.summarize(plan, _result(plan, rows))
    assert out["primary_used"] == 143 and out["recovered_by_reserve"] == 1
    assert out["used_cells"] == 144 and out["discarded_trials"]["budget_cut"] == 1
    assert out["issues"] == {"body_envelope":4}
    assert out["attempted_pairs"] == 146 and out["used_pairs"] == 144
    assert out["complete_pairs"] == 145 and out["attempted_trials"] == 291


@pytest.mark.parametrize("failure", ["plan", "order", "head", "family", "clock", "half", "credit"])
def test_rejects_misleading_coverage(root, failure):
    plan = crossed(root, SEEDS[1], False, INITIAL)
    rows = [_measure(c) for c in plan if not c["train_reserve"]]
    result = _result(plan, rows)
    if failure == "plan":
        plan = deepcopy(plan)
        plan[0]["noise_seed"] += 1
        plan[1]["noise_seed"] += 1
    if failure == "order":
        rows.reverse()
    if failure == "head":
        rows[0]["head"] = (rows[0]["head"]+1) % 36
    if failure == "family":
        plan[0]["family"] = plan[1]["family"] = 4
    if failure == "clock":
        rows[0]["motor"] = rows[1]["motor"] = 1
    if failure == "half":
        rows[0].update(used=False, motor=None, discard_reason="missing_mate")
    if failure == "credit":
        rows[0]["motor"] = None
    with pytest.raises(ValueError):
        coverage.summarize(plan, result)


def test_same_total_cannot_conceal_shift_between_updates(root):
    from workbench.research.analysis.go2_robust_crossed_pair import paired
    runs = []
    for randomized in (True, False):
        plan = crossed(root, SEEDS[0], randomized, INITIAL)
        runs.append(_result(plan, [_measure(c) for c in plan if not c["train_reserve"]]))
    assert sum(paired(*runs)) == 170928
    with pytest.raises(ValueError, match="incomparable"):
        paired(runs[0], runs[0])
    rows = runs[1][2]
    rows[0]["steps"] += 1
    rows[-1]["steps"] -= 1
    with pytest.raises(ValueError, match="budgets"):
        paired(*runs)
