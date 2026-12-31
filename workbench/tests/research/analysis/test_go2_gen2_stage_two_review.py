"""A complete gate must agree with both streams and the underlying pairs."""
from copy import deepcopy
import json

import pytest

from workbench.research.analysis import go2_gen2_stage_two_review as review
from workbench.tests.research.analysis.test_go2_gen2_stage_two_admission import family


def samples():
    items = {}
    for row in family():
        for tag, score in row.scores.items():
            score.update(initial_hash="a", environment_hash="b", command_hash="c",
                         release=420, profile="random", final_hold=100,
                         authority={p: dict(ticks=n, active=int(not tag.startswith("off")))
                                    for p, n in zip(review.PHASES, (420, 24, 276))})
            score["effect"].update(first_request=1, first_write=2, first_response=3,
                                   max_write_delta=.001)
        items[row.case["scene"]] = (row.case, row.scores)
    return items


def test_pairing_reports_common_deltas_and_isolates_nominal_regression():
    items = samples()
    case, roles = next(iter(items.values()))
    roles["dr226101"].update(tracking_error=1.9, unloaded_ms=0, final_hold=101, stable_tick=200)
    roles["nom226101"]["passed"] = False
    result, pairs = review.comparisons(items, 226101, "A")
    assert review.qualifies("A", result)
    assert len(pairs) == 4*96 and result["responded"] == 96
    assert result["comparisons"]["nom226101"]["recovered"] == [case["scene"]]
    delta = pairs[1]["candidate_minus_control"]
    assert delta["stable_tick"] == -1 and delta["tracking_error"] == pytest.approx(-.1)
    assert delta["unloaded_ms"] == -5
    assert pairs[3]["candidate_minus_control"] is None
    assert result["comparisons"]["off226101"]["recovered"] == []
    assert result["witness"]["effect"]["first_response"] == 3


@pytest.mark.parametrize("missing", ["off", "version", "timeline", "authority", "hold", "environment"])
def test_mixed_or_incomplete_pairs(missing):
    items = samples()
    _, roles = next(iter(items.values()))
    x, y = roles["dr226102"], roles["off226102"]
    if missing == "off":
        del roles["off226102"]
    elif missing == "version":
        x["profile"] = "flat"
    elif missing == "timeline":
        x["effect"]["first_response"] = 1
    elif missing == "authority":
        y["authority"]["landing"]["active"] = 1
    elif missing == "hold":
        x["stable_tick"] = 205
    else:
        x["environment_hash"] = "changed"
    with pytest.raises(ValueError):
        review.comparisons(items, 226102, "A")


def test_no_unobserved_or_lost_success_credit():
    items = samples()
    report, _ = review.comparisons(items, 226101, "A")
    for update in (dict(responded=0), dict(lost=["A"]), dict(passed=92), dict(executed=95)):
        assert not review.qualifies("A", dict(report, **update))
    for field, required in (("stratum", 31), ("direction", 11)):
        other = deepcopy(report)
        next(iter(other[field].values()))["passed"] = required-1
        assert not review.qualifies("A", other)
    for _, roles in items.values():
        for p in review.PHASES:
            roles["dr226101"]["authority"][p]["active"] = 0
    row, _ = review.comparisons(items, 226101, "A")
    assert not review.qualifies("A", row)
    assert not review.qualifies("retention", dict(passed=77, executed=77, lost=[]))


def test_retention_and_development_stay_separate(tmp_path):
    save = lambda n: tmp_path / f"retention-{n:02d}.json"
    save(0).write_text(json.dumps({"inputs": {}}))
    save(2).write_text(json.dumps({"inputs": {"first": "pin"}}))
    with pytest.raises(ValueError, match="noncontiguous"):
        review._prefix(tmp_path, "retention", ["first", "second"])
    save(1).write_text("{}")
    with pytest.raises(ValueError, match="prefix"):
        review._prefix(tmp_path, "retention", ["first", "second"])
    save(2).write_text(json.dumps({"inputs": {"first": "pin", "second": "pin"}}))
    assert review._prefix(tmp_path, "retention", ["first", "second"])[0] == ("first", "second")
