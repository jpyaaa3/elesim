"""Offline checks of the two independent stopping clocks."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_audit import measured_stop
from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_gen2_functional_stop import analyze
from workbench.research.support.go2_gen2_criteria import FLAT, RANDOM


REF = dict(body=np.array([0., 0., .3]), joints=np.zeros(12), feet=np.zeros((4, 3)),
           rpy=np.zeros(3))


def trial(rules=RANDOM, release=20, post=None, **fields):
    case = dict(key="WQ", dynamic=rules == RANDOM, n=release, tail=rules.tail)
    case.update(fields)
    ticks = release+(case["tail"] if post is None else post)
    rows = np.zeros((ticks+1, 59))
    rows[:, 0] = np.arange(ticks+1)
    rows[:, 3] = .3
    rows[:, 10:14] = 40.
    rows[:, 56:] = commanded(case, ticks)
    writes = np.zeros((ticks, 19))
    writes[:, 0] = 1.
    writes[release:, 1] = 1.
    return case, dict(rows=rows, write=writes, fault="", case=json.dumps(dict(case, boot=True)))


def score(case, z):
    rows = z["rows"]
    rows[:, 9] = measured_stop(rows, REF)
    result = analyze(case, z, REF)
    json.dumps(result, allow_nan=False)
    assert result["analysis_only"] and not result["promote"]
    return result


@pytest.mark.parametrize("rule", [FLAT, RANDOM])
def test_measured_post_release_only_and_last_required_tick(rule):
    case, z = trial(rule)
    z["rows"][:-rule.hold, 14] = .3
    result = score(case, z)
    assert result["functional"] == result["strict"]
    assert result["strict"]["ok"] and result["strict"]["tail"] == rule.hold
    assert result["strict"]["confirmed_tick"] == rule.tail-rule.hold+5
    assert result["metrics"]["speed_mps"]["first_tick"] == case["n"]+1
    z["rows"][-rule.hold, 14] = .3
    failed = score(case, z)["functional"]
    assert not failed["ok"] and failed["margin"] == -1
    assert failed["first_violation"] == case["n"]+rule.tail-rule.hold+1


@pytest.mark.parametrize("axis,value", [(20, .06), (3, .312), (44, .017), (5, 1.01)])
def test_97_precise_128_functional(axis, value):
    case, z = trial()
    z["rows"][:-128, 17] = .1
    z["rows"][-128:-97, axis] = value
    result = score(case, z)
    assert result["functional"]["ok"] and result["functional"]["tail"] == 128
    assert not result["strict"]["ok"] and result["strict"]["tail"] == 97
    assert result["strict"]["margin"] == -3


@pytest.mark.parametrize("column,value,metric", [
    (13, 5., "min_load_N"), (55, .010, "height_range_m"), (4, 3.44, "tilt_rad"),
    (16, .02, "speed_mps"), (19, .08, "angular_radps")])
def test_independent_dynamic_conditions(column, value, metric):
    case, z = trial()
    z["rows"][-1, column] = value
    result = score(case, z)
    assert not result["functional"]["ok"] and not result["strict"]["ok"]
    assert result["metrics"][metric]["required_hold"] == dict(first_tick=320, ticks=1)
    assert result["metrics"][metric]["worst_tick"] == 320
    assert sum(item["ticks"] for item in result["metrics"].values()) == 1


@pytest.mark.parametrize("streak", [4, 5])
def test_confirmation_and_single_tick_revocation(streak):
    case, z = trial()
    z["rows"][case["n"]+1+streak, 17] = .1
    result = score(case, z)
    for field in ("strict", "functional"):
        details = result[field]
        assert details["ok"] is (streak == 4)
        assert details["confirmed_tick"] == (5 if streak == 5 else 10)
        assert details["relapse"] is (streak == 5)
        assert details["revoked_tick"] == (26 if streak == 5 else None)


@pytest.mark.parametrize("length", [-20, -1, 0, 4, 100, 220, 299])
def test_truncation_never_passes_even_if_every_sample_is_ready(length):
    case, z = trial(post=length)
    result = score(case, z)
    assert not result["complete"] and not result["functional"]["ok"] and not result["strict"]["ok"]
    assert result["strict"]["tail"] == max(length, 0)
    assert result["functional"]["observed"] == max(length, 0)
    if length <= 0:
        assert result["metrics"]["min_load_N"]["worst"] is None


def test_nominal_guard_does_not_extend_the_stopping_deadline():
    case, z = trial(FLAT, tail=300, split="train")
    z["rows"][21:162, 12] = 0.
    result = score(case, z)
    assert not result["strict"]["ok"] and result["strict"]["tail"] == 79
    z["rows"][:, 12] = 40.
    z["rows"][241, 12] = 0.
    result = score(case, z)
    assert not result["strict"]["ok"] and result["strict"]["first_violation"] == 241
    assert result["strict"]["relapse"] and result["strict"]["revoked_tick"] == 241


def test_balance_reports_the_whole_clock_including_late_fault():
    case, z = trial()
    z["rows"][1, 4] = 15.
    z["rows"][8, 4] = -15.01
    z["rows"][-1, 5] = 31.4
    z["fault"] = "body_envelope"
    result = score(case, z)
    assert result["first_excess_tick"] == 8 and result["excess_ticks"] == 2
    assert result["tilt"] == 31.4 and result["worst_tilt_tick"] == 320
    assert not result["complete"] and not result["strict"]["ok"]


def test_truncated_protection_reports_both_clock_and_balance():
    case, z = trial(post=117)
    z["rows"][100:111, 10:14] = 0.
    z["rows"][-2:, 5] = [15.01, 32.]
    z["fault"] = "body_envelope"
    result = score(case, z)
    assert result["support_loss"] == dict(first_tick=109, ticks=2)
    assert result["first_excess_tick"] == 136 and result["worst_tilt_tick"] == 137
    assert result["fault"] == "body_envelope" and not result["functional"]["ok"]


def test_cannot_pad_the_training_budget_to_pass():
    case, z = trial(split="train", training_limit=300)
    with pytest.raises(ValueError, match="timeline"):
        score(case, z)


def test_verified_pulse_relief_excludes_the_deadline_and_incoming_sample():
    case, z = trial(release=210, push=.3)
    z["domain_force"] = np.column_stack((np.arange(100, 110), np.ones((10, 3))))
    z["rows"][[100, 101, 159, 160], 4] = 19.
    result = score(case, z)
    assert result["first_excess_tick"] == 100 and result["excess_ticks"] == 2
    assert result["functional"]["ok"]
    z["domain_force"][5, 0] = 100.
    with pytest.raises(ValueError, match="push"):
        score(case, z)


def test_reduced_record_has_no_claim_of_writer_identity():
    case, z = trial()
    assert score(case, z)["final_writer"]["owner"] is None
    z["source"] = np.tile([2, 0, -1, -1, -1, 0, 0], (320, 1))
    z["write"][220, 0] = 2
    writer = score(case, z)["final_writer"]
    assert writer == dict(tick=319, owner=2, mode="position", non_single=dict(first_tick=220, ticks=1))


@pytest.mark.parametrize("column,value", [(0, 2.), (9, 0.), (14, np.nan), (56, 0.)])
def test_reject_broken_clock_commands_and_forged_readiness(column, value):
    case, z = trial()
    z["rows"][:, 9] = 1.
    z["rows"][4, column] = value
    with pytest.raises(ValueError):
        analyze(case, z, REF)
