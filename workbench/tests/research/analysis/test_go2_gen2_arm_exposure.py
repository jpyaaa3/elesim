"""Synthetic post-step clocks. No training or controller admission."""
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_arm_exposure as arm
from workbench.research.experiments import go2_gen2_grip_sweep as spec
from workbench.tests.research.analysis.test_go2_gen2_grip_sweep import fixture


def _trial(monkeypatch, *, stop=None, delayed=True):
    case, z = fixture(monkeypatch, stop=stop, delayed=delayed)
    return case, z, spec.checked_path(case)


def test_release_counts_post_step_positions(monkeypatch):
    case, z, path = _trial(monkeypatch)
    row = arm._record(case, z, path)
    json.dumps(row, allow_nan=False)
    assert row["delivered"] and row["bounded"] and row["overlap_planned"]
    assert not row["budget_cut"] and not row["promote"]
    motion = row["exposure"]
    assert motion["outward"]["all_following"] == motion["returning"]["all_following"] == 210
    assert motion["drive"]["all_following"] == 314
    # The release write at 470 and all later writes up to and including 575.
    assert motion["braking_tail"]["following_ticks"] == [106]*4
    assert motion["measured_crossing"] == motion["commanded_crossing"] == dict(
        before_ticks=314, after_ticks=106, continuous=True)


def test_tracking_alone_cannot_prove_overlap(monkeypatch):
    case, z, path = _trial(monkeypatch)
    # A single repeated encoder sample can be within joint tracking bounds.
    k = case["n"]
    z["arm_measured"][k, 0] = z["arm_measured"][k-1, 0]
    z["held_samples"][181+k, 0] = z["arm_measured"][k, 0]
    z["arm_max_ratio"] = abs(z["arm_measured"][k, 0]-z["arm_target"][k, 0])/.001
    row = arm._record(case, z, path)
    assert row["reached"] and row["bounded"] and not row["delivered"]
    assert row["exposure"]["braking_tail"]["following_ticks"] == [105, 106, 106, 106]
    assert not row["exposure"]["measured_crossing"]["continuous"]
    assert row["exposure"]["commanded_crossing"]["continuous"]


@pytest.mark.parametrize("ticks", [0, 45, 469, 470, 471, 485, 620])
def test_fault_keeps_only_observed_prefix(monkeypatch, ticks):
    case, z, path = _trial(monkeypatch, stop=ticks)
    row = arm._record(case, z, path)
    assert not row["complete"] and not row["delivered"] and not row["budget_cut"]
    assert row["reached"] is (ticks >= 576)
    assert row["fault"] == "body_envelope"
    motion = row["exposure"]
    assert motion["release_observed"] is (ticks > 470)
    assert motion["measured_crossing"]["continuous"] is (ticks > 470)
    assert motion["braking_tail"]["all_following"] == max(0, min(ticks, 576)-470)


@pytest.mark.parametrize("limit", [None, 330])
def test_registered_training_and_budget_cut(monkeypatch, limit):
    case, z, path = _trial(monkeypatch, delayed=False, stop=limit)
    with pytest.raises(ValueError, match="training row"):
        arm.analyze(case, z)
    case.update(split="train", train_block=0, training_limit=limit or 770,
                credit_version=3, gen2_stage_three=True)
    z.update(case=json.dumps(dict(case, boot=True)), fault=np.array(""))
    calls = []
    def checked(plan):
        calls.append(plan)
        return path
    monkeypatch.setattr(arm, "commanded_path", checked)
    row = arm.analyze(case, z)
    assert calls == [case]
    assert row["budget_cut"] is bool(limit)
    assert row["delivered"] is (limit is None)
    assert not row["overlap_planned"] and not row["exposure"]["measured_crossing"]["continuous"]
    assert not row["exposure"]["braking_tail"]["all_commanded"]


@pytest.mark.parametrize("source", ["arm_target", "arm_measured", "held_samples", "rows"])
def test_inconsistent_timeline_is_not_an_undelivered_sweep(monkeypatch, source):
    case, z, path = _trial(monkeypatch)
    k = case["n"]
    if source == "rows":
        z[source][k, 56] = .8
    else:
        z[source][k+(181 if source == "held_samples" else 0), 0] += .01
    with pytest.raises(ValueError):
        arm._record(case, z, path)


def test_hinge_overtravel_cannot_hide_in_total():
    target = np.tile(spec.HOME, (10, 1))
    measured = np.repeat(target, [1, 1, 5, 5], axis=1)
    measured[6, 2:4] += np.deg2rad([-3., 3.])
    motion = arm._exposure(dict(arm_target=target, arm_measured=measured), 10, 6, 0, 3)
    assert motion["outside_limits_ticks"] == [0, 0, 1, 0]
    assert motion["braking_tail"]["all_following"] == 0
