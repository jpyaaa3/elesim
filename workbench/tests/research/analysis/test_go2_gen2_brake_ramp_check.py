"""Directly constructed command histories, independent of the brake classes."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_score import commanded
from workbench.research.analysis.go2_gen2_brake_ramp_check import check
from workbench.tests.research.analysis.test_go2_gen2_brake_reserve_audit import REF


PROFILE = dict(gen2_planted_ticks=0, gen2_reach_ticks=10, gen2_brake_lead=1,
               gen2_bearing_hind=True, gen2_margin_choice=True, gen2_trunk_reserve=True,
               gen2_hold_damping=True, gen2_measured_reserve=True, gen2_transfer_drift=True)


def trial(key, power, *, release=55, prefix=35, lead=0, lateral_limit=.23):
    case = dict(name="practice-"+key, n=release, tail=35, key=key, path="D2",
                scales=[1.1, 1.1, 1.021], gen2_stage_two=True, gen2_diagonal_catch=True,
                event_stop=dict(mode="transfer", power=4.5, swing_window=6, verify_departure=True),
                reverse_stop=dict(mode="transfer", power=2.3), reverse_turn=True,
                lateral_stop=dict(mode="transfer", power=3.1), lateral_limit=lateral_limit)
    ticks = release+prefix
    rows = np.zeros((ticks+1, 59))
    rows[:, 0] = np.arange(ticks+1)
    rows[:, 56:] = commanded(case, ticks)
    rows[:, 14], rows[:, 19] = rows[:, 56], rows[:, 58]
    rows[:, 10:14] = 50.
    rows[:, 44:56] = REF["feet"].ravel()
    if lead:
        # The trailing diagonal is still loaded. Its measured hind load
        # cancels the pending launch and advances the taper after release.
        rows[release, 14] = .8
        rows[release, 44:56:3] += [-.04, .04, .04, -.04]
    trace = np.zeros((ticks, 39))
    trace[:, :3] = rows[:-1, 56:]*case["scales"]
    if prefix > 0:
        age = np.arange(prefix)
        fraction = np.maximum(0., 1.-(age+lead*(age > 0))/24.)**power
        trace[release:, :3] = trace[release-1, :3]*fraction[:, None]
    writes = np.zeros((ticks, 19))
    writes[:, 0], writes[release+24:, 1] = 1., 1.
    timing = np.zeros((ticks, 4))
    timing[:release+24:2, 0] = .01
    return case, dict(case=json.dumps(dict(case, boot=True)), rows=rows, trace=trace,
                      stand=np.zeros(12), write=writes, timing=timing,
                      release_offset=np.array(0), entry=release+24 if prefix > 24 else -1,
                      fault="lost_support" if prefix < case["tail"] else "")


@pytest.mark.parametrize("key", ["WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE"])
def test_every_axis_and_first_zero_are_verified(key, tmp_path):
    power, law = {"W": (4.5, "event_stop"), "S": (2.3, "reverse_stop")}.get(key[0], (1., "linear"))
    case, z = trial(key, power)
    path = tmp_path/"trial.npz"
    np.savez(path, **z)
    with np.load(path, allow_pickle=False) as data:
        r = check(data, case, REF, profile=PROFILE)
    assert r["law"] == law and r["dispatch_ticks"] == 12 and r["maximum_error"] < 1.e-10
    assert json.loads(json.dumps(r, allow_nan=False))["complete"]
    for axis, label in enumerate(("vx", "vy", "yaw_rate")):
        for age in (0, 9, 24, 27):
            k = case["n"]+age
            z["trace"][k, axis] += .01
            with pytest.raises(ValueError, match=f"{law} tick {k} age {age} {label}"):
                check(z, case, REF, profile=PROFILE)
            z["trace"][k, axis] -= .01


def test_scaled_side_request_selects_the_law():
    for limit, power, law in ((.36, 1., "linear"), (.4, 3.1, "lateral_stop")):
        case, z = trial("DE", power, lateral_limit=limit)
        assert check(z, case, REF, profile=PROFILE)["law"] == law


def test_measured_release_and_profile_change_the_forward_ramp():
    case, z = trial("WQ", 4.5, release=58, lead=1)
    assert check(z, case, REF, profile=PROFILE)["maximum_error"] < 1.e-10
    with pytest.raises(ValueError, match="event_stop tick 59"):
        check(z, case, REF, profile={})
    z["rows"][58, 12] = 6.
    with pytest.raises(ValueError, match="event_stop tick 59"):
        check(z, case, REF, profile=PROFILE)


@pytest.mark.parametrize("prefix", [-1, 0, 1, 12, 24, 30])
def test_protection_preserves_only_observed_taper(prefix):
    case, z = trial("SQ", 2.3, prefix=prefix)
    result = check(z, case, REF, profile=PROFILE)
    assert result["checked_ticks"] == max(0, prefix)
    assert not result["complete"] and result["fault"] == "lost_support"
    if prefix <= 0:
        assert result["law"] is None and result["maximum_error"] is None


def test_wrong_dispatch_offset_and_entry_are_distinct():
    case, z = trial("AE", 1.)
    with pytest.raises(ValueError, match="handoff"):
        check(dict(z, entry=z["entry"]-1), case, REF, profile=PROFILE)
    with pytest.raises(ValueError, match="offset"):
        check(dict(z, release_offset=np.array(1)), case, REF, profile=PROFILE)
    z["timing"][case["n"], 0] = .01
    with pytest.raises(ValueError, match="dispatch"):
        check(z, case, REF, profile=PROFILE)
