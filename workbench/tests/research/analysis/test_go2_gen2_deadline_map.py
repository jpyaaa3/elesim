"""Public diagnostics on synthetic physical clocks, never an exposure pass."""
import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_map as audit


def _rows(case, v=None):
    n = case["n"]
    rows = np.zeros((n+301, 59))
    rows[:, 0] = np.arange(len(rows))
    rows[:, 56:] = audit.commanded(case, len(rows)-1)
    rows[0, 9] = 1.
    rows[n+1:, 9] = 1.
    if v is None:
        v = rows[:-1, 56:]
    yaw = np.r_[0., np.cumsum(v[:, 2])*.01]
    rows[:, 6] = np.rad2deg(yaw)
    mid = (yaw[:-1]+yaw[1:])*.5
    x, y = np.cos(mid), np.sin(mid)
    rows[1:, 1] = np.cumsum(x*v[:, 0]-y*v[:, 1])*.01
    rows[1:, 2] = np.cumsum(x*v[:, 1]+y*v[:, 0])*.01
    return rows


def _motion(case, v=None, pulse=()):
    r = _rows(case, v)
    issues = []
    result = audit.motion(case, r, r[:, 9].astype(bool), pulse, issues)
    return result, issues


def test_pulse_separates_move_turn_and_recovery():
    c = dict(key="WQ", n=460, dynamic=True, switch=[
        [120, [-.8, 0., .8]], [148, [-.8, 0., -.8]], [229, [.8, 0., .8]]])
    result, events = _motion(c)
    assert not events
    assert [(w["start"], w["end"]) for w in result["windows"]] == [(70, 120), (179, 229), (410, 460)]
    first = result["edges"][0]
    assert first["short"] and first["recovered"] and first["next_window_end"] == 229
    assert first["responses"]["vx"]["response_ms"] == 50
    assert first["responses"]["vx"]["sign5_start_ms"] == 0
    assert result["windows"][0]["active_pct"]["wz"] == pytest.approx(100)
    assert result["windows"][0]["inactive_abs"]["vy"] == pytest.approx(0)
    v = audit.commanded(c, 759)
    v[120:148, 0] = .8
    result, events = _motion(c, v)
    assert any(e["reason"] == "no_pulse_response" and e["tick"] == 148 for e in events)
    assert audit._phase(c, 148, ()) == "pulse"


def test_hit_window_charges_post_recovery_and_not_exempt_samples():
    c = dict(key="DE", n=480, dynamic=True)
    v = audit.commanded(c, 779)
    v[210:275] = 0.
    data, events = _motion(c, v, [(210, 275)])
    assert not events
    assert [(w["start"], w["end"]) for w in data["windows"]] == [(150, 210), (275, 325), (275, 350)]
    assert audit._phase(c, 210, [(210, 275)]) == "cruise"
    assert audit._phase(c, 211, [(210, 275)]) == "impact_recovery"
    assert audit._phase(c, 275, [(210, 275)]) == "cruise"
    v[275:325, 1] *= .84
    data, events = _motion(c, v, [(210, 275)])
    assert events[0]["axis"] == "vy" and events[0]["tick"] == 325
    assert events[0]["excess_pp"] == pytest.approx(1.)
    assert data["windows"][1]["active_pct"]["vy"] == pytest.approx(84.)


def test_stand_restart_220_ticks_and_five_tick_revocation():
    c = dict(key="AQ", n=660, dynamic=True, gen2_restart="stand",
             switch=[[200, [0., 0., 0.]], [420, [0., -.35, .8]]])
    r = _rows(c)
    ready = r[:, 9].astype(bool)
    ready[321:421] = True
    dispatch = np.zeros((960, 6))
    dispatch[:, 0] = np.arange(len(dispatch))
    dispatch[:, 1] = -1
    dispatch[::2, 2] = 1
    issues = []
    report = audit.motion(c, r, ready, (), issues, dispatch=dispatch)
    first = report["pauses"][0]
    assert first["ok"] and not first["precision"]["ok"]
    assert first["final_hold"] == 100 and first["first_fresh_cts"] == 420 and not issues
    ready[270:275] = True
    audit.motion(c, r, ready, (), issues, dispatch=dispatch)
    assert issues[0]["tick"] == 275 and issues[0]["gate"] == "stand"
    with pytest.raises(ValueError, match="dispatch"):
        audit.motion(c, r, ready, (), [], dispatch=None)


def test_no_unknown_window_and_inactive_yaw_leak():
    c = dict(key="W", n=480, dynamic=False)
    v = audit.commanded(c, 779)
    v[150:350, 2] = .081
    data, events = _motion(c, v)
    assert data["windows"][0]["inactive_abs"]["wz"] == pytest.approx(.081)
    assert events[0]["tick"] == 350 and events[0]["reason"] == "yaw_leak"
    with pytest.raises(ValueError, match="unordered"):
        _motion(dict(c, switch=[[201, [0., 1., 0.]], [199, [1., 0., 0.]]]))


def test_clearance_and_brake_have_separate_origins():
    c = dict(key="WQ", n=460, dynamic=True, tail=300)
    r = _rows(c)
    r[461:, 1] += .012
    knee = np.full((761, 4), .18)
    knee[174, 1] = .144
    metrics = audit._clearance(c, dict(rows=r, knee_z=knee))
    assert metrics["first_front_below_150mm"] == metrics["min_front_tick"] == 174
    assert not metrics["directional_precision_gate"]
    assert metrics["braking"][0]["peak_mm"] == pytest.approx(12.)
