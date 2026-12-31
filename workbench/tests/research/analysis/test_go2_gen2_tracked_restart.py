"""The physical request clock is distinct from the tracked CTS target."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_full_stop import admission
from workbench.research.analysis.go2_gen2_transport import arm_evidence


def _record(sign=1, *, delay=0):
    stop, resume, end = 160, 380, 540
    direction = [.8, 0., sign*.8]
    case = dict(key="WQ" if sign == 1 else "WE", path="D2", dynamic=True,
                gen2_restart="stand", gen2_terminal="angular135", event_stop=True,
                switch=[[stop, [0., 0., 0.]], [resume, direction]],
                scales=[1.1, 1.1, 1.055], n=end, tail=300)
    n = end + case["tail"]
    rows = np.zeros((n+1, 59))
    rows[:, 0] = np.arange(n+1)
    rows[:stop, 56:] = rows[resume:end, 56:] = direction
    rows[270:resume+delay+1, 9] = 1
    dispatch = np.zeros((n, 6))
    dispatch[:, 0] = np.arange(n)
    dispatch[:, 1] = -1
    dispatch[stop:resume+delay, 1] = np.arange(220+delay)
    dispatch[end:, 1] = np.arange(300)
    live = np.flatnonzero(dispatch[:, 1] == -1)
    dispatch[live[::2], 2] = 1
    # World +y maps into body +x. A constant, exactly representable measured
    # speed gives a closed-form correction with no clipping before either stop.
    rows[live, 6] = 90.
    rows[live, 15] = .796875
    rows[live, 19] = sign*.796875
    updates = np.maximum(0, np.arange(1, len(live)+1)-47)
    shift = .01 * (.8-.796875) * (1-.995**updates) / (1-.995)
    dispatch[live, 3:] = (direction + shift[:, None]*[1, 0, sign]) * case["scales"]
    write = np.zeros((n, 19))
    write[stop+24:resume+delay, 1] = write[end+24:, 1] = 1
    return case, rows, dispatch, write


@pytest.mark.parametrize("sign", [-1, 1])
def test_tracker_pauses_across_stand_without_changing_request_boundaries(sign):
    case, rows, log, writes = _record(sign)
    tracked = dict(case, gen2_stage_two=True)
    result = admission(tracked, rows, log, writes)
    assert result["restarted_on_time"]
    assert [(s["start"], s["end"], s["first"]) for s in result["dispatch"]["segments"]] == [
        (0, 160, 0), (380, 540, 380)]
    # Resetting or advancing the tracker during the pause corrupts this tick.
    log[380, 3:] = rows[380, 56:] * case["scales"]
    with pytest.raises(AssertionError):
        admission(tracked, rows, log, writes)


def test_historical_dispatch_still_requires_the_unadjusted_target():
    case, rows, log, writes = _record()
    with pytest.raises(AssertionError):
        admission(case, rows, log, writes)
    log[:, 3:] = rows[:-1, 56:] * case["scales"]
    assert admission(case, rows, log, writes)["restarted_on_time"]
    with pytest.raises(AssertionError):
        admission(dict(case, gen2_stage_two=True), rows, log, writes)


def test_blocked_restart_is_charged_even_with_corrected_live_targets():
    case, rows, log, writes = _record(delay=2)
    result = admission(dict(case, gen2_stage_two=True), rows, log, writes)
    assert result["dispatch"]["segments"][1]["first"] == 382
    assert result["dispatch"]["blocked"] == 2
    assert not result["restarted_on_time"]


def test_arm_review_selects_the_expanded_controller_without_editing_public_case(monkeypatch):
    from workbench.research.analysis import go2_gen2_axis, go2_gen2_motionload

    monkeypatch.setattr(go2_gen2_axis, "paired_delivery", lambda *args: {"reached": True})
    monkeypatch.setattr(go2_gen2_motionload, "support", lambda *args: {"readback": True})
    monkeypatch.setattr(go2_gen2_motionload, "rates", lambda *args: {"complete": True})
    case, rows, log, writes = _record()
    z = dict(fault="", write=writes, gen2_dispatch=log, rows=rows,
             case=json.dumps(dict(case, boot=True, gen2_stage_two=True)))
    assert arm_evidence(z, case, {})["bounded"]
    assert "gen2_stage_two" not in case
    z["case"] = json.dumps(dict(case, boot=True))
    with pytest.raises(AssertionError):
        arm_evidence(z, case, {})
    z["case"] = json.dumps(dict(case, gen2_stage_two=1))
    with pytest.raises(ValueError, match="stage-two stamp"):
        arm_evidence(z, case, {})
