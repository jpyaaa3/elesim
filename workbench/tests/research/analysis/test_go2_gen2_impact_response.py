import json

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_impact_response import independent_stop, response


def pair():
    base = dict(n=50, tail=50, path="D2", name="base")
    event = dict(start=10, link="base", region="body", direction_world=[1, 0, 0], impulse_ns=.3)
    trial = dict(base, name="body", gen2_impacts=dict(trace_substeps=False, events=[event]))
    def history(case):
        rows = np.zeros((101, 59))
        rows[:, 0] = np.arange(101)
        rows[:, 6] = 179.
        write = np.zeros((100, 19))
        write[:, 0] = 1
        return dict(case=json.dumps(case), rows=rows, write=write, fault="")
    report = dict(start=10, release=22, recovery_end=72, link="base", passed=True,
                  complete_impulse=True, observed_recovery=True, target=[.3, 0, 0, 0, 0, 0])
    return history(base), history(trial), report


def test_physical_clock_and_wrap():
    ref, trial, report = pair()
    rows = trial["rows"]
    rows[11:, 6] = -179
    rows[11, 14] = .013
    rows[11:73, 4] = 17.
    rows[75:, 9] = 1
    rows[90:, 1] = .01
    rows[72, 2] = .003
    rows[100, 7:9] = 1
    rows[90, 8] = 1
    result = response(ref, trial, report)
    assert result["tilt_violation"] == 72
    assert result["peak_yaw_delta_deg"] == pytest.approx(2)
    assert result["first_delta_mps"] == .013
    assert result["peak_offset_mm"] == result["deadline_offset_mm"] == 3
    assert result["deadline_yaw_delta_deg"] == pytest.approx(2)
    assert result["recovery_ticks"] == 0 and result["brake_flag_ticks"] == 1
    assert result["stop_offset_mm"] == 10
    assert result["final_hold"] == 26
    assert not result["promote"] and not result["training"]


@pytest.mark.parametrize("change", ["before", "command", "write", "missing", "impulse", "case", "fault"])
def test_reject_invalid_comparison(change):
    ref, trial, report = pair()
    if change == "before":
        ref["rows"][10, 4] = .01
    elif change == "command":
        ref["rows"][24, 56] = 1
    elif change == "write":
        trial["write"][10, 9] = .1
    elif change == "missing":
        report["observed_recovery"] = False
    elif change == "impulse":
        report["target"][0] *= -1
    elif change == "case":
        ref["case"] = json.dumps(dict(json.loads(ref["case"]), reflect=True))
    else:
        trial["fault"] = "lost_support"
    with pytest.raises(ValueError):
        response(ref, trial, report)


def test_impact_stop_recomputes_contact_and_preserves_revocation():
    _, trial, _ = pair()
    trial["case"] = json.dumps(dict(json.loads(trial["case"]), tail=300))
    rows = trial["rows"] = np.zeros((351, 59))
    rows[:, 0] = np.arange(351)
    rows[:50, 56] = .8
    rows[:, 3] = .3
    rows[251:, 9] = 1
    rows[251:, 10:14] = 45.
    stand = dict(body=[0., 0., .3], feet=np.zeros((4, 3)), joints=np.zeros(12), rpy=np.zeros(3))
    result = independent_stop(trial, stand)
    assert result["final_hold"] == 100 and not result["violations"]
    rows[300, 13] = 5.
    with pytest.raises(ValueError, match="disagrees"):
        independent_stop(trial, stand)
    rows[300, 9] = 0
    result = independent_stop(trial, stand)
    assert result["violations"] == [(300, "stand_revoked"), (300, "home100")]
    rows[50, 56] = .8
    with pytest.raises(ValueError, match="scheduled"):
        independent_stop(trial, stand)
