from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_failure_clock as clock
from workbench.research.analysis import go2_gen2_deadline_failure_report as report


@pytest.fixture
def trial():
    rows = np.zeros((9, 59))
    rows[:, 0] = np.arange(9)
    rows[0, 56:59] = [1., 0., 1.]
    rows[2:4, 56:59] = [0., .8, -.8]
    rows[7, 56:59] = [-1., 0., 1.]  # Next command cannot explain state 7.
    rows[:, 12:14] = 10.
    rows[5:7, 12:14] = 5.
    rows[4, 5], rows[7, 5], rows[8, 5] = 3., -16., 30.
    z = dict(rows=rows, case=json.dumps(dict(split="screen", scene="s")),
             robust_phase=np.array(["walk", "hold", "walk", "walk", "decel", "decel", "settle", "walk"]),
             domain_contacts=np.array([[1, 3, 30], [5, 30, 10], [6, 4, 30]]))
    row = dict(scene="s", ticks=8, fault="", passed=False, checkpoint="v10",
               arm=dict(worst_tracking_ratio=.9, payload_kg=1., mode="H"),
               evidence=dict(gpu="gpu", hash="trajectory"),
               first_violation=dict(tick=7, reason="tilt", servo_phase="settle", limit_deg=15., excess_deg=1.))
    return row, z


def test_last_request_before_first_violation_and_post_write_clock(trial):
    record = clock.clock(*trial)
    assert record["last_request"] == "AE"
    assert record["front_contact_ticks"] == [6]
    assert record["tilt_axis"] == "pitch"
    assert record["stop_age_ticks"] == 3
    assert record["stops"] == [dict(start=4, command="AE", after_ticks=3, rear_loss=2,
                                    release_pitch=3., peak_pitch=16.)]
    assert report.cause(record) == "정지 중 기울기"
    with pytest.raises(ValueError, match="wrong release"):
        report.cause(dict(record, stop_age_ticks=4))


def test_terminal_row_uses_last_write_without_inventing_a_release(trial):
    row, z = trial
    row["first_violation"].update(tick=8, servo_phase="walk", excess_deg=15.)
    record = clock.clock(row, z)
    assert record["last_request"] == "SQ" and record["stop_age_ticks"] is None
    assert report.cause(record) == "보행 중 기울기"
    with pytest.raises(ValueError, match="pass with violation"):
        report.cause(dict(record, ok=True))


@pytest.mark.parametrize("tick", [-1, 9])
def test_failure_outside_state_clock(trial, tick):
    row, z = trial
    row["first_violation"]["tick"] = tick
    with pytest.raises(ValueError, match="invalid failure clock"):
        clock.clock(row, z)


def test_inconsistent_trajectory_or_failure_is_rejected(trial):
    row, z = trial
    for mismatch in (dict(scene="other"), dict(ticks=9)):
        with pytest.raises(ValueError, match="wrong input clock"):
            clock.clock(row | mismatch, z)
    with pytest.raises(ValueError, match="wrong measured tilt"):
        clock.clock(row | dict(first_violation=row["first_violation"] | dict(excess_deg=2.)), z)
    z["rows"][:7, 56:59] = 0.
    with pytest.raises(ValueError, match="no command"):
        clock.clock(row, z)
    z["rows"][2, 0] = 1.
    with pytest.raises(ValueError, match="wrong input clock"):
        clock.clock(row, z)


def test_arm_attribution_requires_contact_and_tracking(trial):
    record = dict(clock.clock(*trial), first=dict(reason="arm_not_reached"))
    assert report.cause(record) == "앞 고관절과 플레이트 접촉"
    for mismatch in (dict(front_contact_ticks=[]), dict(tracking_error_ratio=1.01)):
        with pytest.raises(ValueError, match="arm error needs separate review"):
            report.cause(record | mismatch)


def test_reject_changed_score_and_unverified_readback(tmp_path):
    path = tmp_path / "v2-causes1173"
    path.mkdir()
    pins = {str(i): "a" * 64 for i in range(14)}
    file = path / "pins.json"
    file.write_text(json.dumps(pins))
    assert clock.checked(file, sha256(file.read_bytes()).hexdigest()) == pins
    with pytest.raises(ValueError, match="source changed"):
        clock.checked(file, "0" * 64)
    with pytest.raises(ValueError, match="unexpected cohort"):
        clock.collect(tmp_path, pins)
    data = dict(promote=False, pins=pins, records={str(i): {} for i in range(192)})
    (path / "clocks.json").write_text(json.dumps(data))
    (path / "verified.ok").write_text("bad  clocks.json\nbad  stage.sha256\n")
    with pytest.raises(ValueError, match="changed readback"):
        report.evidence(tmp_path)
