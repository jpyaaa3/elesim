"""Protocol-v6 optional Robot encoder history for LiDAR self-filtering."""
import json

import pytest

from elesim_protocol.contracts import DDS_CONTRACTS
from elesim_protocol.messages import ProtocolError
from elesim_protocol.payloads import validate_routed_payload, validate_slam_arm_samples


def _row(wall=1000., mono=100.):
    return [wall, mono, .02, 0, -.25, .3]


def _check_rejected(payload):
    with pytest.raises(ProtocolError):
        validate_slam_arm_samples(payload)
    with pytest.raises(ProtocolError):
        validate_routed_payload("telemetry", payload)


def test_v6_optional_measured_history_round_trips_to_immutable_float_rows():
    assert "slam_arm_samples" in DDS_CONTRACTS["telemetry"].notes
    assert validate_routed_payload("telemetry", {"q_source": "unknown"}).q is None
    for size in (1, 16):
        rows = [_row(1000 + i/30, 100 + i/30) for i in range(size)]
        payload = dict(q_source="measured", slam_arm_samples=rows, other=123)
        parsed = validate_routed_payload("telemetry", json.loads(json.dumps(payload)))
        assert parsed.raw == payload and parsed.q is None
        samples = validate_slam_arm_samples(parsed.raw)
        assert samples == tuple(tuple(row) for row in rows)
        assert all(type(value) is float for row in samples for value in row)
        parsed.raw["slam_arm_samples"][0][2] = 1.
        assert samples[0][2] == .02


def test_field_requires_a_measured_source_and_only_accepts_bounded_rows():
    for source in ({}, {"q_source": None}, {"q_source": "target"}, {"q_source": True}):
        _check_rejected(dict(source, slam_arm_samples=[_row()]))
    for rows in (None, [], {}, "123456", _row(), [_row()[:-1]], [_row()+[4]],
                 [_row(1000+i*.01, 100+i*.01) for i in range(17)]):
        _check_rejected(dict(q_source="measured", slam_arm_samples=rows))
    for payload in (None, [], {"q_source": "measured"}):
        with pytest.raises(ProtocolError):
            validate_slam_arm_samples(payload)


@pytest.mark.parametrize("column", range(6))
def test_only_real_finite_sensor_values(column):
    for bad in (True, None, "1", float("nan"), float("inf"), -float("inf"), 10**400):
        row = _row()
        row[column] = bad
        _check_rejected(dict(q_source="measured", slam_arm_samples=[row]))


@pytest.mark.parametrize("column", (0, 1))
def test_both_clocks_are_positive_bounded_and_strictly_increasing(column):
    for bad in (0., -1., 1e12):
        row = _row()
        row[column] = bad
        _check_rejected(dict(q_source="measured", slam_arm_samples=[row]))
    for step in (0., -.0001):
        row = _row(1000.001, 100.001)
        row[column] = _row()[column] + step
        _check_rejected(dict(q_source="measured", slam_arm_samples=[_row(), row]))


def test_clock_limits_use_whole_batch_even_if_consecutive_offsets_agree():
    for suffix in (
        [_row(1000.501, 100.5)], [_row(1000.5, 100.501)], [_row(1000.022, 100.020)],
        [_row(1000.0211, 100.020), _row(1000.0422, 100.040)],
        [_row(1000.0212, 100.020), _row(1000.040, 100.040), _row(1000.0588, 100.060)],
    ):
        _check_rejected(dict(q_source="measured", slam_arm_samples=[_row(), *suffix]))
    payload = dict(q_source="measured", slam_arm_samples=[_row(), _row(1000.5, 100.4981)])
    assert len(validate_slam_arm_samples(payload)) == 2
