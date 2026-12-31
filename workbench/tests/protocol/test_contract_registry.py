from __future__ import annotations

import pytest

from elesim_protocol.contracts import DDS_CONTRACTS, validate_registry
from elesim_protocol.messages import ProtocolError
from elesim_protocol.payloads import validate_routed_payload


def test_every_declared_peer_message_has_one_contract() -> None:
    validate_registry()
    for name, contract in DDS_CONTRACTS.items():
        assert contract.message_type == name


def test_passive_mapping_and_optional_stationary_gravity():
    from elesim_protocol import SERVICE_CALLS

    for method in ("start", "pause", "resume", "finish", "cancel", "export"):
        assert method + "_slam" in SERVICE_CALLS
        assert method + "_slam" in DDS_CONTRACTS["operator_intent"].notes
    for field in ("tracking_hz", "scan_points", "pair_skew_ms", "recorded_bytes", "accepted_loops"):
        assert field in DDS_CONTRACTS["operator_intent"].notes
    for term in ("lidar_inspection", "inspection_frames", "inspection_faces", "inspection_reason"):
        assert term in DDS_CONTRACTS["operator_intent"].notes
    assert "slam_gravity" in DDS_CONTRACTS["telemetry"].notes
    level = dict(seq=42, stamp=2., calibration_id="zed", up_optical=[0., -1., 0.])
    validate_routed_payload("telemetry", {"slam_gravity": level})
    for bad in [dict(seq=True), dict(stamp=0.), dict(up_optical=[0., 0., 0.]),
                dict(up_optical=[1., 0., float("nan")]), dict(yaw=1.), dict(calibration_id=None)]:
        with pytest.raises(ProtocolError):
            validate_routed_payload("telemetry", {"slam_gravity": dict(level, **bad)})


def test_planned_robot_path_is_a_capability_gated_motion_command():
    from elesim_protocol.payloads import ARM_PATH_CAPABILITY

    contract = DDS_CONTRACTS["motion_command"]
    assert ARM_PATH_CAPABILITY == "robot.arm_path.v1"
    assert ARM_PATH_CAPABILITY in contract.notes
    assert "reliable-control" in contract.qos
    assert "arm_path" in DDS_CONTRACTS["telemetry"].notes


def test_robot_presentation_extends_telemetry_without_a_new_wire_shape() -> None:
    contract = DDS_CONTRACTS["telemetry"]
    assert "sim" in contract.receiver_roles
    assert contract.qos == "reliable-control"
    assert validate_routed_payload("telemetry", {
        "q": [-0.1, 0.2, 0.3, -0.3], "q_source": "measured",
    }).raw["q_source"] == "measured"


def test_presentation_route_has_no_motion_authority_and_requires_exact_boot():
    contract = DDS_CONTRACTS["presentation_target"]
    assert contract.sender_roles == ("pilot",)
    assert contract.receiver_roles == ("sim",)
    assert validate_routed_payload("presentation_target", {"robot_id": "robot-a", "robot_boot_id": "boot-a"})
    for invalid in ({"robot_id": "robot-a"}, {"robot_id": "robot-a", "robot_boot_id": ""},
                    {"robot_id": "robot-a", "robot_boot_id": "boot-a", "q": [0] * 4}):
        with pytest.raises(ProtocolError):
            validate_routed_payload("presentation_target", invalid)


@pytest.mark.parametrize("message_type", ("release_target", "renew_target", "renew_simulation_session"))
def test_empty_authority_renewals_reject_accidental_fields(message_type: str) -> None:
    assert validate_routed_payload(message_type, {}) == {}
    with pytest.raises(ProtocolError, match=f"unknown {message_type} payload fields: unexpected"):
        validate_routed_payload(message_type, {"unexpected": True})


@pytest.mark.parametrize("kind,limit", [("ack", 512), ("error", 1024)])
def test_reason_length_boundary(kind, limit):
    payload = {"reply_to": "request-a", "reason": "x" * limit}
    assert validate_routed_payload(kind, payload) == payload
    with pytest.raises(ProtocolError, match=f"{kind} reason"):
        validate_routed_payload(kind, {**payload, "reason": "x" * (limit + 1)})


def test_ack_accepts_ok_and_error_requires_reply_id() -> None:
    assert validate_routed_payload("ack", {"ok": True, "reason": "ok"})["ok"] is True
    with pytest.raises(ProtocolError, match="error reply_to"):
        validate_routed_payload("error", {"reply_to": "", "reason": "bad"})


def test_manual_clearance_is_optional_operator_snapshot_diagnostics():
    assert 'manual_clearance' in DDS_CONTRACTS['operator_intent'].notes
    assert 'arm_command' in DDS_CONTRACTS['operator_intent'].notes
    for status in ({}, {'arm_command': {'fresh': False}}, {'manual_clearance': {'state': 'MARGIN', 'elapsed_ms': 1.0}},
                   {'planner_startup': {'stage': 'joint_warmup', 'elapsed_s': 2.0}}):
        result = {'arm_trajectory': status}
        assert validate_routed_payload('operator_result', {
            'request_id': 'manual', 'ok': True, 'result': result,
        })['result'] == result


def test_motor_limits_are_optional_and_complete():
    valid = dict.fromkeys("1234", 2500)
    validate_routed_payload("telemetry", {"motor_current_limits_ma": valid})
    for bad in ({}, {**valid,"5":1000}, {**valid,"2":0}, {**valid,"1":True}):
        with pytest.raises(ProtocolError):
            validate_routed_payload("telemetry", {"motor_current_limits_ma": bad})


def test_trajectory_failure_origin_only_on_failed_snapshot():
    from elesim_protocol import OperatorViewSnapshot
    assert 'arm_trajectory.failure_origin' in DDS_CONTRACTS['operator_intent'].notes
    def parse(origin, phase='failed'):
        trajectory = dict(phase=phase, failure_origin=origin)
        view = OperatorViewSnapshot(state={}, service={'arm_trajectory': trajectory})
        return OperatorViewSnapshot.from_payload(view.to_payload()).service['arm_trajectory']
    valid = dict(request_id='plan-2', failed_utc='2026-12-22T09:34:26Z')
    assert parse(valid)['failure_origin'] == valid
    with pytest.raises(ProtocolError, match='failure_origin'):
        parse(valid, 'ready')
    for invalid in (None, {}, dict(valid, extra=True), dict(valid, request_id=True),
                    dict(valid, request_id='a b'), dict(valid, request_id='a'*129),
                    dict(valid, failed_utc='2026-02-31T09:34:26Z'), dict(valid, failed_utc=1)):
        with pytest.raises(ProtocolError, match='failure_origin'):
            parse(invalid)


def test_grant_receipt_is_optional_boolean_not_a_lease_token():
    from elesim_protocol import OperatorViewSnapshot
    assert 'arm_command.lease_reply' in DDS_CONTRACTS['operator_intent'].notes
    def view(command):
        return OperatorViewSnapshot(state={}, service={
            'arm_trajectory': {'arm_command': command}}).to_payload()
    for command in ({}, {'lease_reply': True}, {'lease_reply': False}):
        assert OperatorViewSnapshot.from_payload(view(command)).to_payload() == view(command)
    for invalid in ('lease-id', 1, None, {}, []):
        with pytest.raises(ProtocolError, match='lease_reply'):
            OperatorViewSnapshot.from_payload(view({'lease_reply': invalid}))


def test_optional_gripper_estimate_uses_permille_and_preserves_zero():
    from elesim_protocol import OperatorViewSnapshot

    assert "arm_command.claw_load_permille" in DDS_CONTRACTS["operator_intent"].notes

    def view(value):
        return OperatorViewSnapshot(state={}, service={
            "arm_trajectory": {"arm_command": {"claw_load_permille": value}}}).to_payload()

    for load in (None, 0, 375, 1000):
        assert OperatorViewSnapshot.from_payload(view(load)).to_payload() == view(load)
    for load in (-1, 1001, 0.1, False, "0"):
        with pytest.raises(ProtocolError, match="claw_load_permille"):
            OperatorViewSnapshot.from_payload(view(load))
