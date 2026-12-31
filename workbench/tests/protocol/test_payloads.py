from __future__ import annotations

import math

import pytest

from elesim_protocol import (
    OPERATOR_VIEW_SCHEMA_VERSION,
    ProtocolError,
    STATE_VALUES,
    SERVICE_CALLS,
)
from elesim_protocol.payloads import (
    CloseSimulationSessionRequest,
    DiscoverRequest,
    MockObjectStatePayload,
    MotionCommandRequest,
    MotorTuningRequest,
    OpenSimulationSessionRequest,
    OperatorIntentRequest,
    OperatorViewSnapshot,
    SelectTargetRequest,
    SimulationCommandRequest,
    SimulationResultPayload,
    SimulationSessionGrantedPayload,
    SimulationSessionOpenedPayload,
    SimulationSessionRevokedPayload,
    SimulationStatusPayload,
    TelemetryPayload,
    TurnCredentials,
    WebRtcSignalPayload,
    validate_routed_payload,
)


def test_sim_stand_rms_requires_two_nonnegative_finite_speeds():
    raw = dict(timed_arm=dict(stand_rms_50ms=[.002, .02]))
    assert TelemetryPayload.from_payload(raw).raw == raw
    for invalid in ([.0], [False, .0], [-.001, .01], [.1, float("nan")]):
        with pytest.raises(ProtocolError, match="stand_rms_50ms"):
            TelemetryPayload.from_payload(dict(timed_arm=dict(stand_rms_50ms=invalid)))


def test_measured_go2_legs_are_an_optional_finite_twelve_vector():
    legs = [i / 10 for i in range(12)]
    assert TelemetryPayload.from_payload({'go2_leg_q': legs}).raw['go2_leg_q'] == legs
    for invalid in (legs[:-1], legs+[0.], legs[:-1]+[float('nan')], legs[:-1]+[True]):
        with pytest.raises(ProtocolError, match='go2_leg_q'):
            TelemetryPayload.from_payload({'go2_leg_q': invalid})


@pytest.mark.parametrize('reason', ['', 'touchdown timeout after 0.30s: FR', 'x'*512])
def test_optional_go2_controller_fault_survives_open_telemetry(reason):
    value = TelemetryPayload.from_payload({'go2_controller_fault':reason})
    assert value.raw['go2_controller_fault'] == reason


@pytest.mark.parametrize('reason', [None, [], 1, 'x'*513])
def test_go2_controller_fault_has_a_bounded_string_contract(reason):
    with pytest.raises(ProtocolError, match='go2_controller_fault'):
        TelemetryPayload.from_payload({'go2_controller_fault':reason})


@pytest.mark.parametrize('stage', ['unknown','stand','to_ready','ready_hold','walk','to_stand','fault'])
def test_locomotion_stage_survives_additive_v6_telemetry(stage):
    assert TelemetryPayload.from_payload({'go2_locomotion_stage':stage}).raw['go2_locomotion_stage']==stage


@pytest.mark.parametrize('stage', [None,[],1,'','x'*17,'standing'])
def test_locomotion_stage_rejects_invalid_completion_claims(stage):
    with pytest.raises(ProtocolError, match='go2_locomotion_stage'):
        TelemetryPayload.from_payload({'go2_locomotion_stage':stage})


def test_discovery_and_target_selection_are_typed() -> None:
    assert DiscoverRequest.from_payload({"role": "robot", "capability": "motion.arm"}).role == "robot"
    assert SelectTargetRequest.from_payload({"target_id": "robot-a"}).target_id == "robot-a"
    with pytest.raises(ProtocolError, match="unknown discover payload fields"):
        DiscoverRequest.from_payload({"role": "robot", "typo": True})


def test_manual_arm_is_a_standalone_reliable_goal():
    from elesim_protocol.dds_transport import _manual_arm_request

    goal = dict(command="target", source="manual_arm", q=[-.1, 0., 0., 0.])
    assert MotionCommandRequest.from_payload(goal).command == "target"
    assert _manual_arm_request(goal)
    for extra in ({"go2_vel": [0., 0., 0.]}, {"claw_closed": True}, {"command": "torque_on"}):
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload({**goal, **extra})


def test_motion_contract_rejects_legacy_u_and_invalid_numeric_values() -> None:
    parsed = MotionCommandRequest.from_payload(
        {"command": "target", "q": [-0.1, 0.0, 0.1, -0.1]}
    )
    assert parsed.command == "target"
    assert parsed.q == (-0.1, 0.0, 0.1, -0.1)

    with pytest.raises(ProtocolError, match="legacy u"):
        MotionCommandRequest.from_payload({"command": "target", "u": {"linear": 1}})
    with pytest.raises(ProtocolError, match="finite"):
        MotionCommandRequest.from_payload({"command": "target", "q": [math.nan, 0, 0, 0]})
    with pytest.raises(ProtocolError, match="four"):
        MotionCommandRequest.from_payload({"command": "target", "q": [0, 0, 0]})


def test_motor_fault_reboot_uses_existing_v6_motion_command_shape() -> None:
    command = MotionCommandRequest.from_payload({"command": "reboot_faulted_motor"})
    assert command.command == "reboot_faulted_motor"
    assert command.q is None
    assert command.go2_velocity is None


@pytest.mark.parametrize("changes", [
    {"goal_current_ma": 0},
    {"goal_current_ma": 5506},
    {"position": {"p": 0, "i": 16383, "d": 2}},
    {"position": {"p": 900, "i": 0, "d": 3}, "goal_current_ma": 3},
])
def test_motor_tuning_accepts_partial_update_with_complete_pid(changes):
    payload = {"command": "set_motor_tuning", "motor_id": 4, **changes}
    request = validate_routed_payload("motion_command", payload)
    tuning = MotorTuningRequest.from_payload(request.raw)
    assert tuning.motor_id == 4
    assert tuning.goal_current_ma == changes.get("goal_current_ma")
    gains = changes.get("position")
    assert tuning.position == ((gains["p"], gains["i"], gains["d"]) if gains else None)


@pytest.mark.parametrize("fields", [
    {}, {"motor_id": 1}, {"goal_current_ma": 300},
    *({"motor_id": bad, "goal_current_ma": 300} for bad in (0, 5, True, 1.0, "2")),
    *({"motor_id": 1, "goal_current_ma": bad} for bad in (-1, 1, 2, 5507, 3.0, True, "300", None)),
    *({"motor_id": 1, "position": bad} for bad in (
        None, [1, 2, 3], {"p": 5, "i": 0}, {"p": 5, "i": 0, "d": 0, "other": 0},
        {"p": 16384, "i": 0, "d": 0}, {"p": 5, "i": -1, "d": 0},
        {"p": 5, "i": 0, "d": False}, {"p": 5.0, "i": 0, "d": 0},
    )),
    {"motor_id": 2, "goal_current_ma": 300, "q": [0, 0, 0, 0]},
    {"motor_id": 2, "goal_current_ma": 300, "claw_closed": False},
    {"motor_id": 2, "goal_current_ma": 300, "velocity": {"p": 1, "i": 0}},
])
def test_motor_tuning_requires_standalone_bounded_update(fields):
    with pytest.raises(ProtocolError):
        validate_routed_payload("motion_command", {"command": "set_motor_tuning", **fields})


def test_linear_velocity_requires_a_bounded_arm_only_target() -> None:
    target = {"command": "target", "q": [-0.1, 0.0, 0.1, -0.1]}
    assert MotionCommandRequest.from_payload(target).linear_velocity_m_s is None
    for velocity in (-0.005, 0.0, 0.005):
        parsed = MotionCommandRequest.from_payload({**target, "linear_velocity_m_s": velocity})
        assert parsed.linear_velocity_m_s == velocity
    for invalid in (None, True, "0.002", math.nan, math.inf, -0.0051, 0.0051):
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload({**target, "linear_velocity_m_s": invalid})
    for other in ({"command": "torque_on"}, {"command": "target"}, {**target, "mock_hug": {}},
                  {**target, "timed_arm": {}}, {**target, "go2_vel": [0, 0, 0]},
                  {**target, "claw_closed": False}):
        with pytest.raises(ProtocolError, match="arm-only"):
            MotionCommandRequest.from_payload({**other, "linear_velocity_m_s": 0.001})


def test_telemetry_q_is_a_canonical_four_vector() -> None:
    assert TelemetryPayload.from_payload({"q": [-0.1, 0.0, 0.1, -0.1]}).q == (
        -0.1,
        0.0,
        0.1,
        -0.1,
    )
    with pytest.raises(ProtocolError, match="telemetry q"):
        TelemetryPayload.from_payload({"q": {"linear_m": -0.1}})


def test_operator_intent_requires_known_operation_and_request_id() -> None:
    guarded = OperatorIntentRequest.from_payload({
        "request_id": "sim-command", "operation": "service_call", "name": "torque_on",
        "kwargs": {"expected_sim": ["sim-a", "boot-a"]},
    })
    assert guarded.kwargs == {"expected_sim": ["sim-a", "boot-a"]}
    parsed = OperatorIntentRequest.from_payload(
        {"request_id": "request-a", "operation": "view_snapshot", "name": ""}
    )
    assert parsed.operation == "view_snapshot"
    assert parsed.request_id == "request-a"
    with pytest.raises(ProtocolError, match="operator request_id"):
        OperatorIntentRequest.from_payload({"operation": "view_snapshot"})
    with pytest.raises(ProtocolError, match="unsupported operator operation"):
        OperatorIntentRequest.from_payload(
            {"request_id": "request-a", "operation": "run_arbitrary_python"}
        )


def test_operator_state_surface_does_not_publish_arbitrary_attributes() -> None:
    assert "visual_target_scale" in STATE_VALUES
    assert "unpublished_internal_value" not in STATE_VALUES


def test_completed_scan_publication_is_an_optional_v1_operator_status_value():
    result = {'phase':'completed', 'scene_reference':'job/scene/scene.json',
        'scene_revision':'a'*64, 'sim_id':'sim-a', 'sim_boot_id':'boot-a',
        'geometry_preview':[
            {'id':'first','vertices':[[0,0,0],[1,0,0],[0,1,0]],'triangles':[[0,1,2]]},
            {'id':'second','points':[[0,0,1]]},
        ]}
    snapshot = OperatorViewSnapshot.from_payload({'schema_version':1, 'state':{},
        'service':{'object_scan':result}})
    assert snapshot.to_payload()['service']['object_scan'] == result


def test_operator_view_snapshot_has_an_explicit_versioned_shape() -> None:
    parsed = OperatorViewSnapshot.from_payload(
        {
            "schema_version": OPERATOR_VIEW_SCHEMA_VERSION,
            "state": {"pick_running": True},
            "service": {"has_client": True, "active_endpoint": "robot-a"},
        }
    )

    assert parsed.state == {"pick_running": True}
    assert parsed.service["active_endpoint"] == "robot-a"
    assert parsed.to_payload()["schema_version"] == OPERATOR_VIEW_SCHEMA_VERSION

    with pytest.raises(ProtocolError, match="unsupported operator view schema"):
        OperatorViewSnapshot.from_payload(
            {"schema_version": 999, "state": {}, "service": {}}
        )
    with pytest.raises(ProtocolError, match="unknown operator view snapshot"):
        OperatorViewSnapshot.from_payload(
            {
                "schema_version": OPERATOR_VIEW_SCHEMA_VERSION,
                "state": {},
                "service": {},
                "surprise": True,
            }
        )


def test_imu_model_command_has_versioned_bounded_payload() -> None:
    valid = {"command": "set_imu_model", "selection_id": "selection-a", "model": {
        "schema_version": 1, "id": "identity", "version": 1,
        "program": {"nodes": [
            {"op": "q", "index": index} for index in range(4)
        ], "outputs": [0, 1, 2, 3]},
    }}
    assert MotionCommandRequest.from_payload(valid).command == "set_imu_model"
    model = valid["model"]
    bad_program = {**model["program"], "outputs": [0, 1, 2, 4]}
    for change, reason in (
        ({"selection_id": ""}, "IMU model selection id"),
        ({"model": {**model, "schema_version": 2}}, "IMU model schema"),
        ({"model": {**model, "version": 0}}, "IMU model version"),
        ({"model": {**model, "program": bad_program}}, "output index"),
        ({"extra": True}, "unknown IMU model command"),
    ):
        with pytest.raises(ProtocolError, match=reason):
            MotionCommandRequest.from_payload({**valid, **change})


def test_operator_reads_use_the_view_snapshot_not_individual_remote_calls() -> None:
    for name in ("refresh_host_state", "current_host_state", "has_client",
                 "current_control_u", "control_mapping", "pick_e2e_running"):
        assert name not in SERVICE_CALLS
    for operation in ("snapshot", "service_get"):
        with pytest.raises(ProtocolError, match="unsupported operator operation"):
            OperatorIntentRequest.from_payload(
                {"request_id": "retired-read", "operation": operation}
            )


def test_simulation_session_open_and_close_contracts_are_bounded() -> None:
    opened = OpenSimulationSessionRequest.from_payload(
        {
            "schema_version": 1,
            "request_id": "open-1",
            "sim_id": "sim-a",
            "streams": ["observer", "hand_eye_preview"],
        }
    )
    assert opened.streams == ("observer", "hand_eye_preview")
    assert CloseSimulationSessionRequest.from_payload(
        {"schema_version": 1, "request_id": "close-1", "session_id": "session-a"}
    ).session_id == "session-a"

    with pytest.raises(ProtocolError, match="unsupported simulation stream"):
        OpenSimulationSessionRequest.from_payload(
            {
                "schema_version": 1,
                "request_id": "open-2",
                "sim_id": "sim-a",
                "streams": ["native_viewer"],
            }
        )


def _simulation_command(command, arguments):
    return SimulationCommandRequest.from_payload({
        "schema_version": 1, "request_id": f"request-{command}",
        "session_id": "session-a", "command": command, "arguments": arguments,
    })


@pytest.mark.parametrize(
    ("command", "arguments"),
    (
        ("orbit", {"dx": 0.1, "dy": -0.2}),
        ("pan", {"dx": -0.1, "dy": 0.2}),
        ("zoom", {"delta": 0.08}),
        ("reset_view", {}),
        ("pause", {}),
        ("resume", {}),
        ("step", {"count": 3}),
        ("reset", {}),
        ("set_speed", {"scale": 0.5}),
        ("set_debug_visible", {"visible": False}),
        (
            "spawn_mock_object",
            {"asset_id": "demo-box", "position": [0.5, 0.0, 0.4], "euler_deg": [0.0, 0.0, 0.0]},
        ),
        ("remove_mock_object", {}),
        ("detach_mock_object", {}),
        ("load_scene", {"manifest": "scan-1/scene.json", "expected_revision": "a" * 64}),
        ("clear_scene", {}),
    ),
)
def test_simulation_command_contract_accepts_the_public_command_surface(
    command: str,
    arguments: dict[str, object],
) -> None:
    parsed = _simulation_command(command, arguments)
    assert parsed.command == command
    assert parsed.arguments == arguments


@pytest.mark.parametrize("reference", ["/tmp/scene.json", "../scene.json", "x/../scene.json",
    "x//scene.json", "x\\scene.json", "x\nscene.json", "x.obj", "x" * 513 + ".json"])
def test_scene_command_rejects_paths_outside_the_sim_import_contract(reference):
    with pytest.raises(ProtocolError, match="scene manifest"):
        _simulation_command("load_scene", {"manifest": reference})


@pytest.mark.parametrize("extra, reason", [
    ({"expected_revision": "unknown"}, "expected scene revision"),
    ({"obj": "raw mesh data"}, "unknown load_scene arguments.*obj"),
])
def test_scene_command_rejects_invalid_revision_and_unknown_data(extra, reason):
    with pytest.raises(ProtocolError, match=reason):
        _simulation_command("load_scene", {"manifest": "scene.json", **extra})


@pytest.mark.parametrize(
    "arguments",
    [
        {"asset_id": "box", "position": [10.1, 0.0, 0.0], "euler_deg": [0.0, 0.0, 0.0]},
        {"asset_id": "box", "position": [0.0, 0.0, 0.0], "euler_deg": [0.0, 361.0, 0.0]},
    ],
)
def test_mock_spawn_pose_is_bounded_before_reaching_genesis(arguments) -> None:
    with pytest.raises(ProtocolError, match="within"):
        _simulation_command("spawn_mock_object", arguments)


@pytest.mark.parametrize("command, arguments, reason", [
    ("step", {"count": 121}, "step count"),
    ("set_speed", {"scale": 20.0}, "simulation speed scale"),
    ("orbit", {"dx": math.nan, "dy": 0.0}, "orbit dx"),
    ("pause", {"surprise": True}, "unknown pause arguments.*surprise"),
])
def test_simulation_command_contract_rejects_unsafe_or_unknown_arguments(command, arguments, reason):
    with pytest.raises(ProtocolError, match=reason):
        _simulation_command(command, arguments)


def test_webrtc_signal_is_tied_to_a_session_and_named_stream() -> None:
    parsed = WebRtcSignalPayload.from_payload(
        {
            "schema_version": 1,
            "session_id": "session-a",
            "stream": "observer",
            "signal": "offer",
            "sdp": "v=0\r\n",
            "type": "offer",
        }
    )
    assert parsed.stream == "observer"
    with pytest.raises(ProtocolError, match="signal and type"):
        WebRtcSignalPayload.from_payload(
            {
                "schema_version": 1,
                "session_id": "session-a",
                "stream": "observer",
                "signal": "offer",
                "sdp": "v=0\r\n",
                "type": "answer",
            }
        )


def test_session_and_status_payloads_round_trip_their_typed_shape() -> None:
    turn = TurnCredentials(
        urls=("turn:relay.example:3478?transport=udp",),
        username="1730000000:ui-a",
        credential="secret",
        expires_at=1730000000.0,
    )
    opened_raw = {
        "schema_version": 1,
        "request_id": "open-1",
        "session_id": "session-a",
        "sim_id": "sim-a",
        "streams": ["observer", "hand_eye_preview"],
        "turn": turn.to_payload(),
    }
    assert SimulationSessionOpenedPayload.from_payload(opened_raw).turn == turn
    granted_raw = dict(opened_raw)
    granted_raw["ui_id"] = "ui-a"
    assert SimulationSessionGrantedPayload.from_payload(granted_raw).ui_id == "ui-a"
    assert SimulationSessionRevokedPayload.from_payload(
        {
            "schema_version": 1,
            "session_id": "session-a",
            "sim_id": "sim-a",
            "reason": "closed",
        }
    ).reason == "closed"
    assert SimulationResultPayload.from_payload(
        {
            "schema_version": 1,
            "request_id": "command-1",
            "session_id": "session-a",
            "command": "pause",
            "ok": True,
            "reason": "",
        }
    ).ok is True
    status = SimulationStatusPayload.from_payload(
        {
            "schema_version": 1,
            "epoch": 2,
            "paused": True,
            "speed": 0.5,
            "debug_visible": False,
            "sim_time_s": 12.25,
        }
    )
    assert status.epoch == 2
    assert status.paused is True


def test_mock_object_status_is_bounded_and_round_trips() -> None:
    digest = "a" * 64
    mock_object = MockObjectStatePayload.from_payload(
        {
            "available_assets": ["demo-box"],
            "state": "spawned",
            "asset_id": "demo-box",
            "revision": 4,
            "sha256": digest,
            "position": [0.5, 0.0, 0.4],
            "euler_deg": [0.0, 0.0, 0.0],
            "silhouette_xz": [[-0.1, -0.1], [0.1, -0.1], [0.0, 0.1]],
            "solution_id": "",
            "attached": False,
            "reason": "",
        }
    )
    status = SimulationStatusPayload(
        epoch=1,
        paused=False,
        speed=1.0,
        debug_visible=True,
        sim_time_s=0.0,
        mock_object=mock_object,
    )
    assert SimulationStatusPayload.from_payload(status.to_payload()) == status

    bad = mock_object.to_payload()
    bad["asset_id"] = "../escape"
    with pytest.raises(ProtocolError, match="basename-like"):
        MockObjectStatePayload.from_payload(bad)


@pytest.mark.parametrize(
    "updates",
    [
        {"state": "empty", "asset_id": "box"},
        {"state": "spawned", "revision": 0},
        {"state": "executing", "solution_id": ""},
        {"state": "spawned", "attached": True},
    ],
)
def test_mock_object_state_rejects_inconsistent_lifecycle_fields(updates) -> None:
    payload = {
        "available_assets": ["box.obj"],
        "state": "spawned",
        "asset_id": "box",
        "revision": 1,
        "sha256": "a" * 64,
        "position": [0.0, 0.0, 0.0],
        "euler_deg": [0.0, 0.0, 0.0],
        "silhouette_xz": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        "solution_id": "",
        "attached": False,
        "reason": "",
    }
    payload.update(updates)

    with pytest.raises(ProtocolError, match="mock object|mock hug"):
        MockObjectStatePayload.from_payload(payload)


def test_mock_hug_execution_is_fenced_to_object_identity_and_final_q() -> None:
    digest = "b" * 64
    payload = {
        "command": "target",
        "q": [0.1, 0.2, 0.3, 0.4],
        "mock_hug": {
            "solution_id": "solution-1",
            "object_revision": 7,
            "object_sha256": digest,
            "final_q": [0.1, 0.2, 0.3, 0.4],
            "target_id": "sim-a",
            "target_boot_id": "boot-a",
            "target_lease_id": "lease-a",
        },
    }
    parsed = MotionCommandRequest.from_payload(payload)
    assert parsed.mock_hug is not None
    assert parsed.mock_hug.object_revision == 7
    assert parsed.mock_hug.target_boot_id == "boot-a"

    payload["q"] = [0.1, 0.2, 0.3, 0.35]
    waypoint = MotionCommandRequest.from_payload(payload)
    assert waypoint.q != waypoint.mock_hug.final_q

    del payload["mock_hug"]["target_lease_id"]
    with pytest.raises(ProtocolError, match="routing fence"):
        MotionCommandRequest.from_payload(payload)


def test_new_routed_payloads_are_validated_before_transport() -> None:
    with pytest.raises(ProtocolError, match="count"):
        validate_routed_payload(
            "simulation_command",
            {
                "schema_version": 1,
                "request_id": "step-1",
                "session_id": "session-a",
                "command": "step",
                "arguments": {"count": 0},
            },
        )


def test_measured_body_time_accepts_zero_at_simulation_start():
    packet = dict(go2_base_pos=[0, 0, .3], go2_base_timestamp_s=123., go2_base_sim_time_s=0.)
    assert TelemetryPayload.from_payload(packet).raw == packet


@pytest.mark.parametrize("value", [-.1, True, math.nan, math.inf])
def test_measured_body_time_must_be_finite_and_nonnegative(value):
    with pytest.raises(ProtocolError, match="go2_base_sim_time_s"):
        TelemetryPayload.from_payload(dict(
            go2_base_pos=[0, 0, .3], go2_base_timestamp_s=123., go2_base_sim_time_s=value,
        ))


@pytest.mark.parametrize("missing", [
    pytest.param(("go2_base_pos",), id="missing-position"),
    pytest.param(("go2_base_timestamp_s",), id="missing-timestamp"),
    pytest.param(("go2_base_pos", "go2_base_timestamp_s"), id="missing-both"),
])
def test_measured_body_time_requires_both_pose_and_timestamp(missing):
    packet = dict(go2_base_pos=[0, 0, .3], go2_base_timestamp_s=123., go2_base_sim_time_s=1.)
    for field in missing:
        del packet[field]
    with pytest.raises(ProtocolError, match="requires its measured base pose and timestamp"):
        TelemetryPayload.from_payload(packet)


@pytest.mark.parametrize("patch", [
    {"robot_id": ""}, {"robot_boot_id": None}, {"ttl_s": 0}, {"ttl_s": 2.01},
    {"ttl_s": True}, {"ttl_s": float("nan")}, {"position": [0., 0., 0.]},
])
def test_origin_request_requires_exact_identity_bounded_ttl_and_no_pose_override(patch):
    args = {"robot_id": "robot-a", "robot_boot_id": "boot-a", "ttl_s": 2.}
    assert _simulation_command("reset_mirror_origin", args).arguments == args
    with pytest.raises(ProtocolError):
        _simulation_command("reset_mirror_origin", {**args, **patch})


@pytest.mark.parametrize("fields", [{}, {"profile": "foo"}, {"profile": True},
                                    {"profile": "normal", "q": [0] * 4}])
def test_invalid_arm_profile(fields):
    with pytest.raises(ProtocolError):
        validate_routed_payload("motion_command", {"command": "set_arm_profile", **fields})


def test_robot_arm_profile_telemetry():
    for profile in ("normal", "compliant", "custom", "unknown"):
        validate_routed_payload("telemetry", {"arm_profile": profile})
    with pytest.raises(ProtocolError):
        validate_routed_payload("telemetry", {"arm_profile": True})


def test_robot_arm_stream_schema():
    meta = dict(id="run", index=1, count=2, period_us=10000)
    raw = dict(command="target", source="curobo", q=[-.12, 0, 0, 0], arm_stream=meta)
    assert MotionCommandRequest.from_payload(raw).raw == raw
    for fields in (dict(source="manual_arm"), dict(go2_vel=[0, 0, 0]), dict(command="torque_on")):
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload({**raw, **fields})
    for bad in (dict(index=True), dict(count=1), dict(period_us=9999), dict(id=1), dict(extra=0)):
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload({**raw, "arm_stream": {**meta, **bad}})


def test_robot_path_chunks_are_bounded_and_exclusive():
    from elesim_protocol.payloads import ARM_PATH_CHUNK_SIZE, validate_arm_path

    point = [-.1, 0., .1, -.1]
    assert ARM_PATH_CHUNK_SIZE == 128
    chunk = dict(id="run", op="chunk", offset=99872, count=100000, period_us=100000,
                 points=[point] * 128)
    raw = dict(command="target", source="curobo", arm_path=chunk)
    assert validate_arm_path(raw) == chunk
    parsed = validate_routed_payload("motion_command", raw)
    assert parsed.q is None and parsed.raw == raw
    for extra in (dict(command="torque_on"), dict(source="manual_arm"), dict(q=point),
                  dict(arm_stream={}), dict(timed_arm={}), dict(go2_vel=[0.]*3), dict(claw_closed=True)):
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload({**raw, **extra})
    for invalid in (dict(count=100001), dict(count=0), dict(offset=-1), dict(offset=99873),
                    dict(offset=True), dict(count=1.0), dict(period_us=9999), dict(period_us=100001),
                    dict(id=1), dict(id="x y"), dict(id=" x"), dict(id="x"*129), dict(extra=0),
                    dict(points=[]), dict(points=[point]*129, offset=0), dict(points=[point, point[:-1]]),
                    dict(points=[point, [True]*4]), dict(points=[[math.nan]*4]),
                    dict(points=[[10**400]*4]), dict(points=None)):
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload({**raw, "arm_path": {**chunk, **invalid}})
    for key in chunk:
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload({**raw, "arm_path": {k: v for k, v in chunk.items() if k != key}})


def test_robot_path_start_and_keepalive_cannot_supply_waypoints():
    point = [-.1, 0., .1, -.1]
    raw = dict(command="target", source="curobo")
    start = dict(id="run", op="start", start_q=point)
    keepalive = dict(id="run", op="keepalive")
    for op in (start, keepalive):
        assert MotionCommandRequest.from_payload({**raw, "arm_path": op}).raw["arm_path"] == op
    for bad in ({**start, "points": [point]}, {**start, "start_q": [math.inf]*4},
                dict(id="run", op="start"), dict(op="keepalive"), dict(id="run", op="resume"),
                {**keepalive, "start_q": point}, {**keepalive, "offset": 0}):
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload({**raw, "arm_path": bad})


def test_robot_path_progress_is_bounded_by_received_count():
    for state, consumed in (("loading", 0), ("ready", 0), ("running", 1), ("completed", 2), ("aborted", 1)):
        report = dict(id="run", state=state, received=2, consumed=consumed)
        assert validate_routed_payload("telemetry", {"arm_path": report}).raw["arm_path"] == report
    running = dict(id="run", state="running", received=2, consumed=1)
    for bad in (dict(received=0), dict(received=100001), dict(consumed=3), dict(consumed=False),
                dict(consumed=-1), dict(id=""), dict(id=123), dict(state="ready"), dict(state="loading"),
                dict(state="completed"), dict(state="unknown"), dict(extra=42)):
        with pytest.raises(ProtocolError):
            TelemetryPayload.from_payload({"arm_path": {**running, **bad}})
