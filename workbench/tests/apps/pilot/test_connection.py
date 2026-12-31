from __future__ import annotations

import threading
import pytest
from dataclasses import replace

from elesim_pilot.connection import PilotConnection
from elesim_protocol import (
    CAPABILITY_GO2_SIT,
    EndpointDescriptor,
    Envelope,
    SimMappingConfig,
    SimulationStatusPayload,
    make_envelope,
)


IDENTITY_MODEL = {
    "schema_version": 1, "id": "identity", "version": 1,
    "program": {"nodes": [
        {"op": "q", "index": index} for index in range(4)
    ], "outputs": [0, 1, 2, 3]},
}


class Endpoint:
    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, object]]] = []

    def send(self, message_type: str, **kwargs: object) -> Envelope:
        sent = make_envelope(
            message_type,
            "pilot-a",
            target_id=str(kwargs.get("target_id", "server")),
            payload=dict(kwargs.get("payload", {})),
            seq=len(self.sent) + 1,
            lease_id=str(kwargs.get("lease_id", "")),
            trace_context=dict(kwargs.get("trace_context") or {}),
        )
        self.sent.append((message_type, kwargs))
        return sent


class StateSink:
    def __init__(self) -> None:
        self.telemetry: list[dict[str, object]] = []
        self.acks: list[dict[str, object]] = []
        self.targets: list[str] = []
        self.connected: list[bool] = []
        self.errors: list[str] = []
        self.commanded: list[list[float]] = []

    def remember_trajectory_q(self, q):
        self.commanded.append(list(q))

    def accept_telemetry(self, payload: dict[str, object]) -> None:
        self.telemetry.append(payload)

    def accept_ack(self, payload: dict[str, object]) -> None:
        self.acks.append(payload)

    def target_changed(self, target_id: str) -> None:
        self.targets.append(target_id)

    def peer_connected(self, connected: bool) -> None:
        self.connected.append(connected)

    def accept_error(self, reason: str) -> None:
        self.errors.append(str(reason))


def envelope(message_type: str, payload: dict[str, object], **values: object) -> Envelope:
    base = Envelope(
        message_type=message_type,
        source_id="server",
        target_id="pilot-a",
        payload=payload,
        seq=1,
        timestamp=1.0,
        message_id="message-1",
    )
    return replace(base, **values)


def connection() -> tuple[PilotConnection, StateSink, Endpoint]:
    sink = StateSink()
    endpoint = Endpoint()
    value = PilotConnection(
        pilot_id="pilot-a",
        initial_target="robot-a",
        mapping=SimMappingConfig(),
        state_sink=sink,
    )
    return value, sink, endpoint


def test_close_does_not_report_disconnected_until_callback_thread_stops():
    value, sink, _ = connection()
    release = threading.Event()
    value.thread = threading.Thread(target=release.wait)
    value.thread.start()
    try:
        with pytest.raises(TimeoutError, match="connection has not stopped"):
            value.close(timeout_s=.001)
        assert value.thread.is_alive()
        assert sink.connected == []
    finally:
        release.set()
        value.close()
    assert not value.thread.is_alive()
    assert sink.connected == [False]


def test_sim_only_pilot_refuses_redirection_and_replacement_boot():
    from types import SimpleNamespace
    from elesim_pilot.main import _ControlFacade

    link = PilotConnection(pilot_id="pilot-a", initial_target="sim-a", sim_only=True,
                           mapping=SimMappingConfig(), state_sink=StateSink())
    endpoint = Endpoint()
    sim = EndpointDescriptor("sim-a", "sim", instance_id="first").to_dict()
    def discover(*peers):
        link.handle_envelope(endpoint, envelope("endpoint_list", {"endpoints": list(peers)}))

    discover(dict(sim, endpoint_id="sim-b"))
    assert not endpoint.sent
    discover(sim)
    assert endpoint.sent[-1][0] == "select_target"
    facade = SimpleNamespace(_connection=link)
    expected = ["sim-a", "first"]
    with pytest.raises(RuntimeError):
        _ControlFacade.require_sim_route(facade, expected)
    link.handle_envelope(endpoint, envelope("target_selected", {"target_id": "sim-a", "lease_id": "lease"},
                                          source_id="sim-a", source_boot_id="first", lease_id="lease"))
    _ControlFacade.require_sim_route(facade, expected)
    with pytest.raises(RuntimeError):
        _ControlFacade.require_sim_route(facade, ["sim-a", "second"])
    discover(dict(sim, instance_id="second"))
    assert not link.motion_targets
    with pytest.raises(RuntimeError):
        _ControlFacade.require_sim_route(facade, expected)
    discover(sim, EndpointDescriptor("robot-a", "robot", instance_id="third").to_dict())
    assert not link.motion_targets
    assert link.desired_target == "sim-a"
    with pytest.raises(ValueError):
        link.select_target("robot-a")


def test_robot_discovery_stays_selected_after_loss_and_never_falls_back_to_sim():
    value, sink, endpoint = connection()
    sim = EndpointDescriptor("sim-a", "sim").to_dict()
    robot = EndpointDescriptor("robot-a", "robot", instance_id="boot-a").to_dict()
    value.handle_envelope(endpoint, envelope("endpoint_list", {"endpoints": [sim]}))
    assert [peer["endpoint_id"] for peer in value.motion_targets] == ["sim-a"]
    value.handle_envelope(endpoint, envelope("endpoint_list", {"endpoints": [sim, robot]}))
    assert [peer["endpoint_id"] for peer in value.motion_targets] == ["robot-a"]
    value.handle_envelope(endpoint, envelope("endpoint_list", {"endpoints": [sim]}))
    assert value.desired_target == "robot-a"
    assert [peer["endpoint_id"] for peer in value.motion_targets] == ["robot-a"]
    with pytest.raises(ValueError, match="Robot endpoints"):
        value.select_target("sim-a")


@pytest.mark.parametrize("supports_sit", (False, True))
def test_sit_is_capability_gated_and_supersedes_queued_velocity(supports_sit: bool):
    value, sink, endpoint = connection()
    capabilities = (CAPABILITY_GO2_SIT,) if supports_sit else ()
    value.active_target = "robot-a"
    value.lease_id = "lease-a"
    descriptor = EndpointDescriptor("robot-a", "robot", capabilities).to_dict()
    value.handle_envelope(endpoint, envelope("endpoint_list", {"endpoints": [descriptor]}))
    value.submit({"t": "target", "go2_vel": [0.0, 0.0, 0.0]})
    value.submit({"t": "target", "go2_sport_pose": "sit_down"}, force=True)

    value.drain_outbox(endpoint, now=1.0)
    value.flush_target(endpoint, now=2.0)

    payloads = [message["payload"] for _, message in endpoint.sent]
    if supports_sit:
        assert payloads == [{"command": "target", "go2_sport_pose": "sit_down"}]
        assert sink.errors == []
    else:
        assert payloads == [{"command": "target", "go2_vel": [0.0, 0.0, 0.0]}]
        assert sink.errors == ["go2_sit_unsupported_by_target"]


def test_presentation_route_is_sent_only_to_sims_advertising_new_contract():
    from elesim_protocol import CAPABILITY_PRESENTATION_TARGET, CAPABILITY_ROBOT_STATE_MIRROR

    value, sink, endpoint = connection()
    robot = EndpointDescriptor("robot-a", "robot", instance_id="boot-a").to_dict()
    old = EndpointDescriptor("sim-old", "sim", (CAPABILITY_ROBOT_STATE_MIRROR,)).to_dict()
    new = EndpointDescriptor("sim-new", "sim", (CAPABILITY_ROBOT_STATE_MIRROR, CAPABILITY_PRESENTATION_TARGET)).to_dict()
    value.handle_envelope(endpoint, envelope("endpoint_list", {"endpoints": [robot, old, new]}))
    routes = [entry for entry in endpoint.sent if entry[0] == "presentation_target"]
    assert routes == [("presentation_target", {"target_id": "sim-new", "payload": {
        "robot_id": "robot-a", "robot_boot_id": "boot-a",
    }})]


@pytest.mark.parametrize("command", ["torque_off", "estop"])
def test_stop_commands_remain_deliverable_while_control_target_changes(command):
    value, sink, endpoint = connection()
    value.active_target, value.lease_id = "sim-a", "old-lease"
    value.desired_target = "robot-a"
    value._send_motion(endpoint, {"command": command}, allow_without_lease=command == "estop")
    assert endpoint.sent[-1][1]["target_id"] == "sim-a"
    assert endpoint.sent[-1][1]["payload"]["command"] == command


def test_reader_diagnostics_require_selected_target_and_recent_telemetry(monkeypatch):
    import elesim_pilot.connection as module
    now = [10.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    value, sink, endpoint = connection()
    value.active_target = "robot-a"
    reader = {"schema_version": 1, "connected": True, "sensors": {}}
    value.handle_envelope(endpoint, envelope("telemetry", {"imu_reader": reader}, source_id="robot-b"))
    assert value.imu_model_status()["reader"] == {}
    value.handle_envelope(endpoint, envelope("telemetry", {"imu_reader": reader}, source_id="robot-a"))
    assert value.imu_model_status()["reader"] == reader
    now[0] += 1.1
    assert value.imu_model_status()["reader"] == {}


def test_trajectory_send_is_fenced_at_send_and_never_queued():
    value, sink, endpoint = connection()
    value.active_target, value.lease_id = "robot-a", "lease-a"
    value.endpoints = [{"endpoint_id": "robot-a", "instance_id": "boot-a", "role": "robot"}]
    value._known_robots["robot-a"] = value.endpoints[0]
    value._active_endpoint = endpoint
    value._connection_thread_ident = threading.get_ident()
    route = ("robot-a", "boot-a", "lease-a")
    value.send_trajectory_q([-.1, 0., 0., 0.], route)
    assert endpoint.sent[-1][1]["lease_id"] == "lease-a"
    assert endpoint.sent[-1][1]["payload"] == {
        "command": "target", "source": "curobo", "q": [-.1, 0., 0., 0.]}
    value.lease_id = "new"
    with pytest.raises(RuntimeError, match="route fence"):
        value.send_trajectory_q([-.1, 0., 0., 0.], route)
    value.release_trajectory_route(route)
    assert len(endpoint.sent) == 1


def test_measurement_freshness_requires_advancing_measured_sample_not_ack(monkeypatch):
    value, sink, endpoint = connection()
    value.active_target = "robot-a"
    stamp = [1.]
    monkeypatch.setattr("elesim_pilot.connection.time.monotonic", lambda: stamp[0])
    payload = {"q": [-.1, 0., 0., 0.], "q_source": "measured", "measurement_monotonic_s": 20.}
    def deliver(body):
        value.handle_envelope(endpoint, envelope("telemetry", body, source_id="robot-a"))
    deliver(payload)
    assert value.telemetry_received_at == 1.
    stamp[0] = 2.
    deliver(payload)  # Repeated cached hardware snapshot is not a fresh measurement.
    value.handle_envelope(endpoint, envelope("ack", {"ok": True}))
    assert value.telemetry_received_at == 1.
    assert value.measured_arm_velocity is None
    moved = {**payload, "measurement_monotonic_s": 20.1, "q": [-.1, .05, 0., 0.]}
    deliver(moved)
    deliver(moved)
    assert value.measured_arm_velocity == pytest.approx([0., .5, 0., 0.])
    assert value.telemetry_received_at == 2.
    deliver({**payload, "q_source": "commanded"})
    assert value.telemetry_received_at is None
    assert value.measured_arm_velocity is None


def test_motion_interlock_drops_pending_target_but_preserves_torque_off():
    value, sink, endpoint = connection()
    value.active_target, value.lease_id = "robot-a", "lease-a"
    value._known_robots["robot-a"] = {"endpoint_id": "robot-a", "role": "robot"}
    value.submit({"t": "target", "q": [-.1, 0., 0., 0.]})
    value.submit({"t": "torque_off"}, force=True)
    value.clear_pending_motion()
    value.drain_outbox(endpoint, now=1.)
    assert len(endpoint.sent) == 1
    assert endpoint.sent[0][1]["payload"]["command"] == "torque_off"
    value.motion_guard = lambda payload: payload["command"] == "torque_off"
    value.submit({"t": "target", "q": [-.1, 0., 0., 0.]}, force=True)
    value.drain_outbox(endpoint, now=2.)
    assert len(endpoint.sent) == 1
    assert not sink.errors


def test_pilot_discovers_and_reselects_after_target_loss() -> None:
    value, sink, endpoint = connection()
    value.handle_envelope(
        endpoint,
        envelope(
            "endpoint_list",
            {
                "endpoints": [
                    EndpointDescriptor(
                        "robot-a", "robot", ("motion.arm",), instance_id="robot-instance"
                    ).to_dict()
                ]
            },
        ),
    )
    assert endpoint.sent[-1] == ("select_target", {"payload": {"target_id": "robot-a"}})

    value.handle_envelope(
        endpoint,
        envelope("target_selected", {"target_id": "robot-a", "lease_id": "lease-a"}),
    )
    value.handle_envelope(endpoint, envelope("target_lost", {"target_id": "robot-a"}))

    assert sink.targets[-2:] == ["robot-a", ""]
    assert endpoint.sent[-1] == ("discover", {"payload": {}})
    value.handle_envelope(
        endpoint,
        envelope("endpoint_list", {"endpoints": value.endpoints}),
    )
    assert endpoint.sent[-1] == ("select_target", {"payload": {"target_id": "robot-a"}})
    value.handle_envelope(
        endpoint,
        envelope("target_selected", {"target_id": "robot-a", "lease_id": "lease-b"}),
    )
    assert value.active_target == "robot-a"
    assert value.lease_id == "lease-b"


@pytest.mark.parametrize(("kind", "reason"), [
    ("target_lost", "target_peer_lost"),
    ("target_released", "lease_expired"),
    ("target_released", "peer_closed"),
])
def test_voluntary_release_does_not_hide_subsequent_loss(capsys, kind, reason):
    value, sink, endpoint = connection()
    for event, cause, lease in (("target_released", "released", "lease-a"), (kind, reason, "lease-b")):
        value.handle_envelope(
            endpoint, envelope("target_selected", {"target_id": "robot-a", "lease_id": lease},
                               source_id="robot-a", lease_id=lease),
        )
        value.handle_envelope(
            endpoint, envelope(event, {"target_id": "robot-a", "reason": cause},
                               source_id="robot-a", lease_id=lease),
        )
        assert value.active_target == value.lease_id == ""
        assert endpoint.sent[-1] == ("discover", {"payload": {}})
    output = capsys.readouterr().out
    assert "event=target state=released source=pilot-a target=robot-a reason=released" in output
    assert f"event=target state=lost source=pilot-a target=robot-a reason={reason}" in output
    assert "lease-a" not in output and "lease-b" not in output
    assert sink.targets == ["robot-a", "", "robot-a", ""]


def test_queued_old_lease_loss_does_not_clear_new_grant() -> None:
    value, sink, endpoint = connection()
    value.handle_envelope(
        endpoint,
        envelope("target_selected", {"target_id": "robot-a", "lease_id": "new-lease"}),
    )
    for kind in ("target_lost", "target_released"):
        value.handle_envelope(
            endpoint,
            envelope(kind, {"target_id": "robot-a", "reason": "expired"},
                     source_id="robot-a", lease_id="old-lease"),
        )
    assert value.active_target == "robot-a"
    assert value.lease_id == "new-lease"
    assert sink.targets == ["robot-a"]
    assert endpoint.sent == []


def test_target_selection_retries_only_after_discovery_interval() -> None:
    value, _sink, endpoint = connection()
    value.endpoints = [
        EndpointDescriptor(
            "robot-a", "robot", ("motion.arm",), instance_id="robot-instance"
        ).to_dict()
    ]

    value._request_desired_target(endpoint, now=10.0)
    value._request_desired_target(endpoint, now=10.9)
    assert [message for message, _kwargs in endpoint.sent] == ["select_target"]

    value._request_desired_target(endpoint, now=11.0)
    assert [message for message, _kwargs in endpoint.sent] == [
        "select_target",
        "select_target",
    ]


def test_telemetry_and_ack_are_delivered_over_the_peer_connection() -> None:
    value, sink, endpoint = connection()
    value.handle_envelope(
        endpoint,
        envelope("telemetry", {"q": [-0.1, 0.2, 0.3, -0.4], "q_source": "measured"}),
    )
    value.handle_envelope(endpoint, envelope("ack", {"ok": False, "reason": "limit"}))

    assert sink.telemetry == [{"q": [-0.1, 0.2, 0.3, -0.4], "q_source": "measured"}]
    assert sink.acks == [{"ok": False, "reason": "limit"}]


def test_imu_model_selection_retries_until_exact_robot_telemetry_confirms() -> None:
    value, _sink, endpoint = connection()
    value.endpoints = [EndpointDescriptor("robot-a", "robot", ("motion.arm",)).to_dict()]
    value.active_target = "robot-a"
    value.lease_id = "lease-a"
    model = IDENTITY_MODEL
    assert value.select_imu_model(model)["active"] is False

    value.flush_imu_model(endpoint, now=10.0)
    assert len(endpoint.sent) == 1
    sent = endpoint.sent[-1][1]["payload"]
    assert sent["model"] == model
    token = sent["selection_id"]
    def confirm(source="robot-a", lease="lease-a", selection=token, version=1):
        value.handle_envelope(endpoint, envelope("telemetry", {
            "imu_model": {"id": "identity", "version": version},
            "imu_model_selection_id": selection,
        }, source_id=source, lease_id=lease))

    for mismatch in (dict(selection="old-token"), dict(lease="old-lease"),
                     dict(source="robot-b"), dict(version=2)):
        confirm(**mismatch)
        assert value.imu_model_status()["active"] is False, mismatch
    value.flush_imu_model(endpoint, now=11.0)
    assert len(endpoint.sent) == 2
    assert endpoint.sent[-1][1]["payload"]["selection_id"] == token
    confirm()
    assert value.imu_model_status()["active"] is True
    value.flush_imu_model(endpoint, now=12.0)
    assert len(endpoint.sent) == 2


def test_imu_model_selection_stale_ack_retries_but_hardware_rejection_stops() -> None:
    value, _sink, endpoint = connection()
    value.endpoints = [EndpointDescriptor("robot-a", "robot", ("motion.arm",)).to_dict()]
    value.active_target = "robot-a"
    value.lease_id = "lease-a"
    value.select_imu_model(IDENTITY_MODEL)
    value.flush_imu_model(endpoint, now=10.0)
    value.handle_envelope(endpoint, envelope("ack", {
        "reply_to": value._imu_model_message_id, "ok": False, "reason": "stale_sequence",
    }, source_id="robot-a", lease_id="lease-a"))
    value.flush_imu_model(endpoint, now=11.0)
    assert len(endpoint.sent) == 2
    value.handle_envelope(endpoint, envelope("ack", {
        "reply_to": value._imu_model_message_id, "ok": False, "reason": "native_arm_unavailable",
    }, source_id="robot-a", lease_id="lease-a"))
    value.flush_imu_model(endpoint, now=12.0)
    assert len(endpoint.sent) == 2
    assert value.imu_model_status()["error"] == "native_arm_unavailable"


def test_simulation_status_is_typed_and_delivered_only_from_the_active_target() -> None:
    value, _sink, endpoint = connection()
    value.active_target = "sim-a"
    received: list[SimulationStatusPayload] = []
    value.simulation_status_handler = received.append
    status = SimulationStatusPayload(
        epoch=2,
        paused=True,
        speed=0.5,
        debug_visible=False,
        sim_time_s=3.0,
    )
    payload = status.to_payload()

    value.handle_envelope(
        endpoint,
        envelope("simulation_status", payload, source_id="sim-b"),
    )
    assert received == []
    value.handle_envelope(
        endpoint,
        envelope("simulation_status", payload, source_id="sim-a"),
    )

    assert received == [status]


@pytest.mark.parametrize('failure', [ValueError, RuntimeError, OSError])
def test_invalid_target_stream_configuration_does_not_escape_connection_thread(failure) -> None:
    value, sink, endpoint = connection()
    value.desired_target = "sim-a"
    value.endpoints = [
        EndpointDescriptor(
            "sim-a", "sim", ("motion.arm",), instance_id="sim-instance"
        ).to_dict()
    ]

    def reject_descriptor(_descriptor: dict[str, object]) -> None:
        raise failure("preview publisher rejected by middleware")

    value.on_target_selected = reject_descriptor
    value.handle_envelope(
        endpoint,
        envelope("target_selected", {"target_id": "sim-a", "lease_id": "lease-a"}),
    )

    assert value.active_target == "sim-a"
    assert sink.targets == ["sim-a"]
    assert sink.errors == [
        "target stream configuration failed: preview publisher rejected by middleware"
    ]
    value.handle_envelope(endpoint,envelope('telemetry',{'go2_vel':[.8,0.,0.]},
        source_id='sim-a',lease_id='lease-a'))
    assert sink.telemetry[-1]['go2_vel'] == [.8,0.,0.]
    value.submit({'t':'target','source':'target','go2_vel':[.8,0.,0.]})
    value.drain_outbox(endpoint,now=10.)
    value.flush_target(endpoint,now=10.1)
    assert endpoint.sent[-1][0] == 'motion_command'
    assert endpoint.sent[-1][1]['lease_id'] == 'lease-a'


def test_target_submission_is_canonical_and_latest_rate_limited_value_is_retained() -> None:
    value, _sink, endpoint = connection()
    value.active_target = "robot-a"
    value._known_robots["robot-a"] = {"endpoint_id": "robot-a", "role": "robot"}
    value.lease_id = "lease-a"

    value.submit({"t": "target", "source": "slider", "q": [-0.1, 0.0, 0.1, -0.1]})
    value.submit({"t": "target", "source": "slider", "q": [-0.2, 0.1, 0.2, -0.2]})
    value.drain_outbox(endpoint, now=10.0)

    assert endpoint.sent == []
    value.flush_target(endpoint, now=10.1)
    (message_type, kwargs), = endpoint.sent
    assert message_type == "motion_command"
    assert kwargs["target_id"] == "robot-a"
    assert kwargs["lease_id"] == "lease-a"
    assert kwargs["payload"] == {
        "command": "target",
        "source": "slider",
        "q": [-0.2, 0.1, 0.2, -0.2],
    }

    # A real second transmission is necessary to exercise the rate limit.
    assert value.send_period_s > 0
    later = [-0.05, 0.0, 0.1, 0.1]
    value.submit({"t": "target", "source": "slider", "q": later})
    value.drain_outbox(endpoint, now=10.1)
    value.flush_target(endpoint, now=10.1 + value.send_period_s / 2)
    assert len(endpoint.sent) == 1
    value.flush_target(endpoint, now=10.1 + 1.1 * value.send_period_s)
    assert len(endpoint.sent) == 2
    assert endpoint.sent[1][1]["payload"]["q"] == later


def test_sim_reset_overtakes_and_discards_queued_motion_targets() -> None:
    value, sink, endpoint = connection()
    value.active_target = "sim-a"
    value.desired_target = "sim-a"
    value.endpoints = [{"endpoint_id": "sim-a", "role": "sim"}]
    value.lease_id = "lease-a"

    # One latest-only velocity is already pending and another forced target is
    # still in the queue when respawn arrives from the operator callback.
    value.submit({"t": "target", "go2_vel": [0.4, 0.0, 0.0]})
    value.drain_outbox(endpoint, now=1.0)
    value.submit({"t": "target", "q": [-0.1, 0.0, 0.1, 0.0]}, force=True)
    value._connection_thread_ident = threading.get_ident()
    value._active_endpoint = endpoint

    value.submit({"t": "sim_reset"}, force=True)
    value.drain_outbox(endpoint, now=2.0)
    value.flush_target(endpoint, now=2.0)

    assert [entry[1]["payload"] for entry in endpoint.sent] == [
        {"command": "sim_reset"}
    ]
    assert sink.errors == []


def test_queued_sim_reset_is_sent_before_later_motion() -> None:
    value, _sink, endpoint = connection()
    value.active_target = "sim-a"
    value.desired_target = "sim-a"
    value.endpoints = [{"endpoint_id": "sim-a", "role": "sim"}]
    value.lease_id = "lease-a"

    value.submit({"t": "target", "go2_vel": [0.4, 0.0, 0.0]})
    value.submit({"t": "sim_reset"}, force=True)
    value.submit({"t": "target", "go2_vel": [0.1, 0.0, 0.0]}, force=True)
    value.drain_outbox(endpoint, now=1.0)

    assert [entry[1]["payload"] for entry in endpoint.sent] == [
        {"command": "sim_reset"},
        {"command": "target", "go2_vel": [0.1, 0.0, 0.0]},
    ]


def test_estop_bypasses_lease_but_requires_a_known_target() -> None:
    value, sink, endpoint = connection()
    value.submit({"t": "estop"}, force=True)
    value.drain_outbox(endpoint, now=0.0)
    assert endpoint.sent == []
    assert sink.errors == ["no_active_target"]

    value.active_target = "robot-a"
    value.submit({"t": "estop"}, force=True)
    value.drain_outbox(endpoint, now=1.0)

    assert endpoint.sent[-1] == (
        "motion_command",
        {"target_id": "robot-a", "payload": {"command": "estop"}, "lease_id": ""},
    )


def test_queued_mock_hug_cannot_be_retargeted_after_submission() -> None:
    value, sink, endpoint = connection()
    value.active_target = "sim-a"
    value.desired_target = "sim-a"
    value.lease_id = "lease-b"
    value.endpoints = [
        {
            "endpoint_id": "sim-a",
            "role": "sim",
            "instance_id": "boot-a",
            "capabilities": ["simulation.mock_hug.v1"],
        }
    ]
    value.submit(
        {
            "t": "target",
            "q": [-0.1, 0.0, 0.2, 0.2],
            "mock_hug": {
                "solution_id": "hug-1",
                "object_revision": 1,
                "object_sha256": "a" * 64,
                "final_q": [-0.1, 0.0, 0.2, 0.2],
                "target_id": "sim-a",
                "target_boot_id": "boot-a",
                "target_lease_id": "lease-a",
            },
        },
        force=True,
    )

    value.drain_outbox(endpoint, now=1.0)

    assert endpoint.sent == []
    assert sink.errors[-1] == "mock_hug_route_fence_changed"


def test_invalid_operator_result_does_not_escape_the_connection_thread() -> None:
    value, sink, endpoint = connection()
    value.operator_handler = lambda _payload: {
        "request_id": "request-bad",
        "ok": True,
        "result": {"rx_age_s": float("inf")},
    }

    value.handle_envelope(
        endpoint,
        envelope(
            "operator_intent",
            {
                "request_id": "request-bad",
                "operation": "view_snapshot",
                "name": "",
                "args": [],
                "kwargs": {},
            },
            source_id="ui-a",
        ),
    )

    message_type, kwargs = endpoint.sent[-1]
    assert message_type == "operator_result"
    assert kwargs["payload"]["request_id"] == "request-bad"
    assert kwargs["payload"]["ok"] is False
    assert "non-finite" in kwargs["payload"]["error"]
    assert sink.errors


def test_pilot_advertises_both_stereo_rgbd_broker_streams() -> None:
    captured = {}
    value = PilotConnection(
        pilot_id="pilot-a",
        initial_target="robot-a",
        mapping=SimMappingConfig(),
        state_sink=StateSink(),
        rgbd_topic="/elesim/pilot-a/rgbd/frame",
        rgbd_right_topic="/elesim/pilot-a/rgbd/right",
    )

    class StopAfterStartupEndpoint:
        registered = False

        def __init__(self, descriptor, **_kwargs):
            captured["descriptor"] = descriptor
            self.identity = type("Identity", (), {"boot_id": "pilot-boot"})()

        def heartbeat(self):
            pass

        def receive(self, *, timeout_ms):
            del timeout_ms
            value.stop_event.set()
            return ()

        def close(self):
            pass

    value.endpoint_factory = StopAfterStartupEndpoint
    value._run()

    streams = captured["descriptor"].streams
    assert streams["rgbd"].endpoint == "/elesim/pilot-a/rgbd/frame"
    assert streams["rgbd_right"].endpoint == "/elesim/pilot-a/rgbd/right"
    assert streams["rgbd_right"].format == "encoded-rgbd-v1"


def test_base_only_samples_do_not_erase_joint_freshness(monkeypatch):
    value,sink,endpoint=connection()
    value.active_target='sim-a';value.endpoints=[dict(endpoint_id='sim-a',role='sim',instance_id='boot')]
    monkeypatch.setattr('elesim_pilot.connection.time.monotonic',lambda:10.)
    value.handle_envelope(endpoint,envelope('telemetry',dict(q=[0,0,0,0],q_source='simulated',
        measurement_monotonic_s=5.,measurement_time_s=100.),source_id='sim-a'))
    stamp=value.telemetry_received_at
    monkeypatch.setattr('elesim_pilot.connection.time.monotonic',lambda:11.)
    value.handle_envelope(endpoint,envelope('telemetry',dict(go2_base_pos=[0,0,.32],
        go2_base_rpy=[0,0,0],go2_base_timestamp_s=100.),source_id='sim-a'))
    assert value.telemetry_received_at==stamp==10.
    assert value.trajectory_telemetry['q_source']=='simulated'


def test_checked_manual_arm_is_fenced_to_boot_and_lease_before_immediate_send():
    c, sink, endpoint = connection()
    c.active_target, c.lease_id = 'robot-a', 'lease1'
    c.endpoints = [dict(endpoint_id='robot-a', role='robot', instance_id='boot1')]
    c._known_robots['robot-a'] = c.endpoints[0]
    c._active_endpoint = endpoint
    c._connection_thread_ident = threading.get_ident()
    route = c.motion_route()
    payload = dict(command='target', source='slider', q=[-.1, 0., 0., 0.])
    c.endpoints[0]['instance_id'] = 'boot2'
    with pytest.raises(RuntimeError, match='route'):
        c.send_manual_arm(payload, route)
    c.endpoints[0]['instance_id'] = 'boot1'
    c.lease_id = 'lease2'
    with pytest.raises(RuntimeError, match='route'):
        c.send_manual_arm(payload, route)
    assert not endpoint.sent
    route = c.motion_route()
    c.submit({'t': 'torque_off'}, force=True)
    with pytest.raises(RuntimeError, match='pending'):
        c.send_manual_arm(payload, route)
    c.drain_outbox(endpoint, now=1.)
    assert endpoint.sent[-1][1]['payload'] == {'command': 'torque_off'}
    c.motion_guard = lambda payload: False
    with pytest.raises(RuntimeError, match='owner'):
        c.send_manual_arm(payload, route)
    assert not sink.commanded
    c.motion_guard = None
    c.send_manual_arm(payload, route)
    assert endpoint.sent[-1][1]['payload'] == payload
    assert sink.commanded == [payload['q']]


def test_arm_status_matches_last_send_boot_lease_and_fresh_feedback():
    value, _, endpoint = connection()
    value.endpoints = [{"endpoint_id":"robot-a", "role":"robot", "instance_id":"boot-a"}]
    value._known_robots["robot-a"] = value.endpoints[0]
    value.active_target, value.lease_id = "robot-a", "private"
    route = dict(source_id="robot-a", source_boot_id="boot-a", lease_id="private")
    value._handle_envelope(endpoint, envelope("telemetry", dict(
        device="arm", q=[0]*4, measurement_monotonic_s=1., q_source="measured",
        torque_enabled=False, lease_active=True), **route))
    value._send_motion(endpoint, {"command":"target", "q":[0., 1., 2., 3.]})
    report = value.arm_command_status()
    assert report["owner"] == "pilot-a" and report["torque"] is False and "private" not in repr(report)
    ack = envelope("ack", {"reply_to":report["sent"]["id"], "ok":True}, **route)
    for wrong in [replace(ack, source_boot_id="old"), replace(ack,lease_id="old"),
                  replace(ack,payload={"reply_to":"other","ok":True})]:
        value._handle_envelope(endpoint, wrong)
        assert value.arm_command_status()["sent"]["robot"] == "unconfirmed"
    value._handle_envelope(endpoint, ack)
    assert value.arm_command_status()["sent"]["robot"] == "accepted"
    value.telemetry_received_at -= 1
    assert "measured" not in value.arm_command_status()
    value.lease_id = "new"
    assert value.arm_command_status() == {"fresh":False, "target":"robot-a", "discovered":True,
                                          "lease_reply": False}
    value.endpoints = []
    assert value.arm_command_status() == {"fresh":False, "target":"robot-a", "discovered":False}


@pytest.mark.parametrize("wrong", [{"source_boot_id": "old"}, {"lease_id": "old"}])
def test_robot_stale_frame_cannot_overwrite_current_pose_or_velocity(wrong):
    value, sink, endpoint = connection()
    value.endpoints = [dict(endpoint_id="robot-a", role="robot", instance_id="boot-a")]
    value._known_robots["robot-a"] = value.endpoints[0]
    value.active_target, value.lease_id = "robot-a", "private"
    route = dict(source_id="robot-a", source_boot_id="boot-a", lease_id="private")
    data = dict(device="arm", q=[0]*4, measurement_monotonic_s=1., q_source="measured")
    value._handle_envelope(endpoint, envelope("telemetry", data, **route))
    for stamp in (1., 1.1):
        bad = dict(data, measurement_monotonic_s=stamp, q=[1]*4)
        value._handle_envelope(endpoint, envelope("telemetry", bad, **{**route, **wrong}))
    assert sink.telemetry == [data]
    assert value.trajectory_telemetry == data
    assert value.measured_arm_velocity is None
    assert value.measured_arm_matches_route(value.motion_route())


def test_new_robot_boot_never_inherits_previous_arm_velocity():
    value, _, endpoint = connection()
    value.active_target, value.lease_id = "robot-a", "private"
    for boot, stamp, q in [("old", 10., [0]*4), ("new", 1., [1]*4)]:
        value.endpoints = [dict(endpoint_id="robot-a", role="robot", instance_id=boot)]
        value._known_robots["robot-a"] = value.endpoints[0]
        data = dict(device="arm", q=q, measurement_monotonic_s=stamp, q_source="measured")
        value._handle_envelope(endpoint, envelope("telemetry", data, source_id="robot-a",
                                                 source_boot_id=boot, lease_id="private"))
        assert value.measured_arm_matches_route(value.motion_route())
        assert value.arm_command_status()["measured"] == q
        assert value.measured_arm_velocity is None


def test_robot_path_send_requires_capable_same_boot_and_returns_envelope():
    from elesim_protocol.payloads import ARM_PATH_CAPABILITY

    value, sink, endpoint = connection()
    value.active_target, value.lease_id = "robot-a", "lease-a"
    peer = dict(endpoint_id="robot-a", instance_id="boot-a", role="robot")
    value.endpoints = [peer]
    value._known_robots["robot-a"] = peer
    value._active_endpoint = endpoint
    value._connection_thread_ident = threading.get_ident()
    route = ("robot-a", "boot-a", "lease-a")
    path = dict(op="keepalive", id="demo")
    with pytest.raises(RuntimeError, match="prepared paths"):
        value.send_arm_path(path, route)
    peer["capabilities"] = [ARM_PATH_CAPABILITY]
    sent = value.send_arm_path(path, route)
    assert sent.message_id and sent.lease_id == "lease-a"
    assert sent.payload == {"command": "target", "source": "curobo", "arm_path": path}
    assert not sink.commanded
    peer["instance_id"] = "other"
    with pytest.raises(RuntimeError, match="route fence"):
        value.send_arm_path(path, route)
    assert len(endpoint.sent) == 1
