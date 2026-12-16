from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from elesim_protocol import (
    DdsTransportError,
    Envelope,
    PeerIdentity,
    SimMappingConfig,
    SimulationSessionGrantedPayload,
    SimulationStatusPayload,
)
from elesim_sim.control_state import SimulationStateSource
from elesim_sim.endpoint import SimEndpoint


class Client:
    def __init__(self) -> None:
        self.sent: list[tuple[str, dict[str, object]]] = []
        self.node = SimpleNamespace(discover=lambda **kwargs: [])

    def send(self, message_type: str, **kwargs: object) -> None:
        self.sent.append((message_type, kwargs))


class FlakyClient(Client):
    def __init__(self, failing_type: str) -> None:
        super().__init__()
        self.failing_type = failing_type
        self.fail = True

    def send(self, message_type: str, **kwargs: object) -> None:
        if self.fail and message_type == self.failing_type:
            raise DdsTransportError(f"{message_type} target disappeared")
        super().send(message_type, **kwargs)


def message(payload: dict[str, object], *, seq: int = 1, lease_id: str = "lease-a") -> Envelope:
    return Envelope(
        message_type="motion_command",
        source_id="pilot-a",
        target_id="sim-a",
        payload=payload,
        seq=seq,
        timestamp=1.0,
        message_id=f"message-{seq}",
        lease_id=lease_id,
    )


def endpoint() -> tuple[SimEndpoint, SimulationStateSource, Client]:
    state = SimulationStateSource(SimMappingConfig())
    client = Client()
    value = SimEndpoint(
        endpoint_id="sim-a",
        state=state,
        streams={},
    )
    value.grant_lease("pilot-a", "lease-a")
    return value, state, client


def test_webrtc_close_callback_failure_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    value, _state, _client = endpoint()

    def fail(_session_id: str) -> None:
        raise RuntimeError("close boom")

    value._run_webrtc_close(fail, "session-a")

    output = capsys.readouterr().out
    assert "event=webrtc" in output
    assert "state=close_failed" in output
    assert "close boom" in output


def test_endpoint_applies_only_fresh_commands_from_active_lease() -> None:
    value, state, client = endpoint()
    command = message({"command": "target", "q": [-0.1, 0.2, 0.3, -0.3]})

    value.handle_envelope(client, command)
    accepted = state.estimate_q()
    assert accepted.linear_m == -0.1
    other = {"command": "target", "q": [-0.2, 0.0, 0.1, 0.1]}
    for rejected in (message(other), message(other, seq=2, lease_id="wrong"),
                     replace(message(other, seq=2), source_id="pilot-b")):
        value.handle_envelope(client, rejected)
        assert state.estimate_q() == accepted, rejected
    value.handle_envelope(client, message(other, seq=2))
    assert state.estimate_q().linear_m == -0.2
    assert [(info["payload"]["ok"], info["payload"]["reason"]) for _, info in client.sent] == [
        (True, "target"), (False, "stale_sequence"), (False, "lease_mismatch"),
        (False, "lease_mismatch"), (True, "target"),
    ]


def test_estop_is_accepted_without_a_lease() -> None:
    value, state, client = endpoint()
    state.apply_target({"command": "target", "go2_vel": [0.2, 0.0, 0.0]})
    value.revoke_lease()

    value.handle_envelope(client, message({"command": "estop"}, lease_id=""))

    assert state.go2_vel() == (0.0, 0.0, 0.0)
    assert client.sent[-1][1]["payload"]["ok"] is True


def test_sim_reset_stops_go2_before_the_runtime_applies_the_reset() -> None:
    value, state, client = endpoint()
    state.apply_target({"command": "target", "go2_vel": [0.2, -0.1, 0.3]})

    value.handle_envelope(client, message({"command": "sim_reset"}))

    assert state.sim_reset_seq() == 1
    assert state.go2_vel() == (0.0, 0.0, 0.0)
    assert client.sent[-1][1]["payload"]["ok"] is True
    assert client.sent[-1][1]["payload"]["reason"] == "sim_reset"


@pytest.mark.parametrize("field", ["target_id", "target_boot_id", "target_lease_id"])
def test_mock_hug_route_fence_must_name_this_exact_sim_boot_and_lease(field) -> None:
    value, state, client = endpoint()
    value.peer_identity = PeerIdentity("sim-a", "boot-a")
    before = state.estimate_q()
    payload = {
        "command": "target",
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
    }

    payload["mock_hug"][field] = "old"
    value.handle_envelope(client, message(payload))

    assert state.estimate_q() == before
    assert client.sent[-1][1]["payload"]["reason"] == "mock_hug_route_fence_mismatch"


def test_runtime_telemetry_is_merged_and_sent_as_canonical_q() -> None:
    value, _state, client = endpoint()
    value.publish_telemetry({"q": [-0.1, 0.2, 0.3, -0.3], "actual_tip": [0.7, 0.0, 0.2]})
    value.publish_telemetry({"go2_base_pos": [0.0, 0.0, 0.3]})
    value.flush_telemetry(client)

    message_type, kwargs = client.sent[-1]
    assert message_type == "telemetry"
    assert kwargs["target_id"] == "pilot-a"
    assert kwargs["lease_id"] == "lease-a"
    assert kwargs["payload"]["q"] == [-0.1, 0.2, 0.3, -0.3]
    assert kwargs["payload"]["go2_base_pos"] == [0.0, 0.0, 0.3]


def test_telemetry_reports_applied_virtual_torque_and_claw_state() -> None:
    value, _state, client = endpoint()
    commands = [({}, False, False), ({'command':'torque_on'}, True, False),
        ({'command':'target','claw_closed':True}, True, True),
        ({'command':'torque_off'}, False, True), ({'command':'torque_on'}, True, True),
        ({'command':'target','claw_closed':False}, True, False),
        ({'command':'estop'}, False, False)]
    for seq, (command, torque, closed) in enumerate(commands, 1):
        if command:
            value.handle_envelope(client, message(command, seq=seq))
        value.publish_telemetry({'q':[-.1,.2,.3,-.3]})
        value.flush_telemetry(client)
        payload = client.sent[-1][1]['payload']
        assert payload.get('torque_enabled') is torque
        assert payload.get('claw_closed') is closed


def test_telemetry_remains_dirty_when_pilot_temporarily_disappears() -> None:
    value, _state, _client = endpoint()
    client = FlakyClient("telemetry")
    value.publish_telemetry({"q": [1.0, 2.0, 3.0, 4.0]})

    value.flush_telemetry(client)
    assert client.sent == []

    client.fail = False
    value.flush_telemetry(client)
    assert client.sent[-1][0] == "telemetry"
    assert client.sent[-1][1]["payload"]["q"] == [1.0, 2.0, 3.0, 4.0]


def grant_simulation_session(value: SimEndpoint, client: Client) -> None:
    granted = SimulationSessionGrantedPayload(
        request_id="open-1",
        session_id="session-a",
        sim_id="sim-a",
        ui_id="ui-a",
        streams=("observer", "hand_eye_preview"),
    )
    value.handle_envelope(
        client,
        Envelope(
            message_type="simulation_session_granted",
            source_id="sim-a",
            target_id="sim-a",
            payload=granted.to_payload(),
            seq=2,
            timestamp=1.0,
            message_id="grant-1",
            lease_id="session-a",
        ),
    )


def simulation_command(request_id, command="pause", *, arguments=None, seq=3,
                       ui="ui-a", lease="session-a", session="session-a"):
    return Envelope(
        message_type="simulation_command", source_id=ui, target_id="sim-a",
        payload={"schema_version": 1, "request_id": request_id, "session_id": session,
                 "command": command, "arguments": arguments or {}},
        seq=seq, timestamp=1.0, message_id=f"{request_id}-message", lease_id=lease,
    )


def test_simulation_command_is_queued_until_the_genesis_thread_completes_it() -> None:
    value, _state, client = endpoint()
    grant_simulation_session(value, client)
    value.handle_envelope(client, simulation_command("pause-1"))
    pending = value.operator_mailbox.drain()
    assert len(pending) == 1
    assert client.sent == []
    value.operator_mailbox.complete(pending[0], ok=True, reason="paused")
    value.flush_simulation_results(client)

    assert client.sent[-1][0] == "simulation_result"
    assert client.sent[-1][1]["target_id"] == "ui-a"
    assert client.sent[-1][1]["payload"]["request_id"] == "pause-1"


def test_mock_object_spawn_is_session_bound_and_queued_for_the_genesis_thread() -> None:
    value, _state, client = endpoint()
    grant_simulation_session(value, client)
    value.handle_envelope(client, simulation_command("spawn-1", "spawn_mock_object", arguments={
        "asset_id": "demo_box.obj", "position": [0.5, 0.0, 0.4], "euler_deg": [0.0, 0.0, 0.0],
    }))

    pending = value.operator_mailbox.drain()
    assert len(pending) == 1
    assert pending[0].command == "spawn_mock_object"
    assert pending[0].arguments["asset_id"] == "demo_box.obj"


@pytest.mark.parametrize("mismatch", [
    pytest.param({"ui": "ui-b"}, id="source"),
    pytest.param({"lease": "session-other"}, id="lease"),
    pytest.param({"session": "session-other"}, id="payload"),
])
def test_simulation_command_rejects_a_mismatched_operator_session_lease(mismatch) -> None:
    value, _state, client = endpoint()
    grant_simulation_session(value, client)
    value.handle_envelope(client, simulation_command("pause-mismatch", **mismatch))

    assert value.operator_mailbox.drain() == []
    assert client.sent[-1][0] == "simulation_result"
    assert client.sent[-1][1]["payload"]["ok"] is False
    assert client.sent[-1][1]["payload"]["reason"] == "simulation_session_mismatch"


def test_camera_command_diagnostics_are_sampled_instead_of_logging_every_drag_event(
    capsys: pytest.CaptureFixture[str], monkeypatch,
) -> None:
    monkeypatch.setattr("elesim_sim.endpoint.time.monotonic", lambda: 100.)
    value, _state, client = endpoint()
    grant_simulation_session(value, client)
    for index in range(2):
        value.handle_envelope(client, simulation_command(
            f"orbit-{index}", "orbit", arguments={"dx": 0.1, "dy": 0.0}, seq=3 + index,
        ))
    gesture, = value.operator_mailbox.drain()
    assert gesture.request_ids == ("orbit-0", "orbit-1")
    output = capsys.readouterr().out.splitlines()
    assert sum("event=simulation" in line for line in output) == 1


def test_simulation_result_is_requeued_when_ui_temporarily_disappears() -> None:
    value, _state, _client = endpoint()
    client = FlakyClient("simulation_result")
    grant_simulation_session(value, client)
    value.handle_envelope(client, simulation_command("pause-retry"))
    pending = value.operator_mailbox.drain()
    assert len(pending) == 1
    value.operator_mailbox.complete(pending[0], ok=True, reason="paused")

    value.flush_simulation_results(client)
    assert client.sent == []
    client.fail = False
    value.flush_simulation_results(client)
    assert client.sent[-1][0] == "simulation_result"
    assert client.sent[-1][1]["payload"]["request_id"] == "pause-retry"
    value.flush_simulation_results(client)
    assert len(client.sent) == 1


def test_simulation_status_is_fanned_out_by_the_peer_authority() -> None:
    value, _state, client = endpoint()
    value.publish_simulation_status(
        SimulationStatusPayload(
            epoch=1,
            paused=True,
            speed=1.0,
            debug_visible=False,
            sim_time_s=2.0,
        )
    )
    value.flush_simulation_status(client)

    assert client.sent[-1][0] == "simulation_status"
    assert "target_id" not in client.sent[-1][1]
    assert client.sent[-1][1]["payload"]["epoch"] == 1


@pytest.mark.parametrize("stream,retry", [
    ("hand_eye_preview", False), ("observer", False), ("hand_eye_preview", True),
])
def test_webrtc_offer_is_answered_for_the_requested_named_stream(stream, retry):
    started, release = threading.Event(), threading.Event()
    calls = []

    def handler(*args):
        calls.append(args)
        started.set()
        assert release.wait(timeout=3), "test did not release the SDP answer"
        return {"sdp": "answer-sdp", "type": "answer"}

    client = FlakyClient("webrtc_signal")
    client.fail = retry
    value = SimEndpoint(endpoint_id="sim-a", state=SimulationStateSource(SimMappingConfig()),
                        streams={}, webrtc_offer_handler=handler)
    grant_simulation_session(value, client)
    trace = {"traceparent": "trace-context"}
    offer = Envelope(
        message_type="webrtc_signal", source_id="ui-a", target_id="sim-a",
        payload={"schema_version": 1, "session_id": "session-a", "stream": stream,
                 "signal": "offer", "sdp": "offer-sdp", "type": "offer"},
        seq=3, timestamp=1.0, message_id="offer-1", lease_id="session-a", trace_context=trace,
    )
    key = ("ui-a", "session-a", stream)
    try:
        value.handle_envelope(client, offer)
        assert started.wait(timeout=2), f"offer handler never started for {stream}"
        value._flush_webrtc_answers(client)
        assert client.sent == []
        release.set()
        pending, = value._webrtc_futures
        pending[0].result(timeout=2)
        value._flush_webrtc_answers(client)
        if retry:
            assert client.sent == []
            assert key in value._webrtc_answer_retries
            client.fail = False
            value._flush_webrtc_answers(client)
        assert key not in value._webrtc_answer_retries
        assert len(calls) == 1
        assert calls[0][:3] == (stream, "offer-sdp", "offer")
        (kind, answer), = client.sent
        assert kind == "webrtc_signal"
        assert answer["target_id"] == "ui-a"
        assert answer["trace_context"] == trace
        assert answer["payload"]["stream"] == stream
        assert answer["payload"]["signal"] == "answer"
        assert answer["payload"]["sdp"] == "answer-sdp"
    finally:
        release.set()
        value.close()


def test_dds_flush_during_frame_keeps_previous_complete_pair(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from elesim_sim.telemetry import RuntimeTelemetry
    from elesim_protocol import SimQ
    value, state, client = endpoint()
    source = RuntimeTelemetry(value.publish_telemetry)
    tick = [1]
    monkeypatch.setattr(state, 'timed_feedback', lambda: ({'tick':tick[0]}, {'tick':tick[0]}))
    value.publish_telemetry(dict(sim_step_count=1,q=[0]*4,go2_base_pos=[1.,0.,0.]))
    tick[0] = 2
    with source.frame() as sample:
        sample.send_actual_tip(None,arm_q=SimQ(0.,.2,0.,0.),sim_step_count=2)
        value.flush_telemetry(client)
        old = client.sent[-1][1]['payload']
        assert old['sim_step_count'] == old['timed_arm']['tick'] == 1
        assert old['q'] == [0]*4 and old['go2_base_pos'][0] == 1.
        snapshot = SimpleNamespace(base_fields=lambda _: (
            np.array([2.,0.,0.]),np.array([1.,0.,0.,0.]),np.zeros(3),np.zeros(3)))
        sample.send_go2_base(None,snapshot=snapshot,sim_step_count=2)
    tick[0] = 3
    value.flush_telemetry(client)
    latest = client.sent[-1][1]['payload']
    assert latest['sim_step_count'] == latest['timed_arm']['tick'] == latest['manipulation_evaluation']['tick'] == 2
    assert latest['q'][1] == .2 and latest['go2_base_pos'][0] == 2.
