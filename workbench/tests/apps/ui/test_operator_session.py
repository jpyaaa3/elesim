from __future__ import annotations

from collections import deque

import pytest

from elesim_protocol import (
    DdsTransportError,
    OPERATOR_VIEW_SCHEMA_VERSION,
    Envelope,
    encode_value,
    make_envelope,
)
from elesim_ui.operator_session import OperatorSession


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class Endpoint:
    def __init__(self) -> None:
        self.registered = True
        self.sent: list[tuple[str, dict[str, object], Envelope]] = []
        self.inbox: deque[Envelope] = deque()
        self.closed = False

    def heartbeat(self) -> None:
        pass

    def send(self, message_type: str, **kwargs: object) -> Envelope:
        envelope = make_envelope(
            message_type,
            "ui-a",
            target_id=str(kwargs.get("target_id", "server")),
            payload=dict(kwargs.get("payload", {})),
            seq=len(self.sent) + 1,
        )
        self.sent.append((message_type, kwargs, envelope))
        return envelope

    def receive(self, timeout_ms: int = 0):
        while self.inbox:
            yield self.inbox.popleft()

    def close(self) -> None:
        self.closed = True


class FailingHeartbeatEndpoint(Endpoint):
    def heartbeat(self) -> None:
        raise DdsTransportError("DDS socket reset")


def result(request_id: str, value: object = None, *, ok: bool = True) -> Envelope:
    return make_envelope(
        "operator_result",
        "pilot-a",
        target_id="ui-a",
        payload={"request_id": request_id, "ok": ok, "result": encode_value(value)},
        seq=1,
    )


def session(clock: Clock) -> OperatorSession:
    return OperatorSession(
        ui_id="ui-a",
        pilot_id="pilot-a",
        clock=clock,
        request_timeout_s=1.0,
        snapshot_period_s=100.0,
        autostart=False,
    )


def test_construction_and_submission_do_not_wait_for_a_pilot() -> None:
    clock = Clock()
    value = session(clock)

    request_id = value.submit("service_call", "stop_pick_e2e")

    assert request_id
    assert value.pending_count == 1
    assert value.status.pilot_online is False


@pytest.mark.parametrize("ok", [True, False], ids=["accepted", "rejected"])
def test_state_set_is_committed_only_after_the_matching_ack(ok) -> None:
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()
    value.seed_state({"visual_target_scale": 0.16})

    request_id = value.submit("state_set", "visual_target_scale", value=0.22)
    value.run_cycle(endpoint, now=clock.now)
    assert value.state_value("visual_target_scale") == 0.16

    endpoint.inbox.append(result("unrelated"))
    value.run_cycle(endpoint, now=clock.now)
    assert value.state_value("visual_target_scale") == 0.16
    assert request_id in value._requests

    endpoint.inbox.append(result(request_id, ok=ok))
    value.run_cycle(endpoint, now=clock.now)
    assert request_id not in value._requests
    assert value.state_value("visual_target_scale") == (0.22 if ok else 0.16)


def test_view_snapshot_atomically_replaces_ui_read_caches() -> None:
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()

    request_id = value.request_snapshot()
    value.run_cycle(endpoint, now=clock.now)
    endpoint.inbox.append(
        result(
            request_id,
            {
                "schema_version": OPERATOR_VIEW_SCHEMA_VERSION,
                "state": {"pick_running": True, "pick_phase": "aim"},
                "service": {
                    "has_client": True,
                    "active_endpoint": "sim-a",
                    "current_host_state": {"connected": True},
                },
            },
        )
    )
    value.run_cycle(endpoint, now=clock.now)

    assert value.state_value("pick_phase") == "aim"
    assert value.service_value("active_endpoint") == "sim-a"
    assert value.status.pilot_online is True

    def replace_snapshot(version):
        request = value.request_snapshot()
        value.run_cycle(endpoint, now=clock.now)
        endpoint.inbox.append(result(request, {
            "schema_version": version,
            "state": {"pick_running": False},
            "service": {"has_client": False},
        }))
        value.run_cycle(endpoint, now=clock.now)

    replace_snapshot(OPERATOR_VIEW_SCHEMA_VERSION + 1)
    assert "response invalid" in value.status.last_error
    assert value.state_value("pick_running") is True
    assert value.service_value("has_client") is True
    replace_snapshot(OPERATOR_VIEW_SCHEMA_VERSION)
    assert value.state_value("pick_running") is False
    assert value.service_value("has_client") is False
    assert value.state_value("pick_phase") is None
    assert value.service_value("active_endpoint") is None


def test_timed_out_requests_are_retired_without_blocking_the_ui() -> None:
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()
    value.submit("service_call", "torque_on")
    value.run_cycle(endpoint, now=clock.now)

    clock.now = 1.1
    value.run_cycle(endpoint, now=clock.now)

    assert value.pending_count == 0
    assert "timed out" in value.status.last_error


def test_unsent_high_rate_updates_are_coalesced_to_the_latest_value() -> None:
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()

    value.submit("state_set", "visual_target_scale", value=0.20)
    latest = value.submit("state_set", "visual_target_scale", value=0.25)
    assert value.pending_count == 1

    value.run_cycle(endpoint, now=clock.now)
    intents = [entry for entry in endpoint.sent if entry[0] == "operator_intent"]
    matching = [
        entry for entry in intents
        if entry[1]["payload"].get("name") == "visual_target_scale"
    ]
    assert len(matching) == 1
    assert matching[0][1]["payload"]["request_id"] == latest
    assert matching[0][1]["payload"]["kwargs"] == {"value": 0.25}


def test_coalesced_and_expired_requests_do_not_fill_disconnected_outbox() -> None:
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()
    endpoint.registered = False
    value._last_snapshot_requested_at = clock.now
    for index in range(value.max_pending * 2):
        value.submit("state_set", "visual_target_scale", value=index)

    assert len(value._outbox) == value.pending_count == 1
    clock.now = 1.1
    value.run_cycle(endpoint, now=clock.now)
    assert len(value._outbox) == value.pending_count == 0

    latest = value.submit("state_set", "visual_target_scale", value=0.25)
    endpoint.registered = True
    value.run_cycle(endpoint, now=clock.now)
    assert [entry[1]["payload"]["request_id"] for entry in endpoint.sent] == [latest]


def test_invalid_operator_payload_does_not_delay_the_next_request() -> None:
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()
    value._last_snapshot_requested_at = clock.now
    errors = []
    value.submit("state_set", "visual_target_scale", value=float("nan"), on_error=errors.append)
    valid = value.submit("service_call", "torque_on")
    value.run_cycle(endpoint, now=clock.now)
    value.dispatch_callbacks()

    assert errors and "non-finite" in errors[0]
    assert value.pending_count == 1
    assert [entry[1]["payload"]["request_id"] for entry in endpoint.sent] == [valid]


def test_invalid_operator_result_retires_exact_request_and_keeps_draining() -> None:
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()
    value._last_snapshot_requested_at = clock.now
    errors, successes = [], []
    invalid = value.submit("service_call", "torque_on", on_error=errors.append)
    valid = value.submit("service_call", "torque_off", on_result=successes.append)
    value.run_cycle(endpoint, now=clock.now)
    endpoint.inbox.extend([result(invalid, {"__type__": "SimQ", "value": {}}), result(valid, True)])
    value.run_cycle(endpoint, now=clock.now)
    value.dispatch_callbacks()

    assert invalid not in value._requests and valid not in value._requests
    assert errors and "response invalid" in errors[0]
    assert successes == [True]


def test_respawn_preempts_unsent_go2_commands_and_is_flushed_first() -> None:
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()
    value._last_snapshot_requested_at = clock.now

    value.submit("service_call", "send_go2_velocity", vx=0.4, vy=0.0, wz=0.0)
    value.submit("service_call", "torque_on")
    reset_id = value.submit("service_call", "reset_simulation")

    value.run_cycle(endpoint, now=clock.now)

    intents = [entry[1]["payload"] for entry in endpoint.sent if entry[0] == "operator_intent"]
    assert [entry["name"] for entry in intents] == ["reset_simulation", "torque_on"]
    assert intents[0]["request_id"] == reset_id


def test_outbox_flush_is_bounded_per_transport_cycle() -> None:
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()
    # Keep the periodic snapshot request out of this transport-fairness test;
    # the 40 entries below are the complete burst under measurement.
    value._last_snapshot_requested_at = clock.now

    request_ids = [
        value.submit("service_call", "stop_pick_e2e")
        for _ in range(40)
    ]
    assert all(request_ids)

    value.run_cycle(endpoint, now=clock.now)
    assert len(endpoint.sent) == 32
    assert value.pending_count == 40

    value.run_cycle(endpoint, now=clock.now)
    assert [entry[1]["payload"]["request_id"] for entry in endpoint.sent] == request_ids
    assert value.pending_count == 40


def test_completed_callback_queue_is_bounded() -> None:
    clock = Clock()
    value = session(clock)
    for index in range(value.max_pending + 4):
        value._enqueue_callback(lambda _value: None, index)

    assert len(value._callbacks) == value.max_pending
    assert value._callbacks[-1][1] == value.max_pending + 3


def test_local_queue_rejections_log_each_action_with_its_display_timestamp(capsys):
    value = session(Clock())
    for _ in range(value.max_pending):
        value.submit("service_call", "home_controls")
    errors = []
    for _ in range(2):
        request = value.submit("service_call", "cancel_arm_trajectory", on_error=errors.append)
        failure = value.status.last_failure
        assert f"cancel_arm_trajectory [{request}] UI queue full" in failure
        assert "check DDS connectivity" in failure
        assert capsys.readouterr().out == f"[ui-dds] {failure}\n"
        assert request not in value._requests
    value.dispatch_callbacks()
    assert errors == [f"operator request queue is full ({value.max_pending})"] * 2


def test_peer_error_retires_the_exact_request_immediately(capsys) -> None:
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()
    errors, successes = [], []
    failed = value.submit("service_call", "torque_on", on_error=errors.append)
    other = value.submit("service_call", "torque_off", on_result=successes.append)
    value.run_cycle(endpoint, now=clock.now)
    sent = next(entry for entry in endpoint.sent if entry[1]["payload"]["request_id"] == failed)
    endpoint.inbox.append(
        make_envelope(
            "error",
            "pilot-a",
            target_id="ui-a",
            payload={
                "reply_to": sent[2].message_id,
                "reason": "operator pilot is unavailable",
            },
            seq=2,
        )
    )

    value.run_cycle(endpoint, now=clock.now)

    assert "pilot is unavailable" in value.status.last_error
    assert f"torque_on [{failed}] DDS rejected UI request" in value.status.last_failure
    assert value.status.last_failure in capsys.readouterr().out
    assert failed not in value._requests and other in value._requests
    endpoint.inbox.extend([result(failed), result(other, True)])
    value.run_cycle(endpoint, now=clock.now)
    assert not errors and not successes
    value.dispatch_callbacks()
    assert errors == ["operator pilot is unavailable"]
    assert successes == [True]
    assert all(
        request[1]["payload"].get("name") != "torque_on"
        for request in endpoint.sent[1:]
        if request[0] == "operator_intent"
    )


def test_transport_reset_marks_operator_dds_offline() -> None:
    clock = Clock()
    value = session(clock)
    value.run_cycle(Endpoint(), now=clock.now)
    assert value.status.dds_online is True

    with pytest.raises(DdsTransportError, match="DDS socket reset"):
        value.run_cycle(FailingHeartbeatEndpoint(), now=clock.now)

    assert value.status.dds_online is False
    assert "operator transport failed" in value.status.last_error


def test_timeout_keeps_request_identity_through_view_refresh():
    clock = Clock()
    value = session(clock)
    endpoint = Endpoint()
    request_id = value.submit("service_call", "stop_pick_e2e")
    value.run_cycle(endpoint, now=0.)
    clock.now = 2.
    value.run_cycle(endpoint, now=2.)
    assert request_id in value.status.last_failure
    assert "before retrying" in value.status.last_failure
    view = value.request_snapshot()
    value.run_cycle(endpoint, now=2.)
    endpoint.inbox.append(result(view, {"schema_version": OPERATOR_VIEW_SCHEMA_VERSION,
                                        "state": {}, "service": {}}))
    value.run_cycle(endpoint, now=2.)
    assert not value.status.last_error and request_id in value.status.last_failure


def test_repeated_transport_failure_expires_intents_and_clears_online_status():
    clock = Clock()
    value = session(clock)
    healthy = Endpoint()
    snapshot = value.request_snapshot()
    value.run_cycle(healthy)
    healthy.inbox.append(result(snapshot, {"schema_version": OPERATOR_VIEW_SCHEMA_VERSION,
                                           "state": {}, "service": {}}))
    value.run_cycle(healthy)
    assert value.status.pilot_online
    errors = []
    request = value.submit("service_call", "stop_pick_e2e", on_error=errors.append)
    for clock.now in (.1, .5, 1.1, 1.5):
        with pytest.raises(DdsTransportError):
            value.run_cycle(FailingHeartbeatEndpoint())
        assert not value.status.pilot_online
    value.dispatch_callbacks()
    assert len(errors) == 1 and request in errors[0]
    assert "UI send unconfirmed" in value.status.last_failure
    value.run_cycle(healthy)
    assert all(entry[1]["payload"]["request_id"] != request for entry in healthy.sent)


def test_initial_transport_failure_keeps_expiring_requests(monkeypatch):
    clock = Clock()
    value = session(clock)
    def fail(*args, **kwargs):
        clock.now += 1
        raise DdsTransportError("offline")
    value.peer_factory = fail
    monkeypatch.setattr(value._stop, "wait", lambda _: value._stop.set() if clock.now >= 2 else None)
    request = value.submit("service_call", "stop_pick_e2e")
    value._run()
    assert not value.pending_count and request in value.status.last_failure
    assert not value.status.dds_online


def test_operator_action_keeps_newer_request_visible_when_earlier_reply_arrives():
    clock, endpoint = Clock(), Endpoint()
    value = session(clock)
    first = value.submit("service_call", "home_controls")
    assert first in value.status.last_action and "queued" in value.status.last_action
    value.run_cycle(endpoint)
    current = value.submit("service_call", "extend_arm_controls")
    value.run_cycle(endpoint)
    endpoint.inbox.append(result(first, ok=False))
    value.run_cycle(endpoint)
    assert current in value.status.last_action and "awaiting reply" in value.status.last_action
    assert first in value.status.last_failure and "Pilot rejected" in value.status.last_failure
    endpoint.inbox.append(result(current))
    value.run_cycle(endpoint)
    assert "Pilot accepted" in value.status.last_action and current in value.status.last_action
    value.submit("service_call", "send_go2_velocity")
    assert current in value.status.last_action


def test_discovery_needs_a_sent_snapshot_and_current_pilot_boot():
    from dataclasses import replace
    from types import SimpleNamespace as NS
    endpoint = Endpoint()
    peer = NS(identity=NS(endpoint_id='pilot-a', boot_id='first'), descriptor=NS(role='pilot'))
    endpoint.node = NS(discover=lambda role: [peer])
    value = session(Clock())
    request = value.request_snapshot()
    view = dict(schema_version=OPERATOR_VIEW_SCHEMA_VERSION, state={}, service={})
    first = replace(result(request, view), source_boot_id='first')
    endpoint.inbox.append(first)  # The matching request has not left the UI yet.
    value.run_cycle(endpoint)
    assert value.status.dds_online and value.status.pilot_discovered
    assert not value.status.pilot_online
    endpoint.inbox.append(first)
    value.run_cycle(endpoint)
    assert value.status.pilot_online
    pending = value.request_snapshot()
    value.run_cycle(endpoint)
    peer.identity.boot_id = 'second'
    endpoint.inbox.append(replace(result(pending, view), source_boot_id='first'))
    value.run_cycle(endpoint)
    assert value.status.pilot_discovered and not value.status.pilot_online
    new = endpoint.sent[-1][1]['payload']['request_id']
    assert new != pending
    for wrong in (dict(source_id='other', source_boot_id='second'), dict(source_boot_id='first')):
        endpoint.inbox.append(replace(result(new, view), **wrong))
        value.run_cycle(endpoint)
        assert not value.status.pilot_online
    endpoint.inbox.append(replace(result(new, view), source_boot_id='second'))
    value.run_cycle(endpoint)
    assert value.status.pilot_online
    endpoint.node.discover = lambda role: []
    value.run_cycle(endpoint)
    assert value.status.dds_online and value.status.pilot_discovered is False
    assert not value.status.pilot_online


def test_transport_recovery_cannot_restore_online_from_previously_fresh_reply():
    clock, endpoint = Clock(), Endpoint()
    value = session(clock)
    request = value.request_snapshot()
    value.run_cycle(endpoint)
    view = dict(schema_version=OPERATOR_VIEW_SCHEMA_VERSION, state={}, service={})
    endpoint.inbox.append(result(request, view))
    value.run_cycle(endpoint)
    assert value.status.pilot_online
    with pytest.raises(DdsTransportError):
        value.run_cycle(FailingHeartbeatEndpoint())
    value.run_cycle(endpoint)
    assert value.status.dds_online and not value.status.pilot_online
    assert value.status.last_snapshot_age_s == float('inf')
    assert endpoint.sent[-1][1]['payload']['operation'] == 'view_snapshot'


def test_automatic_reads_wait_for_discovery_but_control_deadlines_do_not():
    from types import SimpleNamespace as NS
    clock, endpoint = Clock(), Endpoint()
    value = session(clock)
    endpoint.discover = lambda role: []
    value.run_cycle(endpoint)
    clock.now = 4.
    value.run_cycle(endpoint)
    assert value.pending_count == 0 and not value.status.last_error
    command = value.submit("service_call", "torque_on")
    clock.now += 1.1
    value.run_cycle(endpoint)
    assert command in value.status.last_failure
    peer = NS(identity=NS(endpoint_id="pilot-a", boot_id="first"), descriptor=NS(role="pilot"))
    endpoint.discover = lambda role: [peer]
    value.run_cycle(endpoint)
    assert [kwargs["payload"]["operation"] for _, kwargs, _ in endpoint.sent] == ["view_snapshot"]


def test_first_snapshot_retries_are_bounded_and_never_replay_controls():
    clock, endpoint = Clock(), Endpoint()
    value = session(clock)
    command = value.submit("service_call", "torque_on")
    for clock.now in (0., .1, .34, .5, .68, .99):
        value.run_cycle(endpoint)
    sent = [kwargs["payload"] for _, kwargs, _ in endpoint.sent]
    assert [s["request_id"] for s in sent if s["operation"] == "service_call"] == [command]
    reads = [s["request_id"] for s in sent if s["operation"] == "view_snapshot"]
    assert len(reads) == 3 and len(set(reads)) == 1
    assert len(value._message_to_request) == 2
    clock.now = 1.
    value.run_cycle(endpoint)
    assert not value.pending_count and not value._message_to_request
    assert "timed out" in value.status.last_error and command in value.status.last_failure


def test_late_first_snapshot_reply_is_accepted_once_and_regular_poll_is_not_retried():
    clock, endpoint = Clock(), Endpoint()
    value = session(clock)
    value.run_cycle(endpoint)
    first = endpoint.sent[-1][1]["payload"]["request_id"]
    clock.now = .4
    value.run_cycle(endpoint)
    assert len(endpoint.sent) == 2
    view = dict(schema_version=OPERATOR_VIEW_SCHEMA_VERSION, state={}, service={})
    endpoint.inbox.append(result(first, view))
    value.run_cycle(endpoint)
    assert value.status.pilot_online and not value.pending_count
    value.request_snapshot()
    value.run_cycle(endpoint)
    clock.now = 1.2
    endpoint.inbox.append(result(first, view))
    value.run_cycle(endpoint)
    assert len(endpoint.sent) == 3 and value.pending_count == 1
    assert value.status.last_snapshot_age_s == pytest.approx(.8)
