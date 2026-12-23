from __future__ import annotations

from collections import deque

import time
import threading
from types import SimpleNamespace

import pytest

from elesim_protocol import DdsTransportError, Envelope, make_envelope
from elesim_ui.peer_runtime import UiPeerHub
from elesim_ui.sim_session import UiSimSession
from elesim_protocol import CAPABILITY_SIM_SCENE_REBUILD, EndpointDescriptor


def test_slow_shared_discovery_does_not_block_ui_session_snapshot():
    entered, release, readable = threading.Event(), threading.Event(), threading.Event()
    errors = []

    def discover(**_):
        entered.set()
        assert release.wait(2.), 'discovery test was not released'
        return ()

    client = Client()
    client.node = SimpleNamespace(discover=discover)
    hub = UiPeerHub(endpoint_id='ui-a', client=client, autostart=False)
    session = UiSimSession(ui_id='ui-a', sim_id='sim-a', peer=hub.channel('sim'), autostart=False)

    def cycle():
        try:
            session.run_cycle(session.peer)
        except BaseException as error:
            errors.append(error)

    def read_snapshot():
        session.snapshot
        readable.set()

    worker = threading.Thread(target=cycle)
    reader = threading.Thread(target=read_snapshot)
    try:
        worker.start()
        assert entered.wait(1.)
        reader.start()
        assert readable.wait(.5), 'UI snapshot waited for network discovery'
    finally:
        release.set()
        worker.join(2.)
        if reader.ident is not None:
            reader.join(2.)
        session.close()
        hub.close()
    assert not errors
    assert not worker.is_alive() and not reader.is_alive()


def test_production_shared_channel_exposes_selected_sim_rebuild_capability():
    peers = [SimpleNamespace(descriptor=EndpointDescriptor('sim-a','sim',
        (CAPABILITY_SIM_SCENE_REBUILD,)))]
    client = Client()
    client.node = SimpleNamespace(discover=lambda **_:tuple(peers))
    hub = UiPeerHub(endpoint_id='ui-a',client=client,autostart=False)
    channel = hub.channel('sim')
    session = UiSimSession(ui_id='ui-a',sim_id='sim-a',peer=channel,autostart=False)
    session._session_id, session._active_sim_id = 'lease-a','sim-a'
    try:
        session.run_cycle(channel)
        assert session.supports_scene_rebuild
        peers.clear()
        session.run_cycle(channel)
        assert not session.supports_scene_rebuild
    finally:
        session.close()
        hub.close()


@pytest.mark.parametrize("change", ["target", "boot", "session"])
def test_shared_discovery_result_is_discarded_after_context_changes(change):
    calls = []
    def discover(*, role):
        calls.append(role)
        if change == "target":
            session.switch_target("sim-b")
        elif change == "boot":
            session._active_sim_boot_id = "boot-b"
        else:
            session._session_id = "lease-b"
        return (SimpleNamespace(descriptor=EndpointDescriptor('sim-a', 'sim',
            (CAPABILITY_SIM_SCENE_REBUILD,))),)

    client = Client()
    client.node = SimpleNamespace(discover=discover)
    hub = UiPeerHub(endpoint_id='ui-a', client=client, autostart=False)
    session = UiSimSession(ui_id='ui-a', sim_id='sim-a', peer=hub.channel('sim'), autostart=False)
    session._session_id, session._active_sim_id = 'lease-a', 'sim-a'
    session._active_sim_boot_id = 'boot-a'
    try:
        session.run_cycle(session.peer)
        assert calls == ['sim']
        assert not session._scene_rebuild_supported
        assert not session.supports_scene_rebuild
    finally:
        session.close()
        hub.close()


@pytest.mark.parametrize('endpoint,capabilities', [('other-sim',(CAPABILITY_SIM_SCENE_REBUILD,)),('sim-a',())])
def test_shared_channel_never_borrows_another_sim_or_missing_capability(endpoint, capabilities):
    client = Client()
    client.node = SimpleNamespace(discover=lambda **_:tuple([
        SimpleNamespace(descriptor=EndpointDescriptor(endpoint,'sim',capabilities))]))
    hub = UiPeerHub(endpoint_id='ui-a',client=client,autostart=False)
    session = UiSimSession(ui_id='ui-a',sim_id='sim-a',peer=hub.channel('sim'),autostart=False)
    session._session_id, session._active_sim_id = 'lease-a','sim-a'
    try:
        session.run_cycle(session.peer)
        assert not session.supports_scene_rebuild
    finally:
        session.close()
        hub.close()


class Client:
    def __init__(self) -> None:
        self.registered = True
        self.inbox: deque[Envelope] = deque()
        self.sent: list[Envelope] = []
        self.closed = False
        self.fail_heartbeat = False
        self.peers: set[str] = set()

    def heartbeat(self) -> None:
        if self.fail_heartbeat:
            raise DdsTransportError("DDS socket reset")
        return None

    def has_peer(self, endpoint_id: str) -> bool:
        return str(endpoint_id) in self.peers

    def receive(self, timeout_ms: int = 0):
        while self.inbox:
            yield self.inbox.popleft()

    def send(self, message_type: str, **kwargs: object) -> Envelope:
        message = make_envelope(
            message_type,
            "ui-a",
            target_id=str(kwargs.get("target_id", "sim-a")),
            payload=dict(kwargs.get("payload", {})),
            seq=len(self.sent) + 1,
        )
        self.sent.append(message)
        return message

    def close(self) -> None:
        self.closed = True


def test_send_can_publish_while_worker_waits_for_dds_activity():
    client = Client()
    entered, release, sent = threading.Event(), threading.Event(), threading.Event()

    def wait_for_activity(_timeout_ms):
        entered.set()
        release.wait(2.)

    client.wait_for_activity = wait_for_activity
    hub = UiPeerHub(endpoint_id="ui-a", client=client)

    def send():
        hub.send("operator", "ack", target_id="pilot-a", payload={})
        sent.set()

    sender = threading.Thread(target=send)
    try:
        assert entered.wait(1.)
        sender.start()
        assert sent.wait(.5), "UI send blocked behind idle DDS wait"
        assert client.sent[-1].message_id in hub._sent_channels
    finally:
        release.set()
        if sender.ident is not None:
            sender.join(2.)
        hub.close()


def test_pending_burst_is_dispatched_one_envelope_at_a_time():
    client = Client()
    for seq in (1, 2):
        client.inbox.append(make_envelope("telemetry", "robot-a", target_id="ui-a", seq=seq))
    hub = UiPeerHub(endpoint_id="ui-a", client=client, autostart=False)
    dispatch = hub._dispatch
    started, release = threading.Event(), threading.Event()

    def hold_first(message):
        if message.seq == 1:
            started.set()
            release.wait(2.)
        dispatch(message)

    hub._dispatch = hold_first
    try:
        hub.start()
        assert started.wait(1.)
        assert [message.seq for message in client.inbox] == [2]
        sent = hub.send("operator", "ack", target_id="pilot-a", payload={})
        assert hub._sent_channels[sent.message_id] == "operator"
    finally:
        release.set()
        hub.close()


def test_one_ui_peer_demultiplexes_operator_and_sim_messages() -> None:
    client = Client()
    hub = UiPeerHub(endpoint_id="ui-a", client=client, autostart=False)
    operator = hub.channel("operator")
    sim = hub.channel("sim")

    hub._dispatch(
        make_envelope(
            "operator_result",
            "pilot-a",
            target_id="ui-a",
            payload={"request_id": "one", "ok": True},
            seq=1,
        )
    )
    hub._dispatch(
        make_envelope(
            "simulation_status",
            "sim-a",
            target_id="ui-a",
            payload={},
            seq=2,
        )
    )

    assert [item.message_type for item in operator.receive()] == ["operator_result"]
    assert [item.message_type for item in sim.receive()] == ["simulation_status"]
    hub.close()
    assert client.closed is True


def test_peer_error_returns_to_the_channel_that_sent_the_request() -> None:
    client = Client()
    hub = UiPeerHub(endpoint_id="ui-a", client=client, autostart=False)
    sim = hub.channel("sim")
    sent = sim.send("open_simulation_session", payload={})
    hub._dispatch(
        make_envelope(
            "error",
            "sim-a",
            target_id="ui-a",
            payload={"reply_to": sent.message_id, "reason": "unavailable"},
            seq=2,
        )
    )

    assert [item.message_type for item in sim.receive()] == ["error"]
    assert tuple(hub.channel("operator").receive()) == ()
    hub.close()


def test_error_received_at_io_unlock_already_has_its_sim_reply_route() -> None:
    client = Client()
    hub = UiPeerHub(endpoint_id="ui-a", client=client, autostart=False)

    class ImmediateReply:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            sent = client.sent[-1]
            hub._dispatch(
                make_envelope("error", "sim-a", target_id="ui-a", seq=2,
                              payload={"reply_to": sent.message_id, "reason": "unavailable"})
            )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(hub, "_io_lock", ImmediateReply())
        hub.channel("sim").send("open_simulation_session", payload={})

    assert [item.message_type for item in hub.channel("sim").receive()] == ["error"]
    assert tuple(hub.channel("operator").receive()) == ()
    hub.close()


def _wait_until(predicate, *, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def test_sim_channel_waits_for_a_live_descriptor() -> None:
    client = Client()
    hub = UiPeerHub(endpoint_id="ui-a", client=client, autostart=False)
    sim = hub.channel("sim")

    assert sim.has_peer("sim-a") is False
    client.peers.add("sim-a")
    assert sim.has_peer("sim-a") is True
    hub.close()


def test_owned_peer_is_recreated_after_initial_or_heartbeat_failure() -> None:
    clients: list[Client] = []
    attempts = 0

    def factory(*_args: object, **_kwargs: object) -> Client:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise DdsTransportError("DDS participant unavailable")
        value = Client()
        if not clients:
            value.fail_heartbeat = True
        clients.append(value)
        return value

    hub = UiPeerHub(endpoint_id="ui-a", client_factory=factory)
    try:
        _wait_until(lambda: len(clients) >= 1)
        first = clients[0]
        _wait_until(lambda: len(clients) >= 2 and hub.registered)
        assert first.closed is True
        assert hub.registered is True
    finally:
        hub.close()


def test_shared_operator_discovery_does_not_confirm_reply_or_reuse_old_boot():
    from dataclasses import replace
    from elesim_protocol import OPERATOR_VIEW_SCHEMA_VERSION
    from elesim_ui.operator_session import OperatorSession
    from workbench.tests.apps.ui.test_operator_session import result

    client = Client()
    peers = []
    client.node = SimpleNamespace(discover=lambda *, role: tuple(peers) if role == "pilot" else ())
    hub = UiPeerHub(endpoint_id="ui-a", client=client, autostart=False)
    channel = hub.channel("operator")
    session = OperatorSession(ui_id="ui-a", pilot_id="pilot-a", peer=channel, autostart=False)
    try:
        session.run_cycle(channel)
        assert session.status.dds_online and not session.status.pilot_discovered
        assert not client.sent
        peers.append(SimpleNamespace(identity=SimpleNamespace(endpoint_id="pilot-a", boot_id="one"),
                                     descriptor=EndpointDescriptor("pilot-a", "pilot")))
        session.run_cycle(channel)
        assert session.status.pilot_discovered and not session.status.pilot_online
        request = client.sent[-1].payload
        assert request["operation"] == "view_snapshot"
        view = dict(schema_version=OPERATOR_VIEW_SCHEMA_VERSION, state={}, service={})
        reply = result(request["request_id"], view)
        hub._dispatch(replace(reply, source_boot_id="one"))
        session.run_cycle(channel)
        assert session.status.pilot_online
        peers[0].identity.boot_id = "two"
        session.run_cycle(channel)
        assert not session.status.pilot_online and session.status.pilot_discovered
        assert all(m.payload["operation"] == "view_snapshot" for m in client.sent)
    finally:
        hub.close()
