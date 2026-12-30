from __future__ import annotations

import threading
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import pytest

from elesim_protocol import (
    CAPABILITY_SIM_MOCK_HUG,
    DdsPeerNode,
    DdsTransportError,
    EndpointDescriptor,
    PeerClient,
    PeerDescriptor,
    PeerDirectory,
    PeerHeartbeat,
    PeerIdentity,
    make_envelope,
)
from elesim_protocol.dds_transport import DiscoveredPeer, peer_node_key, ros_name_component


class _Bus:
    def __init__(self) -> None:
        self.nodes: dict[str, _Node] = {}
        self.boot = 0

    def factory(self, descriptor: EndpointDescriptor, **_kwargs: object) -> "_Node":
        self.boot += 1
        node = _Node(self, descriptor, f"boot-{self.boot}")
        self.nodes[descriptor.endpoint_id] = node
        return node


class _Node:
    def __init__(
        self,
        bus: _Bus,
        descriptor: EndpointDescriptor,
        boot_id: str,
    ) -> None:
        self.bus = bus
        self.identity = PeerIdentity(descriptor.endpoint_id, boot_id)
        self.descriptor = replace(descriptor, instance_id=boot_id)
        self.registered = True
        self.queue: list[tuple[object, PeerIdentity]] = []

    def heartbeat(self, *, force: bool = False) -> None:
        del force

    def transport_ready(self) -> bool:
        return self.registered

    def discover(
        self,
        *,
        role: str = "",
        capability: str = "",
    ) -> tuple[DiscoveredPeer, ...]:
        result = []
        for node in self.bus.nodes.values():
            if node is self:
                continue
            descriptor = node.descriptor
            if role and descriptor.role != role:
                continue
            if capability and capability not in descriptor.capabilities:
                continue
            result.append(self._discovered(node))
        return tuple(result)

    def resolve(self, endpoint_id: str) -> DiscoveredPeer | None:
        node = self.bus.nodes.get(endpoint_id)
        return None if node is None else self._discovered(node)

    def describe(self, identity: PeerIdentity) -> DiscoveredPeer | None:
        node = self.bus.nodes.get(identity.endpoint_id)
        if node is None or node.identity != identity:
            return None
        return self._discovered(node)

    def publish(self, envelope: object, *, motion: bool = False) -> None:
        del motion
        target = self.bus.nodes.get(envelope.target_id)
        if target is None:
            raise DdsTransportError("target unavailable")
        target.queue.append((envelope, self.identity))

    def receive(self, timeout_ms: int = 0):
        del timeout_ms
        while self.queue:
            yield self.queue.pop(0)

    def close(self) -> None:
        self.registered = False
        self.bus.nodes.pop(self.identity.endpoint_id, None)

    @staticmethod
    def _discovered(node: "_Node") -> DiscoveredPeer:
        key = peer_node_key(node.identity.endpoint_id)
        prefix = f"/elesim/v6/peers/{key}/{node.identity.boot_id}"
        return DiscoveredPeer(
            descriptor=node.descriptor,
            identity=node.identity,
            node_key=key,
            service_prefix=prefix,
            topic_prefix=prefix,
        )


def _messages(client: PeerClient) -> list[object]:
    return list(client.receive())


def _restart_overlap_node():
    now = [1.0]
    node = object.__new__(DdsPeerNode)
    node.clock = lambda: now[0]
    node.directory = PeerDirectory(heartbeat_timeout_s=3.5)
    node._wire_descriptors = {}
    node._closed = False
    for boot in ('old', 'new'):
        identity = PeerIdentity('pilot', boot)
        node.directory.announce(PeerDescriptor(identity, role='pilot'), now=now[0])
        node.directory.heartbeat(PeerHeartbeat(identity, 1, 1), now=now[0])
        node._wire_descriptors[identity] = SimpleNamespace(identity=identity)
    return node, now


def test_restart_overlap_makes_exact_peer_unavailable_without_killing_authority_cleanup():
    node, now = _restart_overlap_node()
    old, new = PeerIdentity('pilot', 'old'), PeerIdentity('pilot', 'new')
    assert node.describe(old) is None
    assert node.describe(new) is None
    now[0] = 4.
    node.directory.heartbeat(PeerHeartbeat(new, 1, 2), now=now[0])
    now[0] = 4.6
    assert node.describe(old) is None
    assert node.describe(new).identity == new


def test_publish_to_overlapping_boots_raises_retryable_transport_error_without_selecting_one():
    node, _ = _restart_overlap_node()
    envelope = make_envelope('ack', 'sim', target_id='pilot',
                             payload={'reply_to':'request', 'ok':True, 'reason':''}, seq=1)
    with pytest.raises(DdsTransportError, match='ambiguous'):
        node.publish(envelope)


def test_received_telemetry_preserves_carrier_boot_without_changing_payload_wire_shape():
    bus = _Bus()
    robot = PeerClient(EndpointDescriptor("robot", "robot"), node_factory=bus.factory)
    sim = PeerClient(EndpointDescriptor("sim", "sim"), node_factory=bus.factory)
    robot.send("telemetry", target_id="sim", payload={"q": [-0.1, 0.2, 0.3, -0.3]})
    received = _messages(sim)[0]
    assert received.source_boot_id == robot.node.identity.boot_id
    assert "source_boot_id" not in received.to_dict()


def test_startup_racing_message_waits_for_exact_source_descriptor() -> None:
    now = [10.0]
    node = object.__new__(DdsPeerNode)
    node.clock = lambda: now[0]
    node.settings = SimpleNamespace(heartbeat_timeout_s=3.5)
    node.directory = PeerDirectory(heartbeat_timeout_s=3.5)
    node._inbox = deque()
    node._pending_inbound = deque()
    node._inbox_lock = threading.Lock()

    source = PeerIdentity("pilot-a", "boot-a")
    message = make_envelope(
        "ack",
        source.endpoint_id,
        target_id="robot-a",
        payload={"reply_to": "request-a", "ok": True, "reason": ""},
        seq=1,
    )
    other = PeerIdentity("pilot-a", "boot-b")
    node._defer_inbound(message, source)
    node._defer_inbound(replace(message, seq=2), other)
    assert list(node._inbox) == []

    node.directory.announce(
        PeerDescriptor(source, role="pilot"),
        now=now[0],
    )
    node._release_pending_inbound(source)
    assert not node._inbox, "descriptor alone must not admit startup traffic"
    node.directory.heartbeat(
        PeerHeartbeat(source, descriptor_revision=1, sequence=1),
        now=now[0],
    )
    node._release_pending_inbound(source)
    assert list(node._inbox) == [(message, source)]
    assert [peer for _, peer, _ in node._pending_inbound] == [other]
    node._release_pending_inbound(other)
    assert list(node._inbox) == [(message, source)]
    now[0] = 14.0
    node._expire_pending_inbound(now[0])
    assert list(node._pending_inbound) == []


def test_startup_queue_keeps_only_latest_512_and_never_releases_expired_messages():
    node = object.__new__(DdsPeerNode)
    node.clock = lambda: 10.
    node.settings = SimpleNamespace(heartbeat_timeout_s=3.5)
    node._inbox_lock = threading.Lock()
    node._pending_inbound = deque()
    node._inbox = deque()
    node.directory = PeerDirectory()
    source = PeerIdentity("pilot-a", "boot-a")
    for seq in range(513):
        node._defer_inbound(make_envelope("ack", source.endpoint_id, seq=seq), source)
    assert [msg.seq for msg, _, _ in node._pending_inbound] == list(range(1, 513))

    # Discovery succeeds after the admission window, before periodic cleanup.
    node.clock = lambda: 14.
    node.directory.announce(PeerDescriptor(source, role="pilot"), now=node.clock())
    assert node.directory.heartbeat(PeerHeartbeat(source, 1, 1), now=node.clock())
    node._release_pending_inbound(source)
    assert not node._inbox
    assert not node._pending_inbound


def test_dds_inbox_drops_oldest_item_at_fixed_bound() -> None:
    node = object.__new__(DdsPeerNode)
    node.clock = lambda: 10.0
    node._max_inbox = 2
    node._inbox = deque()
    node._inbox_lock = threading.Lock()
    node._diagnostic_seen = {}

    source = PeerIdentity("pilot-a", "boot-a")
    messages = [
        make_envelope(
            "ack",
            source.endpoint_id,
            target_id="robot-a",
            payload={"reply_to": f"request-{index}"},
            seq=index,
        )
        for index in range(3)
    ]
    for message in messages:
        node._enqueue_inbox((message, source))

    assert len(node._inbox) == 2
    assert [item[0].seq for item in node._inbox] == [1, 2]


def test_dds_receive_caps_one_pump_pass() -> None:
    node = object.__new__(DdsPeerNode)
    node.descriptor = EndpointDescriptor("robot-a", "robot")
    node._inbox = deque()
    node._inbox_lock = threading.Lock()
    node.spin_once = lambda *, timeout_s: None
    source = PeerIdentity("pilot-a", "boot-a")
    for index in range(70):
        node._inbox.append(
            (
                make_envelope(
                    "ack",
                    source.endpoint_id,
                    target_id="robot-a",
                    payload={},
                    seq=index,
                ),
                source,
            )
        )

    assert [message.seq for message, _ in node.receive()] == list(range(64))
    assert [message.seq for message, _ in node.receive()] == list(range(64, 70))


def _callback_burst_node(events,*,expire_ready_generator=False):
    class NoReady(RuntimeError):pass
    node=object.__new__(DdsPeerNode);node._closed=False;node._executor_timeout_errors=(NoReady,)
    node.descriptor = EndpointDescriptor("pilot-a", "pilot")
    node._ready_handler = None
    node._inbox=deque();node._inbox_lock=threading.Lock();pending=deque(events);waits=[];expired=[False]
    class Handler:
        def __init__(self,value):self.value=value
        def __call__(self):
            if self.value is not None:node._inbox.append(self.value)
        def exception(self):return None
    def ready(*,timeout_sec):
        waits.append(timeout_sec)
        if expired[0]:
            expired[0]=False;raise NoReady()
        if not pending:raise NoReady()
        expired[0]=expire_ready_generator
        return Handler(pending.popleft()),None,None
    node._executor=SimpleNamespace(wait_for_ready_callbacks=ready)
    return node,pending,waits


def test_dds_pump_drains_ready_arm_base_pairs_after_a_control_pause():
    # Discovery may precede the coherent pair. All queued callbacks must run
    # before the caller checks sample age again; no extra blocking waits.
    events=[None,('arm-1','sim'),('base-1','sim'),('arm-2','sim'),('base-2','sim')]
    node,pending,waits=_callback_burst_node(events)
    assert list(node.receive(timeout_ms=10))==events[1:]
    assert not pending and waits==[.01,0.,0.,0.,0.,0.,0.]


def test_waiting_for_dds_activity_stages_only_one_task_without_running_it():
    events = [('first', 'sim'), ('second', 'sim')]
    node, pending, waits = _callback_burst_node(events)
    assert node.wait_for_activity(timeout_s=.02)
    assert node.wait_for_activity(timeout_s=.02)
    assert list(pending) == events[1:] and not node._inbox and waits == [.02]
    assert list(node.receive()) == events


def test_received_envelope_with_verified_carrier_boot_is_reused():
    from elesim_protocol import PROTOCOL_VERSION

    bus = _Bus()
    sender = PeerClient(EndpointDescriptor("robot", "robot"), node_factory=bus.factory)
    receiver = PeerClient(EndpointDescriptor("sim", "sim"), node_factory=bus.factory)
    node = object.__new__(DdsPeerNode)
    node.identity = receiver.node.identity
    node.clock = lambda: 1.
    node.directory = SimpleNamespace(resolve=lambda endpoint_id, now: bus.nodes[endpoint_id])
    node._enqueue_inbox = receiver.node.queue.append
    wire = SimpleNamespace(type="telemetry", version=PROTOCOL_VERSION, source_id="robot",
                           source_boot_id=sender.node.identity.boot_id, target_id="sim",
                           target_boot_id=node.identity.boot_id, trace_json="{}", payload_json="{}",
                           seq=1, timestamp=SimpleNamespace(sec=1, nanosec=0), message_id="a", lease_id="")
    node._on_envelope(wire, motion=False)
    message, identity = receiver.node.queue[0]
    assert message.source_boot_id == identity.boot_id == sender.node.identity.boot_id
    assert _messages(receiver)[0] is message
    node.inject_local(message, identity)
    assert not receiver.node.queue[0][0].source_boot_id
    assert _messages(receiver)[0].source_boot_id == identity.boot_id


def test_dds_callback_burst_keeps_the_same_bounded_work_per_pump():
    events=[(i,'sim') for i in range(100)]
    node,pending,waits=_callback_burst_node(events)
    assert list(node.receive(timeout_ms=10))==events[:64]
    assert list(pending) == events[64:]
    assert waits == [.01] + [0.] * 63
    assert list(node.receive()) == events[64:]


def test_discovery_callbacks_consume_the_same_budget_as_messages():
    event = ("arm", "sim")
    node, pending, waits = _callback_burst_node([None] * 64 + [event])
    assert list(node.receive()) == []
    assert len(waits) == 64
    assert list(pending) == [event]
    assert list(node.receive()) == [event]


def test_dds_pump_refreshes_an_exhausted_ready_generator_before_declaring_idle():
    events=[('arm-1','sim'),('base-1','sim'),('arm-2','sim'),('base-2','sim')]
    node,pending,waits=_callback_burst_node(events,expire_ready_generator=True)
    assert list(node.receive(timeout_ms=10))==events
    assert not pending and waits[0]==.01 and all(t==0. for t in waits[1:])


def test_dds_empty_pump_performs_only_the_requested_wait():
    node,pending,waits=_callback_burst_node([])
    assert list(node.receive(timeout_ms=10))==[] and waits==[.01,0.]


def test_idle_recheck_never_consumes_or_replaces_staged_work(monkeypatch):
    from elesim_protocol import dds_transport

    now = [1.]
    monkeypatch.setattr(dds_transport.time, "monotonic", lambda: now[0])
    node, pending, waits = _callback_burst_node([])
    probes = []
    node._idle_probe = SimpleNamespace(empty=lambda: probes.append(True) or not pending)
    node._idle_until = 0.
    assert not node.wait_for_activity(timeout_s=0.)
    assert not node.wait_for_activity(timeout_s=0.)
    assert waits == [0.] and probes == [True]
    now[0] += .011
    assert not node.wait_for_activity(timeout_s=0.)
    assert not node.wait_for_activity(timeout_s=.01)
    assert waits == [0., 0., .01] and probes == [True]
    pending.append(("arm", "sim"))
    assert node.wait_for_activity(timeout_s=0.)
    assert node.wait_for_activity(timeout_s=0.)
    assert len(probes) == 2 and not node._inbox
    assert list(node.receive()) == [("arm", "sim")]


def test_idle_probe_failure_uses_executor_on_same_call():
    def failed():
        raise RuntimeError("secondary wait set unavailable")

    node, pending, waits = _callback_burst_node([("arm", "sim")])
    node._idle_probe = SimpleNamespace(empty=failed)
    node._idle_until = float("inf")
    assert list(node.receive()) == [("arm", "sim")]
    assert node._idle_probe is None
    assert not pending and waits == [0., 0., 0.]


def test_idle_probe_rebuilds_handles_and_detects_services_and_qos():
    from contextlib import nullcontext
    from elesim_protocol.dds_transport import _IdleProbe

    capacities = []
    ready = set()
    bindings = []

    class Event(nullcontext):
        def add_to_wait_set(self, ws):
            bindings.append(self)

    class WaitSet:
        def __init__(self, *args):
            capacities.append(args[:-1])

        def clear_entities(self):
            bindings.clear()

        add_subscription = add_service = staticmethod(bindings.append)

        def wait(self, timeout):
            assert timeout == 0

        def is_ready(self, kind, index):
            return (kind, index) in ready

        def get_ready_entities(self, kind):
            return [1] if kind in ready else []

    probe = object.__new__(_IdleProbe)
    probe._event_type, probe._factory, probe._counts = Event, WaitSet, None
    probe.context = SimpleNamespace(ok=lambda: True, handle=nullcontext())
    node = probe.node = SimpleNamespace(
        timers=[], clients=[], guards=[], subscriptions=[SimpleNamespace(handle=nullcontext())],
        services=[SimpleNamespace(handle=nullcontext())], waitables=[Event()],
    )
    assert probe.empty()
    node.subscriptions[0].handle = nullcontext()
    for kind in ("subscription", "service", ("event", 0)):
        ready.add(kind)
        assert not probe.empty()
        ready.clear()
    assert bindings[0] is node.subscriptions[0].handle
    assert capacities == [(1, 0, 0, 0, 1, 1)]
    node.waitables.append(Event())
    assert probe.empty() and capacities[-1][-1] == 2
    node.waitables.append(object())
    assert not probe.empty()
    node.waitables.clear()
    node.timers.append(object())
    assert not probe.empty()


def test_dds_ready_task_failure_is_not_hidden_by_burst_drain():
    node,_,_=_callback_burst_node([])
    class Handler:
        def __call__(self):pass
        def exception(self):return RuntimeError('callback failed')
    node._executor.wait_for_ready_callbacks=lambda **kwargs:(Handler(),None,None)
    with pytest.raises(RuntimeError,match='callback failed'):list(node.receive())


def test_dds_closed_pump_never_touches_the_executor():
    node,_,waits=_callback_burst_node([]);node._closed=True
    assert list(node.receive())==[] and waits==[]


def test_peer_client_local_reply_queue_uses_max_pending_bound() -> None:
    bus = _Bus()
    client = PeerClient(
        EndpointDescriptor("ui-a", "ui"),
        node_factory=bus.factory,
        max_pending=2,
    )
    for index in range(3):
        client._local_envelope(
            "endpoint_list",
            payload={"index": index},
        )

    assert len(client._local_queue) == 2
    assert [message.payload["index"] for message in client._local_queue] == [1, 2]


def _session_node(role):
    now = [10.0]
    node = object.__new__(DdsPeerNode)
    node.clock = lambda: now[0]
    node.wall_clock = node.clock
    node.identity = PeerIdentity(role + "-a", "boot-" + role)
    node.descriptor = EndpointDescriptor(node.identity.endpoint_id, role)
    node._closed = False
    node._last_announcement_at = node._last_heartbeat_at = now[0]
    node.spin_once = lambda *, timeout_s: False
    node._publishers = {}
    node._pending_opens = deque()
    node._control_qos = object()
    node._RosPeerEnvelope = lambda: SimpleNamespace(timestamp=SimpleNamespace())
    sent, destroyed = [], []
    writer = SimpleNamespace(get_subscription_count=lambda: 0, publish=sent.append)
    node._node = SimpleNamespace(
        create_publisher=lambda carrier, topic, qos: writer,
        destroy_publisher=destroyed.append,
    )
    node.settings = SimpleNamespace(
        heartbeat_timeout_s=3.5,
        security_profile="trusted-network",
        namespace="/elesim/v6",
    )
    node.directory = PeerDirectory(heartbeat_timeout_s=3.5)
    node._wire_descriptors = {}
    node._pending_heartbeats = {}
    node._diagnostic_seen = {}
    node._inbox = deque()
    node._pending_inbound = deque()
    node._inbox_lock = threading.Lock()
    return node, now, writer, sent, destroyed


def _session_descriptor(role, boot=None):
    source = PeerIdentity(role + "-a", boot or "boot-" + role)
    prefix = f"/elesim/v6/peers/{peer_node_key(source.endpoint_id)}/{ros_name_component(source.boot_id)}"
    descriptor = SimpleNamespace(
        protocol_major=6,
        peer=SimpleNamespace(endpoint_id=source.endpoint_id, boot_id=source.boot_id),
        role=role, capabilities=[], streams=[], descriptor_revision=1,
        service_prefix=prefix, topic_prefix=prefix, interface_hash="elesim-v6",
    )
    return descriptor, SimpleNamespace(peer=descriptor.peer, descriptor_revision=1, sequence=1)


def test_heartbeat_waiting_for_descriptor_is_replayed_once_descriptor_arrives() -> None:
    node, now, writer, _, _ = _session_node("ui")
    diagnostics: list[dict[str, object]] = []
    node._diagnostic = lambda _channel, **fields: diagnostics.append(fields)

    source = PeerIdentity("sim-a", "boot-sim")
    descriptor, heartbeat = _session_descriptor("sim")
    waiting = make_envelope("telemetry", source.endpoint_id, target_id="ui-a", seq=1)
    node._defer_inbound(waiting, source)
    node._on_heartbeat(heartbeat)
    assert not node._inbox
    assert node.directory.resolve("sim-a", now=now[0]) is None
    assert any(
        item.get("state") == "heartbeat-before-descriptor" for item in diagnostics
    )

    assert not node._publishers
    node._on_descriptor(descriptor)

    assert node._publishers == {(descriptor.topic_prefix, False): writer}
    assert node.directory.resolve("sim-a", now=now[0]) is not None
    assert any(item.get("state") == "ready" for item in diagnostics)
    assert node._pending_heartbeats == {}
    assert list(node._inbox) == [(waiting, source)]


def test_session_open_waits_for_each_direction_without_blocking_other_traffic():
    ui, _, forward, sent, _ = _session_node("ui")
    sim, _, reverse, _, _ = _session_node("sim")
    for node, other in ((ui, "sim"), (sim, "ui")):
        descriptor, heartbeat = _session_descriptor(other)
        node._on_descriptor(descriptor)
        assert not node._publishers
        node._on_heartbeat(heartbeat)
        assert list(node._publishers) == [(descriptor.topic_prefix, False)]

    opening = make_envelope("open_simulation_session", "ui-a", target_id="sim-a")
    ui.publish(opening)
    ui.heartbeat()
    assert not sent
    forward.get_subscription_count = lambda: 1
    ui.heartbeat()
    ui.heartbeat()
    assert [msg.message_id for msg in sent] == [opening.message_id]
    sim._on_envelope(sent[0], motion=False)
    other = make_envelope("ack", "pilot-a", target_id="sim-a")
    sim.inject_local(other, PeerIdentity("pilot-a", "boot-pilot"))
    assert [msg for msg, _ in sim.receive()] == [other]
    reverse.get_subscription_count = lambda: 1
    sim.heartbeat()
    assert [msg.message_id for msg, _ in sim.receive()] == [opening.message_id]
    sim.heartbeat()
    assert not list(sim.receive())


@pytest.mark.parametrize("stale", ["expired", "overlap", "deadline"])
def test_unmatched_open_is_discarded_before_late_match(stale):
    ui, now, writer, sent, destroyed = _session_node("ui")
    descriptor, heartbeat = _session_descriptor("sim")
    ui._on_descriptor(descriptor)
    ui._on_heartbeat(heartbeat)
    ui.publish(make_envelope("open_simulation_session", "ui-a", target_id="sim-a"))
    if stale == "overlap":
        new, new_heartbeat = _session_descriptor("sim", "another-boot")
        ui._on_descriptor(new)
        ui._on_heartbeat(new_heartbeat)
        assert len(ui._publishers) == 1
    else:
        now[0] += 3.6
        ui._last_announcement_at = ui._last_heartbeat_at = now[0]
        if stale == "deadline":
            heartbeat.sequence += 1
            ui._on_heartbeat(heartbeat)
    writer.get_subscription_count = lambda: 1
    ui.heartbeat()
    assert not sent and not ui._pending_opens
    assert destroyed == ([writer] if stale == "expired" else [])


def test_session_prewarm_skips_pilot_and_unrelated_topic():
    ui, _, _, _, _ = _session_node("ui")
    pilot, beat = _session_descriptor("pilot")
    ui._on_descriptor(pilot)
    ui._on_heartbeat(beat)
    sim, beat = _session_descriptor("sim")
    sim.topic_prefix = pilot.topic_prefix
    ui._on_descriptor(sim)
    ui._on_heartbeat(beat)
    with pytest.raises(DdsTransportError):
        ui.publish(make_envelope("open_simulation_session", "ui-a", target_id="sim-a"))
    assert not ui._publishers


def test_sim_session_writer_failure_preserves_rest_of_batch():
    sim, _, _, _, _ = _session_node("sim")
    def denied(*args):
        raise RuntimeError("not permitted")

    sim._node.create_publisher = denied
    ui, beat = _session_descriptor("ui")
    sim._on_descriptor(ui)
    sim._on_heartbeat(beat)
    sim.inject_local(make_envelope("open_simulation_session", "ui-a", target_id="sim-a"),
                     PeerIdentity("ui-a", "boot-ui"))
    other = make_envelope("ack", "pilot-a", target_id="sim-a")
    sim.inject_local(other, PeerIdentity("pilot-a", "boot-pilot"))
    assert [msg for msg, _ in sim.receive()] == [other]
    assert not sim._pending_opens


def test_unmatched_session_open_limit():
    ui, _, _, sent, _ = _session_node("ui")
    descriptor, beat = _session_descriptor("sim")
    ui._on_descriptor(descriptor)
    ui._on_heartbeat(beat)
    opening = make_envelope("open_simulation_session", "ui-a", target_id="sim-a")
    for _ in range(64):
        ui.publish(opening)
    with pytest.raises(DdsTransportError, match="too many simulation session opens"):
        ui.publish(opening)
    assert len(ui._pending_opens) == 64 and not sent


def test_direct_discovery_motion_lease_and_fenced_command() -> None:
    bus = _Bus()
    pilot = PeerClient(
        EndpointDescriptor("pilot-a", "pilot"),
        node_factory=bus.factory,
    )
    robot = PeerClient(
        EndpointDescriptor("robot-a", "robot", ("motion.arm",)),
        node_factory=bus.factory,
    )

    pilot.send("discover", payload={"role": "robot"})
    endpoint_list = _messages(pilot)
    assert endpoint_list[0].message_type == "endpoint_list"
    assert endpoint_list[0].payload["endpoints"][0]["endpoint_id"] == "robot-a"

    pilot.send("select_target", payload={"target_id": "robot-a"})
    grants = _messages(robot)
    assert [message.message_type for message in grants] == ["lease_granted"]
    lease_id = grants[0].lease_id
    selected = _messages(pilot)
    assert selected[0].message_type == "target_selected"
    assert selected[0].lease_id == lease_id

    pilot.send(
        "motion_command",
        target_id="robot-a",
        payload={"command": "torque_off"},
        lease_id=lease_id,
    )
    motion = _messages(robot)
    assert [message.message_type for message in motion] == ["motion_command"]

    pilot.send("release_target", payload={})
    revoked = _messages(robot)
    assert [message.message_type for message in revoked] == ["lease_revoked"]
    released = _messages(pilot)
    assert [message.message_type for message in released] == ["target_released"]


@pytest.mark.parametrize("role", ["robot", "sim"])
def test_renewal_rejection_recovers_after_missed_revocation(role: str) -> None:
    now = [0.0]
    bus = _Bus()
    pilot = PeerClient(EndpointDescriptor("pilot-a", "pilot"),
                       node_factory=bus.factory, clock=lambda: now[0])
    target = PeerClient(EndpointDescriptor("target-a", role),
                        node_factory=bus.factory, clock=lambda: now[0])
    pilot.send("select_target", payload={"target_id": "target-a"})
    _messages(target)
    old_lease = _messages(pilot)[0].lease_id

    # Expiry while the owner cannot see Pilot: no release reaches it.
    pilot_node = bus.nodes.pop("pilot-a")
    now[0] = 4.0
    target.heartbeat()
    assert [m.message_type for m in _messages(target)] == ["lease_revoked"]
    bus.nodes["pilot-a"] = pilot_node
    pilot.heartbeat()
    assert _messages(target) == []
    replies = _messages(pilot)
    assert [m.message_type for m in replies] == ["error", "target_lost"]
    assert replies[0].payload["reason"].endswith("no_active_lease")
    assert replies[1].lease_id == old_lease
    now[0] = 5.0
    pilot.heartbeat()
    assert target.node.queue == []

    pilot.send("select_target", payload={"target_id": "target-a"})
    _messages(target)
    new_lease = _messages(pilot)[0].lease_id
    assert new_lease != old_lease
    pilot.send("motion_command", target_id="target-a", lease_id=old_lease,
               payload={"command": "torque_off"})
    assert _messages(target) == []
    assert [m.message_type for m in _messages(pilot)] == ["error"]
    pilot.send("motion_command", target_id="target-a", lease_id=new_lease,
               payload={"command": "torque_off"})
    assert [m.message_type for m in _messages(target)] == ["motion_command"]


def test_renewal_errors_are_fenced_and_history_is_bounded() -> None:
    now = [0.0]
    bus = _Bus()
    pilot = PeerClient(EndpointDescriptor("pilot-a", "pilot"), max_pending=2,
                       node_factory=bus.factory, clock=lambda: now[0])
    target = PeerClient(EndpointDescriptor("target-a", "sim"),
                        node_factory=bus.factory, clock=lambda: now[0])
    other = PeerClient(EndpointDescriptor("other", "sim"), node_factory=bus.factory)
    pilot.send("select_target", payload={"target_id": "target-a"})
    _messages(target)
    old_lease = _messages(pilot)[0].lease_id
    renewal_ids = []
    for tick in range(1, 5):
        now[0] = float(tick)
        pilot.heartbeat()
        renewal = target.node.queue[-1][0]
        renewal_ids.append(renewal.message_id)
        _messages(target)
    assert list(pilot._motion_renewals) == renewal_ids[-2:]

    unrelated = make_envelope("error", "target-a", target_id="pilot-a", seq=98,
                              payload={"reply_to": "unrelated", "reason": "rejected"})
    pilot._route_inbound(unrelated, target.node.identity)
    assert pilot._remote_motion.lease_id == old_lease
    error = make_envelope("error", "target-a", target_id="pilot-a",
                          payload={"reply_to": renewal.message_id, "reason": "rejected"}, seq=99)
    for source in (other.node.identity, PeerIdentity("target-a", "old-boot")):
        pilot._route_inbound(error, source)
        assert pilot._remote_motion.lease_id == old_lease
    assert _messages(pilot) == []

    target._motion_authority.revoke(now=now[0])
    pilot.send("select_target", payload={"target_id": "target-a"})
    _messages(target)
    new_lease = _messages(pilot)[0].lease_id
    assert new_lease != old_lease
    # Delayed rejection/release from the right peer still refers to old authority.
    pilot._route_inbound(error, target.node.identity)
    release = make_envelope("target_released", "target-a", target_id="pilot-a",
                            lease_id=old_lease, seq=100,
                            payload={"target_id": "target-a", "reason": "expired"})
    assert pilot._route_inbound(release, target.node.identity) == ()
    assert pilot._route_inbound(replace(release, lease_id=new_lease), other.node.identity) == ()
    assert pilot._remote_motion.lease_id == new_lease
    assert _messages(pilot) == []


def test_sim_owns_ui_session_and_webrtc_signaling_fence() -> None:
    bus = _Bus()
    ui = PeerClient(
        EndpointDescriptor("ui-a", "ui"),
        node_factory=bus.factory,
    )
    sim = PeerClient(
        EndpointDescriptor("sim-a", "sim"),
        node_factory=bus.factory,
    )
    open_payload = {
        "schema_version": 1,
        "request_id": "open-1",
        "sim_id": "sim-a",
        "streams": ["observer"],
    }
    ui.send("open_simulation_session", payload=open_payload)
    local = _messages(sim)
    assert [message.message_type for message in local] == [
        "simulation_session_granted"
    ]
    session_id = local[0].lease_id
    opened = _messages(ui)
    assert opened[0].message_type == "simulation_session_opened"
    assert opened[0].lease_id == session_id

    ui.send(
        "webrtc_signal",
        target_id="sim-a",
        lease_id=session_id,
        payload={
            "schema_version": 1,
            "session_id": session_id,
            "stream": "observer",
            "signal": "offer",
            "sdp": "v=0",
            "type": "offer",
        },
    )
    assert [message.message_type for message in _messages(sim)] == [
        "webrtc_signal"
    ]

    ui.send(
        "close_simulation_session",
        lease_id=session_id,
        payload={
            "schema_version": 1,
            "request_id": "close-1",
            "session_id": session_id,
        },
    )
    assert [message.message_type for message in _messages(sim)] == [
        "simulation_session_revoked"
    ]
    assert [message.message_type for message in _messages(ui)] == [
        "simulation_session_revoked"
    ]


def test_mock_status_extension_is_sent_only_to_capable_protocol_v6_peers() -> None:
    bus = _Bus()
    pilot = PeerClient(EndpointDescriptor("pilot-a", "pilot"), node_factory=bus.factory)
    ui = PeerClient(
        EndpointDescriptor("ui-a", "ui", (CAPABILITY_SIM_MOCK_HUG,)),
        node_factory=bus.factory,
    )
    sim = PeerClient(
        EndpointDescriptor("sim-a", "sim", (CAPABILITY_SIM_MOCK_HUG,)),
        node_factory=bus.factory,
    )
    pilot.send("select_target", payload={"target_id": "sim-a"})
    _messages(sim)
    _messages(pilot)
    ui.send(
        "open_simulation_session",
        payload={
            "schema_version": 1,
            "request_id": "mock-open",
            "sim_id": "sim-a",
            "streams": ["observer"],
        },
    )
    _messages(sim)
    _messages(ui)
    status = {
        "schema_version": 1,
        "epoch": 0,
        "paused": False,
        "speed": 1.0,
        "debug_visible": True,
        "sim_time_s": 0.0,
        "mock_object": {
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
        },
    }

    sim.send("simulation_status", target_id="server", payload=status)

    assert "mock_object" not in _messages(pilot)[0].payload
    assert _messages(ui)[0].payload["mock_object"]["asset_id"] == "box"


@pytest.mark.parametrize("recover", [True, False], ids=["same-boot-recovers", "grace-expired"])
def test_simulation_session_discovery_gap(recover: bool) -> None:
    class Clock:
        now = 0.0

        def __call__(self) -> float:
            return self.now

    clock = Clock()
    bus = _Bus()
    ui = PeerClient(
        EndpointDescriptor("ui-a", "ui"),
        node_factory=bus.factory,
        clock=clock,
    )
    sim = PeerClient(
        EndpointDescriptor("sim-a", "sim"),
        node_factory=bus.factory,
        clock=clock,
    )
    ui.send(
        "open_simulation_session",
        payload={
            "schema_version": 1,
            "request_id": "gap-open",
            "sim_id": "sim-a",
            "streams": ["observer"],
        },
    )
    assert [message.message_type for message in _messages(sim)] == [
        "simulation_session_granted"
    ]
    assert [message.message_type for message in _messages(ui)] == [
        "simulation_session_opened"
    ]

    session_id = ui._remote_session.lease_id
    sim_node = bus.nodes.pop("sim-a")
    clock.now = 1.0
    ui.heartbeat()
    assert _messages(ui) == []

    # The grace interval starts when the UI notices the loss.
    clock.now = 1.0 + ui.simulation_session_grace_s - 0.1
    ui.heartbeat()
    assert _messages(ui) == []
    assert sim._session_authority.active(now=clock.now) is not None
    if recover:
        bus.nodes["sim-a"] = sim_node
    clock.now += 0.2
    ui.heartbeat()
    if recover:
        assert _messages(sim) == []
        assert _messages(ui) == []
        assert ui._remote_session.lease_id == session_id
    else:
        revoked, = _messages(ui)
        assert revoked.message_type == "simulation_session_revoked"
        assert revoked.lease_id == session_id
        assert revoked.payload["reason"] == "sim_peer_lost"
        assert ui._remote_session is None
        ui.heartbeat()
        assert _messages(ui) == []


def test_sim_rejects_session_until_runtime_readiness_gate_opens() -> None:
    bus = _Bus()
    ui = PeerClient(
        EndpointDescriptor("ui-a", "ui"),
        node_factory=bus.factory,
    )
    sim = PeerClient(
        EndpointDescriptor("sim-a", "sim"),
        node_factory=bus.factory,
        simulation_session_ready_provider=lambda: (False, "scene is still building"),
    )

    ui.send(
        "open_simulation_session",
        payload={
            "schema_version": 1,
            "request_id": "open-before-ready",
            "sim_id": "sim-a",
            "streams": ["observer"],
        },
    )

    assert _messages(sim) == []
    errors = _messages(ui)
    assert len(errors) == 1
    assert errors[0].message_type == "error"
    assert "scene is still building" in errors[0].payload["reason"]

    sim.simulation_session_ready_provider = lambda: (True, "ready")
    ui.send(
        "open_simulation_session",
        payload={
            "schema_version": 1,
            "request_id": "open-after-ready",
            "sim_id": "sim-a",
            "streams": ["observer"],
        },
    )
    assert [message.message_type for message in _messages(sim)] == [
        "simulation_session_granted"
    ]


def test_second_pilot_cannot_take_busy_target() -> None:
    bus = _Bus()
    first = PeerClient(
        EndpointDescriptor("pilot-a", "pilot"),
        node_factory=bus.factory,
    )
    second = PeerClient(
        EndpointDescriptor("pilot-b", "pilot"),
        node_factory=bus.factory,
    )
    robot = PeerClient(
        EndpointDescriptor("robot-a", "robot"),
        node_factory=bus.factory,
    )
    first.send("select_target", payload={"target_id": "robot-a"})
    _messages(robot)
    _messages(first)

    second.send("select_target", payload={"target_id": "robot-a"})
    assert _messages(robot) == []
    error = _messages(second)
    assert error[0].message_type == "error"
    assert "unavailable" in error[0].payload["reason"]


@pytest.mark.parametrize("command", ["ports", "torque_on", "torque_off", "estop", "target", "set_motor_tuning", "set_arm_profile"])
def test_one_shot_command_route_and_authority(command):
    bus = _Bus()
    pilot = PeerClient(EndpointDescriptor("pilot-a", "pilot"), node_factory=bus.factory)
    robot = PeerClient(EndpointDescriptor("robot-a", "robot", ("motion.arm",)), node_factory=bus.factory)
    pilot.send("select_target", payload={"target_id": "robot-a"})
    grant, = _messages(robot)
    _messages(pilot)
    routes = []
    publish = pilot.node.publish

    def record(envelope, *, motion=False):
        routes.append(motion)
        publish(envelope, motion=motion)

    pilot.node.publish = record
    payload = {"command": command}
    if command == "target":
        payload["q"] = [0.0] * 4
    if command == "set_arm_profile":
        payload.update(profile="compliant")
    if command == "set_motor_tuning":
        payload.update(motor_id=1, goal_current_ma=300)
    sent = pilot.send("motion_command", target_id="robot-a", lease_id=grant.lease_id, payload=payload)
    assert routes == [command == "target"]
    delivered, = _messages(robot)
    assert delivered.payload == payload
    if command != "estop":
        publish(sent, motion=routes[0])
        assert not _messages(robot)
        assert "stale_sequence" in _messages(pilot)[0].payload["reason"]


@pytest.mark.parametrize("role", ["robot", "sim"])
def test_motor_tuning_delivery_requires_robot(role):
    _check_motion_delivery(role, (), {"command": "set_motor_tuning", "motor_id": 3, "goal_current_ma": 300},
                           None if role == "robot" else "requires a Robot")


@pytest.mark.parametrize("role", ["robot", "sim"])
def test_manual_arm_delivery_requires_robot(role):
    _check_motion_delivery(role, (), {"source": "manual_arm", "q": [-.1, 0., 0., 0.]},
                           None if role == "robot" else "requires a Robot")


def _check_motion_delivery(role, capabilities, body, rejection):
    bus = _Bus()
    pilot = PeerClient(EndpointDescriptor("pilot-a", "pilot"), node_factory=bus.factory)
    target = PeerClient(
        EndpointDescriptor("target-a", role, ("motion.arm", *capabilities)), node_factory=bus.factory,
    )
    pilot.send("select_target", payload={"target_id": "target-a"})
    grant, = _messages(target)
    selected, = _messages(pilot)
    assert grant.message_type == "lease_granted"
    assert selected.message_type == "target_selected"
    assert selected.lease_id == grant.lease_id
    payload = {"command": "target", **body}
    request = pilot.send("motion_command", target_id="target-a", lease_id=grant.lease_id, payload=payload)
    received = _messages(target)
    replies = _messages(pilot)
    if rejection:
        assert received == []
        assert [reply.message_type for reply in replies] == ["error"]
        assert replies[0].payload["reply_to"] == request.message_id
        assert rejection in replies[0].payload["reason"]
    else:
        assert [msg.message_type for msg in received] == ["motion_command"]
        assert received[0].payload == payload
        assert replies == []


@pytest.mark.parametrize("role,capable", [("robot", True), ("sim", False), ("sim", True)])
@pytest.mark.parametrize("capability,body", [
    ("simulation.timed_arm.v1", {"timed_arm": {"id": "path-a", "operation": "start",
                                              "dt_s": .01, "q": [[0.] * 4] * 2}}),
    ("arm.linear-velocity.v1", {"q": [0.] * 4, "linear_velocity_m_s": .003}),
])
def test_sim_only_motion_is_capability_gated_and_never_authorized_on_robot(role, capable, capability, body):
    rejection = None if role == "sim" and capable else "requires a capable Sim motion target"
    _check_motion_delivery(role, (capability,) if capable else (), body, rejection)


@pytest.mark.parametrize("operation,capability,reason", [
    ("start_home", "simulation.timed_home.v1", "timed Home requires"),
    ("start_hug", "simulation.timed_hug.v1", "timed hug requires"),
])
@pytest.mark.parametrize("capable", [False, True], ids=["missing", "advertised"])
def test_specialized_timed_start_requires_its_own_sim_capability(operation, capability, reason, capable):
    caps = ("simulation.timed_arm.v1", capability) if capable else ("simulation.timed_arm.v1",)
    body = {"timed_arm": {"id": "home", "operation": operation, "dt_s": .01, "q": [[0.] * 4] * 2}}
    _check_motion_delivery("sim", caps, body, None if capable else reason)


@pytest.mark.parametrize("operation", ["start", "start_home", "start_hug"])
def test_first_sim_trajectory_uses_lease_channel_and_rejects_late_motion_after_cancel(operation):
    from elesim_protocol.timed_arm import CAPABILITY, HOME_CAPABILITY, HUG_CAPABILITY

    bus = _Bus()
    pilot = PeerClient(EndpointDescriptor("pilot-a", "pilot"), node_factory=bus.factory)
    sim = PeerClient(EndpointDescriptor("sim-a", "sim", ("motion.arm", CAPABILITY, HOME_CAPABILITY,
                                                         HUG_CAPABILITY)), node_factory=bus.factory)
    publish = pilot.node.publish
    routes = []

    def record(message, *, motion=False):
        routes.append("motion" if motion else "control")
        publish(message, motion=motion)

    pilot.node.publish = record
    pilot.send("select_target", payload={"target_id": "sim-a"})
    grant, = _messages(sim)
    selected, = _messages(pilot)
    assert selected.lease_id == grant.lease_id

    def send(**fields):
        return pilot.send("motion_command", target_id="sim-a", lease_id=grant.lease_id,
                          payload={"command": "target", **fields})

    source = {"source": "slider"} if operation == "start_home" else {}
    start = send(**source, timed_arm=dict(id="path", operation=operation, dt_s=.01, q=[[0.] * 4] * 2))
    assert routes == ["control", "control"]
    assert [msg.message_id for msg in _messages(sim)] == [start.message_id]

    # A latest-only keepalive may arrive after the reliable cancellation.
    keepalive = send(**source, timed_arm=dict(id="path", operation="keepalive"))
    cancel = send(**source, timed_arm=dict(id="path", operation="cancel"))
    assert routes[-2:] == ["motion", "control"]
    sim.node.queue.reverse()
    assert [msg.message_id for msg in _messages(sim)] == [cancel.message_id]
    error, = _messages(pilot)
    assert error.payload["reply_to"] == keepalive.message_id
    assert "stale_sequence" in error.payload["reason"]

    slider = send(source="slider", q=[-.1, 0., 0., 0.])
    assert routes[-1] == "motion"
    assert [msg.message_id for msg in _messages(sim)] == [slider.message_id]


def test_arm_profile_is_not_for_sim():
    _check_motion_delivery("sim", (), {"command": "set_arm_profile", "profile": "normal"},
                           "requires a Robot")


@pytest.mark.parametrize("role,capable", [("robot", True), ("robot", False), ("sim", True)])
def test_robot_stream_reliable_and_capability_fenced(role, capable):
    from elesim_protocol.payloads import ARM_STREAM_CAPABILITY

    bus = _Bus()
    pilot = PeerClient(EndpointDescriptor("pilot-a", "pilot"), node_factory=bus.factory)
    caps = ("motion.arm", ARM_STREAM_CAPABILITY) if capable else ("motion.arm",)
    target = PeerClient(EndpointDescriptor("target-a", role, caps), node_factory=bus.factory)
    pilot.send("select_target", payload={"target_id": "target-a"})
    grant, = _messages(target)
    _messages(pilot)
    raw = dict(command="target", source="curobo", q=[-.12, 0., 0., 0.],
               arm_stream=dict(id="run", index=0, count=10, period_us=10000))
    if role != "robot" or not capable:
        with pytest.raises(DdsTransportError, match="capability"):
            pilot.send("motion_command", target_id="target-a", lease_id=grant.lease_id, payload=raw)
        return
    topics = []
    publish = pilot.node.publish

    def record(message, *, motion=False):
        topics.append(motion)
        publish(message, motion=motion)

    pilot.node.publish = record
    pilot.send("motion_command", target_id="target-a", lease_id=grant.lease_id, payload=raw)
    assert topics == [False]
    assert _messages(target)[0].payload == raw


@pytest.mark.parametrize("role,capable", [("robot", True), ("robot", False), ("sim", True)])
def test_planned_path_operations_require_capable_robot_at_both_ends(role, capable):
    from elesim_protocol.payloads import ARM_PATH_CAPABILITY, ARM_STREAM_CAPABILITY

    bus = _Bus()
    pilot = PeerClient(EndpointDescriptor("pilot-a", "pilot"), node_factory=bus.factory)
    caps = ("motion.arm", ARM_PATH_CAPABILITY if capable else ARM_STREAM_CAPABILITY)
    target = PeerClient(EndpointDescriptor("target-a", role, caps), node_factory=bus.factory)
    pilot.send("select_target", payload={"target_id": "target-a"})
    grant, = _messages(target)
    _messages(pilot)
    publish = pilot.node.publish
    routes = []

    def record(message, *, motion=False):
        routes.append(motion)
        publish(message, motion=motion)

    pilot.node.publish = record
    point = [-.12, 0., 0., 0.]
    for operation in (dict(op="chunk", offset=0, count=1, period_us=10000, points=[point]),
                      dict(op="start", start_q=point), dict(op="keepalive")):
        raw = dict(command="target", source="curobo", arm_path=dict(id="run", **operation))
        request = dict(target_id="target-a", lease_id=grant.lease_id, payload=raw)
        if role != "robot" or not capable:
            with pytest.raises(DdsTransportError, match="capability"):
                pilot.send("motion_command", **request)
            assert not routes
            # Bypass the sender's discovery check. The receiver must still refuse.
            publish(pilot._envelope("motion_command", **request))
            assert not _messages(target)
            assert "arm_path requires a capable Robot" in _messages(pilot)[0].payload["reason"]
        else:
            sent = pilot.send("motion_command", **request)
            assert routes.pop() is False
            assert _messages(target)[0].payload == raw
            publish(sent)
            assert not _messages(target)
            assert "stale_sequence" in _messages(pilot)[0].payload["reason"]
