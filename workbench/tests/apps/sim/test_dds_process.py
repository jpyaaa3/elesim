"""Sim keeps motion authority in the parent when the DDS node is spawned."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from functools import partial
import multiprocessing as mp
import os
import time

import pytest

from elesim_protocol import (
    DdsRuntimeSettings,
    DdsTransportError,
    EndpointDescriptor,
    PeerClient,
    PeerIdentity,
    SimulationStatusPayload,
    make_envelope,
)
from elesim_protocol.dds_transport import DiscoveredPeer
from elesim_protocol.peer import PeerAmbiguityError
from elesim_sim.dds_process import SimDdsNode, SimDdsUnavailable


_PILOT = PeerIdentity("pilot", "current")
_OLD = PeerIdentity("pilot", "previous")
_SIM = EndpointDescriptor("sim", "sim")


class _Node:
    """An in-child peer with a scripted selection and motion request burst."""

    def __init__(self, descriptor, *, settings, clock, wall_clock, closed=None):
        self.settings = settings or DdsRuntimeSettings()
        self.closed = closed
        self.identity = PeerIdentity(descriptor.endpoint_id, f"boot-{os.getpid()}")
        self.descriptor = replace(descriptor, instance_id=self.identity.boot_id)
        self.pilot = DiscoveredPeer(
            descriptor=EndpointDescriptor("pilot", "pilot", instance_id=_PILOT.boot_id),
            identity=_PILOT, node_key="pilot", topic_prefix="/test", service_prefix="/test",
        )
        self.pending = [(make_envelope(
            "select_target", "pilot", target_id="sim", seq=1, payload={"target_id": "sim"}
        ), _PILOT)]

    def describe(self, source):
        return self.pilot if source == _PILOT else None

    def resolve(self, endpoint_id):
        if endpoint_id == "pilot":
            raise PeerAmbiguityError(endpoint_id, (_PILOT, _OLD))
        return None

    def heartbeat(self, *, force=False):
        pass

    def _diagnostic(self, *args, **kwargs):
        pass

    def receive(self, timeout_ms=0):
        pending, self.pending = self.pending, []
        yield from pending

    def publish(self, envelope, *, motion=False):
        if envelope.target_id != "pilot":
            raise DdsTransportError("no active target")
        if envelope.message_type == "target_selected":
            command = make_envelope(
                "motion_command", "pilot", target_id="sim", seq=2,
                lease_id=envelope.lease_id, payload={"command": "torque_off"},
            )
            self.pending.extend([
                (replace(command, seq=99), _OLD),
                (replace(command, lease_id=envelope.lease_id + "-wrong"), _PILOT),
                (command, _PILOT),
                (command, _PILOT),
            ])

    def close(self):
        if self.closed is not None:
            self.closed.set()


class _Clock:
    now = 0.0

    def __call__(self):
        return self.now


class _StalledNode(_Node):
    def heartbeat(self, *, force=False):
        time.sleep(10)


class _ExitOnAck(_Node):
    def discover(self, **_):
        return ()

    def publish(self, envelope, *, motion=False):
        if envelope.message_type == "target_selected":
            self.pending.append((make_envelope(
                "motion_command", "pilot", target_id="sim", seq=2, lease_id=envelope.lease_id,
                payload={"command": "target", "go2_vel": [0.12, 0.0, 0.0]},
            ), _PILOT))
        elif envelope.message_type == "ack":
            os._exit(8)


def _exit_during_startup(*args, **kwargs):
    os._exit(7)


def test_sim_dds_startup_exit_does_not_leave_a_transport():
    before = {p.pid for p in mp.active_children()}
    with pytest.raises(SimDdsUnavailable):
        SimDdsNode(_SIM, node_factory=_exit_during_startup)
    assert {p.pid for p in mp.active_children()} <= before


def test_sim_parent_rejects_another_boot_wrong_token_and_replayed_sequence():
    closed = mp.get_context("spawn").Event()
    clock = _Clock()
    transport = partial(SimDdsNode, node_factory=partial(_Node, closed=closed))
    client = PeerClient(_SIM, node_factory=transport, clock=clock)
    pid = client.node._process.pid
    try:
        assert client.registered and pid != os.getpid()
        assert client.descriptor.instance_id == client.node.identity.boot_id == f"boot-{pid}"
        grant, = client.receive()
        assert grant.message_type == "lease_granted"
        command, = client.receive()
        assert command.message_type == "motion_command" and command.seq == 2
        assert command.lease_id == grant.lease_id
        assert command.source_boot_id == _PILOT.boot_id
        # Only the parent clock advances. The DDS child cannot extend ownership.
        clock.now += 4.0
        client.heartbeat()
        revoked, = client.receive()
        assert revoked.message_type == "lease_revoked"
        assert revoked.lease_id == grant.lease_id
        assert revoked.payload["reason"] == "lease_expired"
    finally:
        client.close()
        client.node.close()
    assert closed.is_set()
    assert pid not in {p.pid for p in mp.active_children()}


def test_sim_restart_overlap_and_retryable_send_failure_preserve_transport():
    with closing(SimDdsNode(_SIM, node_factory=_Node)) as node:
        with pytest.raises(PeerAmbiguityError) as overlap:
            node.resolve("pilot")
        assert overlap.value.endpoint_id == "pilot"
        assert overlap.value.candidates == (_PILOT, _OLD)
        with pytest.raises(DdsTransportError, match="no active target"):
            node.publish(make_envelope("ack", "sim", target_id="unknown"))
        assert node.describe(_PILOT).identity == _PILOT
        assert node.describe(_OLD) is None


@pytest.mark.parametrize("stall", [False, True], ids=["child-exit", "child-stalled"])
def test_sim_lost_transport_is_terminal_and_child_is_reaped(stall):
    node = SimDdsNode(_SIM, node_factory=_StalledNode if stall else _Node)
    pid = node._process.pid
    try:
        if not stall:
            node._process.terminate()
            node._process.join(timeout=2)
            assert not node._process.is_alive()
        with pytest.raises(SimDdsUnavailable):
            node.heartbeat(force=True)
        with pytest.raises(SimDdsUnavailable):
            list(node.receive())
    finally:
        node.close()
        node.close()
    assert not node.registered
    assert pid not in {p.pid for p in mp.active_children()}


def test_sim_endpoint_revokes_motion_on_transport_exit_during_ack(monkeypatch):
    from elesim_protocol import SimMappingConfig
    from elesim_sim.control_state import SimulationStateSource
    from elesim_sim.endpoint import SimEndpoint

    state = SimulationStateSource(SimMappingConfig())
    revoked_velocities = []
    revoke = state.revoke_control

    def record_revoke():
        revoked_velocities.append(state.go2_vel())
        revoke()

    monkeypatch.setattr(state, "revoke_control", record_revoke)
    endpoint = SimEndpoint(
        endpoint_id="sim", state=state, streams={},
        endpoint_factory=partial(PeerClient, node_factory=partial(SimDdsNode, node_factory=_ExitOnAck)),
    )
    before = {p.pid for p in mp.active_children()}
    try:
        endpoint.start()
        endpoint.thread.join(timeout=4)
        assert not endpoint.thread.is_alive()
        assert revoked_velocities[-1] == (0.12, 0.0, 0.0)
        assert state.go2_vel() == (0.0, 0.0, 0.0)
        assert not endpoint.active_lease and not endpoint.pilot_id
        assert not endpoint.ready.is_set()
        with pytest.raises(SimDdsUnavailable):
            endpoint.publish_simulation_status(SimulationStatusPayload(
                epoch=1, paused=True, speed=1., debug_visible=False, sim_time_s=0.,
            ))
        assert {p.pid for p in mp.active_children()} <= before
    finally:
        endpoint.close()


@pytest.mark.parametrize("budget,ready_after,expected", [(0., 2, False), (.01, 2, True), (.01, 100, False)])
def test_wsl_wait_is_bounded_and_stages_at_most_one_callback(monkeypatch, budget, ready_after, expected):
    from types import SimpleNamespace
    from elesim_sim import dds_process

    elapsed = 0.
    probes = []

    def sleep(delay):
        nonlocal elapsed
        assert 0 < delay <= .002
        elapsed += delay

    def probe(self, *, timeout_s):
        probes.append(timeout_s)
        return len(probes) >= ready_after

    monkeypatch.setattr(dds_process, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    monkeypatch.setattr(dds_process.DdsPeerNode, "wait_for_activity", probe)
    node = object.__new__(dds_process._WslPeerNode)
    assert node.wait_for_activity(timeout_s=budget) is expected
    assert probes and not any(probes)
    assert elapsed == pytest.approx(.002 if expected else budget)
    if expected or not budget:
        assert len(probes) == (ready_after if expected else 1)
