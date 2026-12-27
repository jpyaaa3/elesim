"""Exercise two independent SROS2 installations on a single loopback domain.

Use the production authority, role policies, per-app keystores and peer discovery.
Only synthetic parameter events and peer discovery data are published. The motion
check creates writers without sending samples or opening devices.
"""

from __future__ import annotations

from contextlib import closing
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import uuid

from elesim_connections.security_authority import Sros2Authority
from elesim_connections.security_policy import write_role_policy
from elesim_protocol import DdsRuntimeSettings, EndpointDescriptor, PeerClient


_DOMAIN = 79
_ROLES = ("ui", "pilot", "sim")
_LOOPBACK = """<CycloneDDS><Domain><General><Interfaces>
<NetworkInterface name="lo" multicast="false"/></Interfaces>
<AllowMulticast>false</AllowMulticast></General><Discovery>
<Tag>{tag}</Tag><ParticipantIndex>auto</ParticipantIndex>
<Peers><Peer address="127.0.0.1"/></Peers>
</Discovery></Domain></CycloneDDS>"""


def _prepare(root: Path, system: str):
    endpoints = {role: f"{system}-{role}" for role in _ROLES}
    authority = Sros2Authority(root / system)
    with authority.begin_generation(system, domain_id=_DOMAIN) as generation:
        identities = []
        for role, endpoint in endpoints.items():
            policy = write_role_policy(
                root / "policies" / f"{system}-{role}.xml", system_id=system,
                role=role, endpoint_id=endpoint, endpoints=endpoints,
            )
            identities.append(generation.create_enclave(role, endpoint, policy=policy))
        generation.stage_host_bundle("loopback", identities)
        bundle = generation.publish() / "bundles" / "loopback"
    for identity in identities:
        settings = DdsRuntimeSettings(
            system_id=system, domain_id=_DOMAIN, vendor_config=str(root / "dds.xml"),
            security_profile="sros2", enclave=identity.enclave,
            keystore=str(bundle / "apps" / identity.role / "keystore"),
        )
        yield identity, settings


def _check_motion_writer(node, prefix, role):
    from elesim_interfaces.msg import PeerEnvelope
    from rclpy.impl.implementation_singleton import rclpy_implementation

    # The UI may create a control writer to this same Sim incarnation.
    # Pilot must successfully create the exact writer that UI cannot create.
    topic = f"{prefix}/motion"
    control = node.create_publisher(PeerEnvelope, f"{prefix}/control", 1)
    node.destroy_publisher(control)
    try:
        writer = node.create_publisher(PeerEnvelope, topic, 1)
    except rclpy_implementation.RCLError as exc:
        # Humble's Cyclone RMW rejects the topic itself when the enclave
        # has neither subscribe nor publish rights to that topic.
        if role != "ui" or f"failed to create topic [rt{topic}]" not in str(exc):
            raise
        print(f"{node.get_namespace()} UI motion topic rejected", flush=True)
    else:
        node.destroy_publisher(writer)
        if role != "pilot":
            raise RuntimeError(f"UI unexpectedly allowed to publish {topic}")


def _participant(identity, settings, index, ready):
    os.environ.pop("ROS_SECURITY_ENCLAVE_OVERRIDE", None)
    descriptor = EndpointDescriptor(identity.endpoint_id, identity.role)
    with closing(PeerClient(descriptor, settings=settings)) as peer:
        from rcl_interfaces.msg import ParameterEvent

        node = peer.node._node
        # Both authorities explicitly allow this identical topic. Isolation
        # must hold independently of topic prefixes and ROS domain numbers.
        events = set()
        node.create_subscription(
            ParameterEvent, "/parameter_events",
            lambda msg: events.add(msg.node) if msg.node.startswith("probe-") else None, 16,
        )
        pub = node.create_publisher(ParameterEvent, "/parameter_events", 16)
        marker = ParameterEvent(node=f"probe-{identity.endpoint_id}")
        endpoints = {f"{identity.system_id}-{role}" for role in _ROLES}
        expected = endpoints - {identity.endpoint_id}
        markers = {f"probe-{endpoint}" for endpoint in endpoints}
        deadline = time.monotonic() + 25
        overlap = None
        next_sample = 0.0
        while time.monotonic() < deadline:
            peer.heartbeat()
            if time.monotonic() >= next_sample:
                pub.publish(marker)
                next_sample = time.monotonic() + 0.1
            list(peer.receive(timeout_ms=20))
            discovered = {item.descriptor.endpoint_id for item in peer.node.discover()}
            foreign = {ns for _, ns in node.get_node_names_and_namespaces()
                       if ns != settings.namespace}
            if foreign or events - markers or discovered - expected:
                raise RuntimeError(f"cross-instance traffic: {foreign}, {events}, {discovered}")
            if discovered == expected and events == markers:
                if not ready[index] and identity.role in {"ui", "pilot"}:
                    sim, = peer.node.discover(role="sim")
                    _check_motion_writer(node, sim.topic_prefix, identity.role)
                ready[index] = 1
                if all(ready):
                    if overlap is None:
                        overlap = time.monotonic()
                    elif time.monotonic() - overlap >= 2:
                        return
        raise TimeoutError(f"{identity.endpoint_id} peers={discovered}, markers={events}")


def main() -> None:
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="elesim-isolation-") as directory:
        root = Path(directory)
        (root / "dds.xml").write_text(_LOOPBACK.format(tag=uuid.uuid4().hex))
        participants = [row for system in ("probe_a", "probe_b") for row in _prepare(root, system)]
        ready = ctx.Array("b", len(participants))
        children = []
        try:
            for index, (identity, settings) in enumerate(participants):
                child = ctx.Process(target=_participant, name=identity.endpoint_id,
                                    args=(identity, settings, index, ready))
                child.start()
                children.append(child)
            deadline = time.monotonic() + 40
            while any(child.is_alive() for child in children):
                if time.monotonic() > deadline or any(child.exitcode for child in children):
                    break
                time.sleep(0.1)
            failed = {child.name: child.exitcode for child in children if child.exitcode != 0}
            if failed or not all(ready):
                raise RuntimeError(f"isolation probe failed: {failed}")
        finally:
            for child in children:
                if child.is_alive():
                    child.terminate()
                child.join(timeout=3)
                if child.is_alive():
                    child.kill()
                    child.join()
    print("Two SROS2 authorities, six peers, one domain: discovery, isolation and writer checks passed")


if __name__ == "__main__":
    main()
