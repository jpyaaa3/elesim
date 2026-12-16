"""Exercise Sim's spawned DDS transport and parent-owned lease on loopback."""

from __future__ import annotations

from contextlib import closing
import multiprocessing as mp
from pathlib import Path
import tempfile
import time
import uuid

from elesim_protocol import (
    CAPABILITY_MOTION_ARM,
    DdsRuntimeSettings,
    EndpointDescriptor,
    PeerClient,
    PeerIdentity,
)
from elesim_sim.dds_process import SimDdsNode


_LOOPBACK = """<CycloneDDS><Domain><General><Interfaces>
<NetworkInterface name="lo" multicast="false"/></Interfaces>
<AllowMulticast>false</AllowMulticast></General><Discovery>
<ParticipantIndex>auto</ParticipantIndex><Peers><Peer address="127.0.0.1"/></Peers>
</Discovery></Domain></CycloneDDS>"""


def _exercise(sim: PeerClient, pilot: PeerClient) -> None:
    incoming, replies = [], []
    sim_id, pilot_id = sim.node.identity, pilot.node.identity

    def until(stage, ready, retry=None):
        deadline = time.monotonic() + 12.0
        next_attempt = 0.0
        while time.monotonic() < deadline:
            now = time.monotonic()
            if retry is not None and now >= next_attempt:
                retry()
                next_attempt = now + 0.3
            sim.heartbeat()
            incoming.extend(sim.receive(timeout_ms=10))
            pilot.heartbeat()
            replies.extend(pilot.receive(timeout_ms=10))
            if ready():
                return
        raise RuntimeError(f"Sim DDS loopback timed out during {stage}")

    def events(messages, kind):
        return [m for m in messages if m.message_type == kind]

    def rejected(request_id, reason):
        return any(
            m.payload["reply_to"] == request_id and m.payload["reason"].endswith(reason)
            for m in events(replies, "error")
        )

    until("discovery", lambda: pilot.has_peer("sim-probe") and sim.has_peer("pilot-probe"))
    assert pilot.node.resolve("sim-probe").identity == sim_id
    assert sim.node.describe(pilot_id).identity == pilot_id
    assert sim.node.describe(PeerIdentity("pilot-probe", "old-boot")) is None
    assert not incoming, "discovery alone granted authority"

    until("lease", lambda: events(replies, "target_selected"),
          lambda: pilot.send("select_target", payload={"target_id": "sim-probe"}))
    grants = events(incoming, "lease_granted")
    assert len(grants) == 1
    selected = events(replies, "target_selected")[-1]
    assert selected.source_boot_id == sim_id.boot_id
    lease = grants[0].lease_id
    assert lease and lease == selected.lease_id

    def command(token):
        return pilot.send("motion_command", target_id="sim-probe", lease_id=token,
                          payload={"command": "torque_off"})

    # The first volatile motion writer can take time to match. Confirm explicit
    # rejection by the lease owner before testing delivery on this reader.
    wrong = []
    until("wrong token", lambda: any(rejected(i, "token_mismatch") for i in wrong),
          lambda: wrong.append(command(lease + "-wrong").message_id))
    assert not events(incoming, "motion_command")
    sent = command(lease)
    until("authorized command", lambda: events(incoming, "motion_command"))
    accepted, = events(incoming, "motion_command")
    assert (accepted.source_id, accepted.source_boot_id) == (pilot_id.endpoint_id, pilot_id.boot_id)
    assert accepted.seq == sent.seq and accepted.lease_id == lease
    assert accepted.message_id == sent.message_id and accepted.payload == sent.payload

    pilot.node.publish(sent, motion=True)
    until("sequence replay", lambda: rejected(sent.message_id, "stale_sequence"))
    assert events(incoming, "motion_command") == [accepted]
    telemetry = {"sim_step_count": 11, "q": [-0.1, 0.0, 0.0, 0.0], "q_source": "simulated"}
    sim.send("telemetry", target_id="pilot-probe", lease_id=lease, payload=telemetry)
    until("telemetry", lambda: events(replies, "telemetry"))
    feedback, = events(replies, "telemetry")
    assert feedback.source_boot_id == sim_id.boot_id and feedback.lease_id == lease
    assert feedback.payload == telemetry
    pilot.send("release_target", payload={})
    until("release", lambda: events(replies, "target_released"))
    revoked, = events(incoming, "lease_revoked")
    assert revoked.lease_id == lease
    stale = command(lease)
    until("post-release command", lambda: rejected(stale.message_id, "no_active_lease"))
    assert events(incoming, "motion_command") == [accepted]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="elesim-sim-dds-") as temp:
        vendor = Path(temp) / "cyclonedds.xml"
        vendor.write_text(_LOOPBACK)
        settings = DdsRuntimeSettings(
            system_id="sim_dds_" + uuid.uuid4().hex[:12], domain_id=173, vendor_config=str(vendor)
        )
        with closing(PeerClient(
            EndpointDescriptor("pilot-probe", "pilot"), settings=settings,
        )) as pilot, closing(PeerClient(
            EndpointDescriptor("sim-probe", "sim", (CAPABILITY_MOTION_ARM,)),
            settings=settings, node_factory=SimDdsNode,
        )) as sim:
            pid = sim.node._process.pid
            _exercise(sim, pilot)
        assert pid not in {p.pid for p in mp.active_children()}
    print("Sim DDS loopback passed boot, lease, command, replay, telemetry and release checks")


if __name__ == "__main__":
    main()
