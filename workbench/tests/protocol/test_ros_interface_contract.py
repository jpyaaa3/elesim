from __future__ import annotations

import re
from xml.etree import ElementTree
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
INTERFACES = ROOT / "payload" / "runtime" / "common" / "elesim_interfaces"


def test_ros_interface_package_declares_all_phase_one_surfaces() -> None:
    expected = {
        "msg/EndpointDescriptor.msg",
        "msg/EndpointHeartbeat.msg",
        "msg/EncodedRgbdFrame.msg",
        "msg/LeaseFence.msg",
        "msg/LidarScan.msg",
        "msg/MotionAck.msg",
        "msg/MotionCommand.msg",
        "msg/MotionLease.msg",
        "msg/OperatorView.msg",
        "msg/PeerEnvelope.msg",
        "msg/RgbdFrame.msg",
        "msg/SimulationSession.msg",
        "msg/SimulationStatus.msg",
        "msg/Telemetry.msg",
        "srv/AcquireMotionLease.srv",
        "srv/NegotiateWebRtc.srv",
        "srv/OpenSimulationSession.srv",
        "srv/OperatorCommand.srv",
        "srv/RenewMotionLease.srv",
        "action/RunOperatorWorkflow.action",
    }
    cmake = (INTERFACES / "CMakeLists.txt").read_text(encoding="utf-8")

    assert expected <= set(re.findall(r'"((?:msg|srv|action)/[^"]+)"', cmake))
    package = ElementTree.parse(INTERFACES / "package.xml")
    assert package.findtext("name") == "elesim_interfaces"
    assert "rosidl_interface_packages" in [node.text for node in package.findall("member_of_group")]


def test_peer_envelope_exports_exact_wire_bounds() -> None:
    source = (INTERFACES / "msg/PeerEnvelope.msg").read_text(encoding="utf-8")

    declarations = [" ".join(line.split("#", 1)[0].split()) for line in source.splitlines()]
    assert [line for line in declarations if line] == [
        "uint16 PROTOCOL_MAJOR=6",
        "uint16 MAX_MESSAGE_ID_CHARS=128",
        "uint16 MAX_TYPE_CHARS=64",
        "uint16 MAX_PEER_ID_CHARS=128",
        "uint16 MAX_BOOT_ID_CHARS=128",
        "uint16 MAX_LEASE_ID_CHARS=128",
        "uint32 MAX_PAYLOAD_JSON_CHARS=1048576",
        "uint32 MAX_TRACE_JSON_CHARS=16384",
        "uint16 version",
        "string<=128 message_id",
        "string<=64 type",
        "string<=128 source_id",
        "string<=128 source_boot_id",
        "string<=128 target_id",
        "string<=128 target_boot_id",
        "uint64 seq",
        "builtin_interfaces/Time timestamp",
        "string<=128 lease_id",
        "string<=1048576 payload_json",
        "string<=16384 trace_json",
    ]
