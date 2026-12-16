from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from elesim_robot.config import SafetyConfig
from elesim_robot.go2.config import Go2HardwareConfig
from elesim_robot.go2.odom_parser import OdomSample
from elesim_robot.go2.unitree_bridge_daemon import (
    _apply_unitree_environment,
    _ensure_workspace_environment,
    _notify_systemd_ready,
    _source_workspace_environment,
)
from elesim_robot.go2.unitree_ipc import (
    MAX_REMEMBERED_CLIENT_BOOTS,
    UnitreeBridgeServer,
    UnitreeIpcClient,
)
from elesim_robot.go2.unitree_ipc_protocol import (
    MAX_PACKET_BYTES,
    UnitreeIpcProtocolError,
    decode_packet,
    encode_packet,
    new_boot_id,
    peer_credentials,
    sample_from_payload,
)


class FakeBackend:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.stopped = threading.Event()
        self.velocities: list[tuple[float, float, float, float]] = []
        self.poses: list[str] = []
        self.obstacles: list[bool] = []
        self.sample = OdomSample(
            pos=(1.0, 2.0, 3.0),
            rpy=(0.1, 0.2, 0.3),
            lin_vel_body=(0.4, 0.0, 0.0),
            ang_vel_body=(0.0, 0.0, 0.1),
            timestamp_s=123.5,
        )

    def start(self) -> None:
        self.started.set()

    def stop(self) -> None:
        self.stopped.set()

    def set_velocity(self, vx: float, vy: float, wz: float) -> None:
        self.velocities.append((float(vx), float(vy), float(wz), time.monotonic()))

    def tick_cmd(self, _now: float | None = None) -> None:
        return

    def latest_state(self) -> OdomSample:
        return self.sample

    def call_sport_pose(self, pose: str) -> None:
        self.poses.append(str(pose))

    def set_obstacles_avoid(self, enabled: bool) -> None:
        self.obstacles.append(bool(enabled))


def _wait(predicate, *, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition did not become true before timeout")


def _wait_for_listener(socket_path: Path) -> None:
    def accepts_connections() -> bool:
        if not socket_path.exists():
            return False
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        probe.settimeout(0.05)
        try:
            probe.connect(str(socket_path))
            return True
        except OSError:
            return False
        finally:
            probe.close()

    # bind(2) creates the pathname before listen(2) completes.  Probe the
    # actual listener so tests do not race a busy thread at startup.
    _wait(accepts_connections)


def _settings(socket_path: Path, *, deadman: float = 0.2):
    config = Go2HardwareConfig(
        enabled=True,
        network_interface="unitree0",
        ros_domain_id=1,
        ipc_socket_path=str(socket_path),
        ipc_heartbeat_interval_s=min(0.03, deadman / 2.0),
        cmd_hz=50.0,
    )
    safety = replace(SafetyConfig(), command_deadman_s=deadman)
    return config, safety


def _start_server(socket_path: Path, *, deadman: float = 0.2):
    config, safety = _settings(socket_path, deadman=deadman)
    backend = FakeBackend()
    stop = threading.Event()
    server = UnitreeBridgeServer(
        config,
        safety,
        backend,
        expected_client_uid=os.getuid(),
    )
    thread = threading.Thread(target=server.serve_forever, args=(stop,), daemon=True)
    thread.start()

    _wait_for_listener(socket_path)
    return config, safety, backend, stop, thread


def _stop_server(stop: threading.Event, thread: threading.Thread) -> None:
    stop.set()
    thread.join(timeout=1.0)
    assert not thread.is_alive()


def test_packet_contract_is_versioned_bounded_and_finite() -> None:
    boot = new_boot_id()
    encoded = encode_packet(
        "command",
        boot,
        7,
        {"name": "stop"},
        sent_monotonic_s=1.25,
    )
    packet = decode_packet(encoded)
    assert (packet.boot_id, packet.seq, packet.payload) == (boot, 7, {"name": "stop"})

    wire = json.loads(encoded)
    assert wire["version"] == 2
    for version in (True, 1, 3):
        wire["version"] = version
        with pytest.raises(UnitreeIpcProtocolError, match="protocol version"):
            decode_packet(json.dumps(wire).encode())
    with pytest.raises(UnitreeIpcProtocolError, match="size limit"):
        decode_packet(encoded, truncated=True)
    with pytest.raises(UnitreeIpcProtocolError, match="size limit"):
        decode_packet(b"x" * (MAX_PACKET_BYTES + 1))

    with pytest.raises(UnitreeIpcProtocolError, match="byte limit"):
        encode_packet(
            "error",
            boot,
            8,
            {"reason": "x" * MAX_PACKET_BYTES},
            sent_monotonic_s=1.5,
        )
    with pytest.raises(UnitreeIpcProtocolError, match="finite JSON"):
        encode_packet(
            "command",
            boot,
            9,
            {"name": "set_velocity", "vx": float("nan")},
            sent_monotonic_s=2.0,
        )


def test_so_peercred_reads_the_connected_local_process() -> None:
    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        assert peer_credentials(left).uid == os.getuid()
        assert peer_credentials(right).pid == os.getpid()
    finally:
        left.close()
        right.close()


@patch.dict(os.environ)
def test_unitree_daemon_binds_cyclonedds_to_only_its_configured_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    security_keys = (
        "ROS_SECURITY_ENABLE",
        "ROS_SECURITY_STRATEGY",
        "ROS_SECURITY_KEYSTORE",
        "ROS_SECURITY_ENCLAVE_OVERRIDE",
        "ROS_SECURITY_ROOT_DIRECTORY",
    )
    for key in security_keys:
        monkeypatch.setenv(key, "/private/robot")
    monkeypatch.setenv("ELESIM_DDS_STATIC_PEERS", "100.64.0.1")

    _apply_unitree_environment(interface="unitree&lan", domain_id=17)

    assert os.environ["RMW_IMPLEMENTATION"] == "rmw_cyclonedds_cpp"
    assert os.environ["ROS_DOMAIN_ID"] == "17"
    assert os.environ["ROS_LOCALHOST_ONLY"] == "0"
    assert 'name="unitree&amp;lan"' in os.environ["CYCLONEDDS_URI"]
    assert not set(security_keys).intersection(os.environ)
    assert "ELESIM_DDS_STATIC_PEERS" not in os.environ


@patch.dict(os.environ)
def test_unitree_daemon_sources_the_configured_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = tmp_path / "install/setup.bash"
    setup.parent.mkdir()
    setup.write_text("export UNITREE_TEST_PREFIX=/unitree/overlay\n", encoding="utf-8")
    monkeypatch.delenv("UNITREE_TEST_PREFIX", raising=False)

    _source_workspace_environment(str(tmp_path))

    assert os.environ["UNITREE_TEST_PREFIX"] == "/unitree/overlay"


@patch.dict(os.environ)
def test_unitree_workspace_environment_is_reexeced_for_native_loader_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = tmp_path / "install/setup.bash"
    setup.parent.mkdir()
    setup.write_text("export LD_LIBRARY_PATH=/unitree/lib\n", encoding="utf-8")
    config = tmp_path / "robot.yaml"
    config.write_text("schema_version: 4\n", encoding="utf-8")
    monkeypatch.delenv("ELESIM_UNITREE_WORKSPACE_READY", raising=False)
    captured: dict[str, object] = {}

    def fake_execve(executable: str, argv: list[str], environment: dict[str, str]) -> None:
        captured.update(executable=executable, argv=argv, environment=environment)

    monkeypatch.setattr(os, "execve", fake_execve)
    _ensure_workspace_environment(str(tmp_path), config_path=str(config))

    environment = captured["environment"]
    assert isinstance(environment, dict)
    assert environment["LD_LIBRARY_PATH"] == "/unitree/lib"
    assert environment["ELESIM_UNITREE_WORKSPACE_READY"] == str(setup)
    assert captured["argv"][-2:] == ["--config", str(config)]


@patch.dict(os.environ)
def test_unitree_workspace_sources_colcon_scripts_with_unset_optional_variables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = tmp_path / "install/setup.bash"
    setup.parent.mkdir()
    setup.write_text(
        'export UNITREE_TEST_PREFIX="${UNITREE_TEST_OPTIONAL_PREFIX}/overlay"\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("UNITREE_TEST_OPTIONAL_PREFIX", raising=False)
    monkeypatch.delenv("UNITREE_TEST_PREFIX", raising=False)

    _source_workspace_environment(str(tmp_path))

    assert os.environ["UNITREE_TEST_PREFIX"] == "/overlay"


def test_unitree_workspace_source_failure_is_not_hidden_by_environment_dump(
    tmp_path: Path,
) -> None:
    setup = tmp_path / "install/setup.bash"
    setup.parent.mkdir()
    setup.write_text("return 42\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="failed to source Unitree workspace"):
        _source_workspace_environment(str(tmp_path))


def test_systemd_ready_notification_uses_the_notify_socket(monkeypatch) -> None:
    with tempfile.TemporaryDirectory(prefix="elesim-notify-", dir="/tmp") as directory:
        address = str(Path(directory) / "notify.sock")
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
            receiver.bind(address)
            receiver.settimeout(1.0)
            monkeypatch.setenv("NOTIFY_SOCKET", address)
            _notify_systemd_ready()
            assert receiver.recv(128) == b"READY=1"


def test_ready_notification_is_optional_outside_systemd(monkeypatch) -> None:
    monkeypatch.delenv("NOTIFY_SOCKET", raising=False)
    _notify_systemd_ready()


def test_arm_only_daemon_reports_ready_without_starting_unitree(monkeypatch) -> None:
    from types import SimpleNamespace
    from elesim_robot.go2 import unitree_bridge_daemon as daemon

    events = []
    class Stopping:
        def wait(self, _timeout):
            events.append("wait")
            return True

    monkeypatch.setattr(sys, "argv", ["bridge", "--config", "/unused.yaml"])
    monkeypatch.setattr(daemon.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(daemon.threading, "Event", Stopping)
    monkeypatch.setattr(daemon, "load_config", lambda _path: SimpleNamespace(
        use_go2=False, go2=SimpleNamespace(is_active=lambda **_kwargs: False),
    ))
    monkeypatch.setattr(daemon, "_notify_systemd_ready", lambda: events.append("ready"))
    daemon._run()
    assert events == ["ready", "wait"]


def test_bridge_reports_ready_only_after_backend_start_and_listen(tmp_path) -> None:
    config, safety = _settings(tmp_path / "bridge.sock")
    release = threading.Event()
    ready = threading.Event()
    stop = threading.Event()

    class DelayedBackend(FakeBackend):
        def start(self):
            super().start()
            assert release.wait(5.0)

    backend = DelayedBackend()
    def on_ready():
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as probe:
            probe.connect(config.ipc_socket_path)
        ready.set()

    server = UnitreeBridgeServer(
        config, safety, backend, expected_client_uid=os.getuid(), on_ready=on_ready,
    )
    thread = threading.Thread(target=server.serve_forever, args=(stop,), daemon=True)
    thread.start()
    try:
        assert backend.started.wait(1.0)
        assert not ready.is_set()
        assert not Path(config.ipc_socket_path).exists()
        release.set()
        assert ready.wait(2.0)
    finally:
        release.set()
        _stop_server(stop, thread)


def test_backend_start_failure_does_not_report_ready(tmp_path) -> None:
    config, safety = _settings(tmp_path / "bridge.sock")
    ready = threading.Event()
    class FailedBackend(FakeBackend):
        def start(self):
            raise RuntimeError("backend start failed")

    server = UnitreeBridgeServer(
        config, safety, FailedBackend(), expected_client_uid=os.getuid(),
        on_ready=ready.set,
    )
    with pytest.raises(RuntimeError, match="backend start failed"):
        server.serve_forever()
    assert not ready.is_set()
    assert not Path(config.ipc_socket_path).exists()


def test_client_server_commands_and_latest_only_telemetry(tmp_path: Path) -> None:
    path = tmp_path / "bridge.sock"
    config, safety, backend, stop, thread = _start_server(path)
    client = UnitreeIpcClient(config, safety, expected_server_uid=os.getuid())
    try:
        client.start()
        client.set_velocity(0.2, -0.1, 0.3)
        client.call_sport_pose("stand")
        client.set_obstacles_avoid(True)
        _wait(lambda: any(item[:3] == (0.2, -0.1, 0.3) for item in backend.velocities))
        _wait(lambda: bool(backend.poses and backend.obstacles))
        _wait(
            lambda: (client.tick_cmd() is None and client.latest_state() is not None),
            timeout=1.0,
        )
        sample = client.latest_state()
        assert sample is not None
        assert sample.pos == (1.0, 2.0, 3.0)
        assert backend.poses == ["stand_up"]
        assert backend.obstacles == [True]
    finally:
        client.stop()
        _stop_server(stop, thread)
    assert not path.exists()


def test_telemetry_is_one_latest_reply_per_inbound_batch(tmp_path: Path) -> None:
    path = tmp_path / "bridge.sock"
    config, _safety, backend, stop, thread = _start_server(path, deadman=1.0)
    raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    raw.settimeout(0.5)
    boot = new_boot_id()
    try:
        raw.connect(str(path))
        assert decode_packet(raw.recv(MAX_PACKET_BYTES)).kind == "hello"
        raw.sendall(encode_packet("hello", boot, 0, {}, sent_monotonic_s=1.0))
        assert decode_packet(raw.recv(MAX_PACKET_BYTES)).kind == "telemetry"

        for timestamp in range(10):
            backend.sample = replace(backend.sample, timestamp_s=200.0 + timestamp)
            time.sleep(0.01)
        raw.setblocking(False)
        with pytest.raises(BlockingIOError):
            raw.recv(MAX_PACKET_BYTES)

        backend.sample = replace(backend.sample, timestamp_s=999.0)
        raw.settimeout(0.5)
        raw.sendall(
            encode_packet("heartbeat", boot, 1, {}, sent_monotonic_s=2.0)
        )
        packet = decode_packet(raw.recv(MAX_PACKET_BYTES))
        assert packet.kind == "telemetry"
        assert sample_from_payload(packet.payload["sample"]).timestamp_s == 999.0
    finally:
        raw.close()
        _stop_server(stop, thread)


def test_remembered_client_boots_are_bounded(tmp_path: Path) -> None:
    config, safety = _settings(tmp_path / "unused.sock")
    server = UnitreeBridgeServer(
        config,
        safety,
        FakeBackend(),
        expected_client_uid=os.getuid(),
    )
    boots = [new_boot_id() for _index in range(MAX_REMEMBERED_CLIENT_BOOTS + 7)]
    for boot in boots:
        server._remember_client_boot(boot)

    assert len(server._seen_client_boots) == MAX_REMEMBERED_CLIENT_BOOTS
    assert boots[0] not in server._seen_client_boots
    assert boots[-1] in server._seen_client_boots


def test_missing_keepalive_stops_motion_within_deadman_plus_one_tick(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bridge.sock"
    deadman = 0.12
    config, safety, backend, stop, thread = _start_server(path, deadman=deadman)
    client = UnitreeIpcClient(config, safety, expected_server_uid=os.getuid())
    try:
        client.start()
        # Leave the socket open while actually stopping the client's automatic
        # keepalive; an otherwise idle client now sends these autonomously.
        client._heartbeat_stop.set()
        client._heartbeat_thread.join(timeout=0.2)
        assert not client._heartbeat_thread.is_alive()
        client.set_velocity(0.2, 0.0, 0.0)
        _wait(lambda: any(item[:3] == (0.2, 0.0, 0.0) for item in backend.velocities))
        moving_at = next(
            item[3] for item in backend.velocities if item[:3] == (0.2, 0.0, 0.0)
        )
        _wait(lambda: backend.velocities[-1][:3] == (0.0, 0.0, 0.0))
        stopped_at = backend.velocities[-1][3]
        assert stopped_at - moving_at <= deadman + (1.0 / config.cmd_hz) + 0.04
    finally:
        client.stop()
        _stop_server(stop, thread)


def test_client_disconnect_stops_motion(tmp_path: Path) -> None:
    path = tmp_path / "bridge.sock"
    config, safety, backend, stop, thread = _start_server(path)
    client = UnitreeIpcClient(config, safety, expected_server_uid=os.getuid())
    try:
        client.start()
        client.set_velocity(0.2, 0.0, 0.0)
        _wait(lambda: any(item[:3] == (0.2, 0.0, 0.0) for item in backend.velocities))
        client.stop()
        _wait(lambda: backend.velocities[-1][:3] == (0.0, 0.0, 0.0))
    finally:
        client.stop()
        _stop_server(stop, thread)


def test_server_rejects_unexpected_peer_uid(tmp_path: Path) -> None:
    path = tmp_path / "bridge.sock"
    config, safety = _settings(path)
    backend = FakeBackend()
    stop = threading.Event()
    server = UnitreeBridgeServer(
        config,
        safety,
        backend,
        expected_client_uid=os.getuid() + 1,
    )
    thread = threading.Thread(target=server.serve_forever, args=(stop,), daemon=True)
    thread.start()
    _wait_for_listener(path)
    raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    raw.settimeout(0.5)
    try:
        raw.connect(str(path))
        assert raw.recv(MAX_PACKET_BYTES) == b""
    finally:
        raw.close()
        _stop_server(stop, thread)


def test_client_rejects_nonfinite_and_out_of_range_velocity(tmp_path: Path) -> None:
    config, safety = _settings(tmp_path / "unused.sock")
    client = UnitreeIpcClient(config, safety, expected_server_uid=os.getuid())
    with pytest.raises(UnitreeIpcProtocolError, match="finite"):
        client.set_velocity(float("nan"), 0.0, 0.0)
    with pytest.raises(UnitreeIpcProtocolError, match="exceeds"):
        client.set_velocity(safety.max_go2_vx_m_s + 0.1, 0.0, 0.0)


@pytest.mark.parametrize("fault", ["replay", "parse"])
def test_stale_replay_and_parse_fault_fail_safe(tmp_path: Path, fault: str) -> None:
    path = tmp_path / f"{fault}.sock"
    config, _safety, backend, stop, thread = _start_server(path, deadman=5.0)
    raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    raw.settimeout(1.0)
    try:
        raw.connect(str(path))
        assert decode_packet(raw.recv(MAX_PACKET_BYTES)).kind == "hello"
        boot = new_boot_id()
        raw.sendall(encode_packet("hello", boot, 0, {}, sent_monotonic_s=1.0))
        assert decode_packet(raw.recv(MAX_PACKET_BYTES)).kind == "telemetry"
        command = encode_packet(
            "command",
            boot,
            1,
            {"name": "set_velocity", "vx": 0.2, "vy": 0.0, "wz": 0.0},
            sent_monotonic_s=1.1,
        )
        raw.sendall(command)
        _wait(lambda: any(item[:3] == (0.2, 0.0, 0.0) for item in backend.velocities))
        assert decode_packet(raw.recv(MAX_PACKET_BYTES)).kind == "telemetry"
        raw.sendall(command if fault == "replay" else b"{")
        # A later keepalive timeout must not satisfy the packet rejection check.
        assert raw.recv(MAX_PACKET_BYTES) == b"", fault
        _wait(lambda: backend.velocities[-1][:3] == (0.0, 0.0, 0.0))
    finally:
        raw.close()
        _stop_server(stop, thread)


def test_client_boot_identity_cannot_be_replayed_after_reconnect(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bridge.sock"
    _config, _safety, _backend, stop, thread = _start_server(path)
    boot = new_boot_id()

    def connect_and_read_hello() -> socket.socket:
        raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        raw.settimeout(0.5)
        raw.connect(str(path))
        assert decode_packet(raw.recv(MAX_PACKET_BYTES)).kind == "hello"
        return raw

    first = connect_and_read_hello()
    first.sendall(encode_packet("hello", boot, 0, {}, sent_monotonic_s=1.0))
    assert decode_packet(first.recv(MAX_PACKET_BYTES)).kind == "telemetry"
    first.close()
    second = connect_and_read_hello()
    try:
        second.sendall(encode_packet("hello", boot, 0, {}, sent_monotonic_s=2.0))
        assert second.recv(MAX_PACKET_BYTES) == b""
    finally:
        second.close()
        _stop_server(stop, thread)


def test_robot_main_import_does_not_load_unitree_or_create_a_ros_context() -> None:
    source_root = str(Path(__file__).resolve().parents[1])
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        item for item in (source_root, environment.get("PYTHONPATH", "")) if item
    )
    code = (
        "import sys; import elesim_robot.main; "
        "assert 'elesim_robot.go2.unitree_ros2_bridge' not in sys.modules; "
        "assert 'elesim_robot.go2.unitree_bridge_daemon' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert result.returncode == 0, result.stderr


def test_heartbeat_does_not_refresh_old_pose(tmp_path):
    from elesim_robot.go2.unitree_ipc_protocol import sample_to_payload
    cfg, safety = _settings(tmp_path/"bridge.sock")
    now = [100.]
    client = UnitreeIpcClient(cfg, safety, clock=lambda: now[0])
    client._server_boot_id = new_boot_id()
    packet = decode_packet(encode_packet("telemetry", client._server_boot_id, 1,
        {"sample": sample_to_payload(FakeBackend().sample)}, sent_monotonic_s=now[0]))
    client._handle_server_packet(packet)
    assert client.latest_state().pos == (1., 2., 3.)
    now[0] += cfg.pose_timeout_s + .01
    assert client.latest_state() is None
