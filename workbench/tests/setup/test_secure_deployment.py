from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

import elesim_connections.secure_deployment as secure_deployment
from elesim_connections.connection_manager import (
    ConnectionTopology,
    DdsEndpoint,
    DdsGraphSettings,
    DeploymentUnit,
    ManagedHost,
    RoleAssignment,
    SshEndpoint,
)
from elesim_connections.secure_deployment import (
    GenerationRollout,
    HostActivationState,
    HostKeyVerificationError,
    InstalledElesimLifecycle,
    LocalHostOperations,
    ParamikoConnector,
    RemoteCapabilities,
    RemoteCommandError,
    RemoteCommandResult,
    RolloutError,
    RuntimeLaunchOptions,
    ScopedInstanceNotRegisteredError,
    SecurityBundle,
    SecurityFile,
    SshHostOperations,
    TopologyRollout,
    _command_timeout,
    _lifecycle_command,
    _managed_turn_from_state,
    _LocalSession,
    _ParamikoProxySocket,
    _ParamikoSession,
    ssh_sha256_fingerprint,
)


FINGERPRINT = "SHA256:" + "A" * 43
SCOPED_INSTALL = "11111111-1111-4111-8111-111111111111"
SCOPED_PROJECT = "elesim-runtime-11111111111141118111111111111111"


@pytest.fixture
def direct_ssh_socket(monkeypatch: pytest.MonkeyPatch):
    connection = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr("elesim_setup.credentials._open_direct_ssh_connection", lambda *_a, **_k: connection)
    return connection


@pytest.fixture
def unavailable_direct_ssh(monkeypatch: pytest.MonkeyPatch):
    def unavailable(*_args, **_kwargs):
        raise OSError("direct route unavailable")
    monkeypatch.setattr("elesim_setup.credentials._open_direct_ssh_connection", unavailable)


def _scoped_remote_topology(*, install_uuid: str = SCOPED_INSTALL) -> ConnectionTopology:
    project = SCOPED_PROJECT if install_uuid == SCOPED_INSTALL else ""
    return ConnectionTopology(
        "lab",
        "trusted-network",
        (
            ManagedHost(
                "laptop",
                True,
                DdsEndpoint("100.64.0.1", "tailscale0"),
                None,
                (RoleAssignment("ui", "ui-main"),),
            ),
            ManagedHost(
                "server",
                False,
                DdsEndpoint("100.64.0.2", "tailscale0"),
                _ssh(),
                units=(
                    DeploymentUnit(
                        "runtime",
                        (RoleAssignment("sim", "sim-main"),),
                        install_uuid=install_uuid,
                        project=project,
                    ),
                ),
            ),
        ),
        dds_graph=DdsGraphSettings(discovery_mode="static"),
    ).validate()


def test_paramiko_proxy_socket_swallows_established_broken_pipe() -> None:
    class ProxyCommandFailure(Exception):
        pass

    class Process:
        poll = staticmethod(lambda: 0)

    class Proxy:
        process = Process()

        @staticmethod
        def send(_content: bytes) -> int:
            raise ProxyCommandFailure(
                "proxy returned nonzero exit status: Broken pipe"
            )

        @staticmethod
        def close() -> None:
            pass

    proxy = _ParamikoProxySocket(Proxy())
    proxy.mark_established()

    assert proxy.send(b"channel-close") == len(b"channel-close")


def test_paramiko_proxy_socket_does_not_hide_startup_broken_pipe() -> None:
    class ProxyCommandFailure(Exception):
        pass

    class Proxy:
        @staticmethod
        def send(_content: bytes) -> int:
            raise ProxyCommandFailure(
                "proxy returned nonzero exit status: Broken pipe"
            )

        @staticmethod
        def close() -> None:
            pass

    proxy = _ParamikoProxySocket(Proxy())
    with pytest.raises(ProxyCommandFailure, match="Broken pipe"):
        proxy.send(b"kex")


def _ssh(host: str = "server.example", identity: str = "~/.ssh/key") -> SshEndpoint:
    return SshEndpoint(host, 2222, "operator", identity, FINGERPRINT)


def _topology() -> ConnectionTopology:
    return ConnectionTopology(
        "lab",
        "sros2",
        (
            ManagedHost(
                "laptop",
                True,
                DdsEndpoint("100.64.0.1", "tailscale0"),
                None,
                (
                    RoleAssignment("pilot", "pilot-main"),
                    RoleAssignment("ui", "ui-main"),
                ),
            ),
            ManagedHost(
                "server",
                False,
                DdsEndpoint("100.64.0.2", "tailscale0"),
                _ssh(),
                (RoleAssignment("sim", "sim-main"),),
            ),
            ManagedHost(
                "robot",
                False,
                DdsEndpoint("100.64.0.3", "tailscale0"),
                _ssh("robot.example"),
                (RoleAssignment("robot", "robot-main"),),
                install_mode="native",
                jetson=True,
                install_root="/opt/elesim-robot",
                bin_dir="/usr/local/bin",
                lifecycle="systemd",
            ),
        ),
        dds_graph=DdsGraphSettings(discovery_mode="static"),
    ).validate()


def _bundle(host_id: str, generation: str = "g2") -> SecurityBundle:
    roles = {
        "laptop": ("pilot", "ui"),
        "server": ("sim",),
        "robot": ("robot",),
    }[host_id]
    files = [
        SecurityFile("public/identity_ca.cert.pem", b"public", 0o644),
        SecurityFile(f"enclaves/{host_id}/key.pem", b"private", 0o600),
    ]
    for role in roles:
        files.extend(
            (
                SecurityFile(
                    f"apps/{role}/keystore/public/identity_ca.cert.pem",
                    b"public",
                    0o644,
                ),
                SecurityFile(
                    f"apps/{role}/keystore/enclaves/{role}/key.pem",
                    f"{generation}-{role}".encode(),
                    0o600,
                ),
            )
        )
    return SecurityBundle(
        system_id="lab",
        host_id=host_id,
        generation=generation,
        files=tuple(files),
    ).validate()


@pytest.mark.parametrize("host_id", ["laptop", "server"])
def test_scoped_launch_accepts_gui_options_matching_saved_policy(monkeypatch, host_id):
    topology = _scoped_remote_topology()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    monkeypatch.setattr(lifecycle, "_validate_scoped_target", lambda *args, **kwargs: None)
    monkeypatch.setattr(lifecycle, "_scoped_instance_state", lambda *args: {"compute": {"gpu_mode": "inherit", "gpu_device": ""}})
    commands = []

    class Session:
        def run(self, argv, **kwargs):
            commands.append(tuple(argv))
            return RemoteCommandResult(0)

    lifecycle.launch(Session(), topology.host(host_id), RuntimeLaunchOptions(True, "", False))
    assert len(commands) == 1
    assert commands[0][-3:] == ("lab", "up", "--defer-image-cleanup")
    lifecycle.cleanup_after_launch(Session(), topology.host(host_id))
    assert commands[1][-2:] == ("lab", "cleanup-images")


def test_scoped_gpu_form_reads_one_registration_for_both_roles(monkeypatch):
    topology = _scoped_remote_topology()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    host = topology.host("server")
    unit = replace(host.units[0], assignments=(RoleAssignment("pilot", "pilot-main"),
                                               RoleAssignment("sim", "sim-main")))
    host = replace(host, units=(unit,))
    checks = []
    monkeypatch.setattr(lifecycle, "_validate_scoped_target",
                        lambda session, unit, local: checks.append((unit.unit_id, local)))
    state = dict(system_id="lab", viewer=True, compute={"gpu_mode": "cpu"},
                 role_compute={"sim": {"gpu_mode": "specific", "gpu_device": "2"}})
    installed = {"gpu_mode": "inherit"}
    reads = []
    def run(argv, *, check=True):
        if argv[1] == "show":
            return RemoteCommandResult(0, json.dumps({"compute": installed}))
        assert argv[0] == "cat" and argv[1].endswith("/instances/lab/state.json")
        reads.append(argv)
        return RemoteCommandResult(0, json.dumps(state))
    session = SimpleNamespace(run=run)
    policy, errors = lifecycle._gpu_policies(session, host)
    assert not errors and checks == [("runtime", False)] and len(reads) == 1
    assert policy["pilot"]["selected_mode"] == "cpu"
    assert policy["sim"]["viewer"] is True
    assert json.loads(policy["sim"]["selection_scope"]) == ["lab", "server", "runtime", SCOPED_INSTALL]
    assert policy["sim"]["selected_mode"] == "specific" and policy["sim"]["selected_device"] == "2"
    state["role_compute"]["sim"]["gpu_device"] = ""
    with pytest.raises(RuntimeError, match="SIM GPU policy"):
        lifecycle._gpu_policies(session, host)
    state["viewer"] = "false"
    with pytest.raises(RuntimeError, match="invalid Sim Viewer"):
        lifecycle._gpu_policies(session, host)
    state["viewer"] = True
    installed.update(gpu_mode="specific", gpu_device="0")
    fixed, errors = lifecycle._gpu_policies(session, host)
    assert not errors and fixed["sim"]["viewer"] is True
    assert fixed["sim"]["device"] == "0" and "selected_device" not in fixed["sim"]


def test_scoped_launch_rejects_changed_gpu_before_start(monkeypatch):
    topology = _scoped_remote_topology()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    monkeypatch.setattr(lifecycle, "_validate_scoped_target", lambda *args, **kwargs: None)
    monkeypatch.setattr(lifecycle, "_scoped_instance_state", lambda *args: {"compute": {"gpu_mode": "cpu", "gpu_device": ""}})
    with pytest.raises(ValueError, match="selected GPU policy differs"):
        lifecycle.launch(None, topology.host("server"), RuntimeLaunchOptions(True, "", False))


def test_compose_build_and_launch_are_separate_from_security_resume() -> None:
    host = _topology().host("server")

    assert _lifecycle_command(host, action="start") == (
        "/usr/local/bin/elesim-compose",
        "-f",
        "/opt/elesim/containers/compose.yaml",
        "start",
        "sim",
    )
    assert _lifecycle_command(host, action="stop") == (
        "/usr/local/bin/elesim-compose",
        "-f",
        "/opt/elesim/containers/compose.yaml",
        "--progress",
        "quiet",
        "stop",
        "sim",
    )
    assert _lifecycle_command(host, action="build") == (
        "/usr/local/bin/elesim-compose",
        "--progress",
        "plain",
        "-f",
        "/opt/elesim/containers/compose.yaml",
        "build",
        "sim",
    )
    assert _lifecycle_command(host, action="launch") == (
        "/usr/local/bin/elesim-up",
        "--no-build",
        "sim",
    )
    assert _lifecycle_command(
        host, action="start", include_coturn=True
    )[-3:] == ("start", "sim", "coturn")


def test_scoped_lifecycle_routes_through_exact_instance_dispatcher() -> None:
    host = _topology().host("server")
    unit = host.primary_unit
    assert _lifecycle_command(
        unit, action="launch", system_id="lab", scoped=True
    ) == (
        "/usr/local/bin/elesim-instance",
        "lab",
        "up",
        "--no-build",
    )
    assert _lifecycle_command(
        unit, action="stop", system_id="lab", scoped=True
    ) == ("/usr/local/bin/elesim-instance", "lab", "down")
    assert _lifecycle_command(
        unit, action="status", system_id="lab", scoped=True
    ) == ("/usr/local/bin/elesim-instance", "lab", "status")
    assert _lifecycle_command(
        unit, action="logs", system_id="lab", scoped=True
    ) == ("/usr/local/bin/elesim-instance", "lab", "logs")
    with pytest.raises(ValueError, match="immutable published releases"):
        _lifecycle_command(unit, action="build", system_id="lab", scoped=True)
    cpu_override = RuntimeLaunchOptions(
        gpu_inherit=False,
        gpu_device="",
        viewer=False,
    )
    with pytest.raises(ValueError, match="scoped instance lifecycle.*runtime GPU/viewer"):
        _lifecycle_command(
            unit,
            action="launch",
            system_id="lab",
            scoped=True,
            runtime_options=cpu_override,
        )


def test_scoped_lifecycle_requires_system_id() -> None:
    unit = _topology().host("server").primary_unit
    with pytest.raises(ValueError, match="system_id"):
        _lifecycle_command(unit, action="launch", scoped=True)


def test_scoped_remote_lifecycle_binds_authenticated_install_identity() -> None:
    topology = _scoped_remote_topology()

    class Session:
        def __init__(self, payload: str) -> None:
            self.payload = payload
            self.commands: list[tuple[str, ...]] = []

        def run(self, argv, *, check=True):
            values = tuple(str(value) for value in argv)
            self.commands.append(values)
            if values[:2] == ("/usr/local/bin/elesim-net", "identity"):
                return RemoteCommandResult(0, self.payload)
            if values[:2] == ("test", "-L"):
                return RemoteCommandResult(1)
            if values[:2] in {("test", "-e"), ("test", "-x")}:
                return RemoteCommandResult(0)
            return RemoteCommandResult(0)

    identity = json.dumps(
        {
            "schema_version": 1,
            "install_uuid": SCOPED_INSTALL,
            "project": SCOPED_PROJECT,
        }
    )
    session = Session(identity)
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    lifecycle._validate_scoped_target(
        session, topology.host("server").primary_unit, local=False
    )
    assert session.commands[0] == ("/usr/local/bin/elesim-net", "identity")
    assert len(session.commands) == 2
    assert session.commands[1][:3] == ("python3", "-c", secure_deployment._SCOPED_PATHS_PROBE)

    with pytest.raises(RuntimeError, match="identity mismatch"):
        lifecycle._validate_scoped_target(
            Session(identity.replace(SCOPED_INSTALL, "22222222-2222-4222-8222-222222222222")),
            topology.host("server").primary_unit,
            local=False,
        )


def test_scoped_remote_lifecycle_distinguishes_unregistered_instance() -> None:
    topology = _scoped_remote_topology()
    unit = topology.host("server").primary_unit
    identity = json.dumps(
        {
            "schema_version": 1,
            "install_uuid": SCOPED_INSTALL,
            "project": SCOPED_PROJECT,
        }
    )
    class Session:
        def run(self, argv, *, check=True):
            values = tuple(str(value) for value in argv)
            if values[:2] == ("/usr/local/bin/elesim-net", "identity"):
                return RemoteCommandResult(0, identity)
            if values[:2] == ("python3", "-c"):
                return RemoteCommandResult(3)
            return RemoteCommandResult(0)

    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    with pytest.raises(ScopedInstanceNotRegisteredError, match="not registered"):
        lifecycle._validate_scoped_target(Session(), unit, local=False)


@pytest.mark.parametrize("probe_status", [1, 2, 126, 127, 255])
def test_scoped_absence_probe_errors_are_not_unregistered(probe_status):
    topology = _scoped_remote_topology()
    unit = topology.host("server").primary_unit

    class Session:
        def run(self, argv, *, check=True):
            if argv[1] == "identity":
                return RemoteCommandResult(0, json.dumps({
                    "schema_version": 1, "install_uuid": SCOPED_INSTALL,
                    "project": SCOPED_PROJECT,
                }))
            if argv[:2] == ("python3", "-c"):
                return RemoteCommandResult(probe_status, stderr="probe unavailable")
            return RemoteCommandResult(0)

    with pytest.raises(RemoteCommandError, match="probe unavailable"):
        InstalledElesimLifecycle(topology, scoped=True)._validate_scoped_target(
            Session(), unit,
        )


def test_scoped_path_probe_checks_registration_and_wrapper_paths(tmp_path):
    parent = tmp_path / "instances"
    target = parent / "lab"
    bin_dir = tmp_path / "bin"
    entrypoint = bin_dir / "elesim-instance"
    bin_dir.mkdir()
    entrypoint.touch()
    entrypoint.chmod(0o700)

    def probe():
        return subprocess.run(
            [sys.executable, "-c", secure_deployment._SCOPED_PATHS_PROBE,
             str(tmp_path), str(bin_dir), str(target)],
            capture_output=True, text=True,
        )

    assert probe().returncode == 1  # A missing parent is a broken installation.
    parent.mkdir()
    assert probe().returncode == 3
    if os.geteuid() != 0:
        parent.chmod(0)
        try:
            denied = probe()
            assert denied.returncode == 1
            assert "PermissionError" in denied.stderr
        finally:
            parent.chmod(0o700)
    target.symlink_to(parent / "missing")
    linked = probe()
    assert linked.returncode == 1 and "is a symlink" in linked.stderr
    target.unlink()

    (target / "bin").mkdir(parents=True)
    (target / "state.json").touch()
    (tmp_path / "containers").mkdir()
    (tmp_path / "containers" / "compose.instances.yaml").touch()
    for name in ("up", "down", "status", "logs"):
        wrapper = target / "bin" / name
        wrapper.touch()
        wrapper.chmod(0o700)

    assert probe().returncode == 0
    (target / "bin" / "up").chmod(0o600)
    blocked = probe()
    assert blocked.returncode == 1 and "not executable" in blocked.stderr


def test_scoped_status_preserves_running_native_unit_when_runtime_unregistered(monkeypatch):
    topology = _scoped_remote_topology()
    host = topology.host("server")
    robot = DeploymentUnit(
        "robot-native", (RoleAssignment("robot", "robot-main"),),
        install_mode="native", lifecycle="systemd",
        install_uuid=SCOPED_INSTALL, install_root="/opt/elesim-robot",
        bin_dir="/opt/elesim-robot/bin",
    )
    runtime = replace(host.primary_unit, assignments=(RoleAssignment("pilot", "pilot-main"),))
    host = replace(host, units=(runtime, robot), jetson=True)
    topology = replace(topology, hosts=(topology.host("laptop"), host)).validate()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)

    def validate(session, unit, **kwargs):
        if unit.install_mode == "container":
            raise ScopedInstanceNotRegisteredError("missing runtime instance")

    monkeypatch.setattr(lifecycle, "_validate_scoped_target", validate)
    monkeypatch.setattr(lifecycle, "_gpu_policies", lambda *args: ({}, []))
    monkeypatch.setattr(lifecycle, "_gpu_devices", lambda *args: [])

    class Session:
        def run(self, argv, **kwargs):
            if argv[:5] == ("python3", "-I", "-B", "-S", "-c"):
                return RemoteCommandResult(0, "legacy\n")
            assert argv[:4] == ("sudo", "-n", "systemctl", "is-active")
            return RemoteCommandResult(0, "active\n")

    status = lifecycle.status(Session(), host)
    assert status["state"] == "degraded"
    assert status["running_roles"] == ["robot"]
    assert status["registered"] is False
    assert status["units"]["runtime"]["state"] == "unregistered"
    assert status["units"]["robot-native"]["state"] == "running"
    def unavailable(*args):
        raise RuntimeError("Pilot GPU policy lookup failed")
    monkeypatch.setattr(lifecycle, "_gpu_policies", unavailable)
    status = lifecycle.status(Session(), host)
    assert status["state"] == "degraded" and status["running_roles"] == ["robot"]
    assert status["units"]["runtime"]["state"] == "unregistered"
    assert status["inventory_ready"] is False
    assert status["gpu_policy_error"] == "Pilot GPU policy lookup failed"
    with pytest.raises(RuntimeError, match="Pilot GPU policy lookup failed"):
        lifecycle.runtime_inventory(Session(), host)


def test_status_after_runtime_preflight_reuses_scoped_target_validation(
    monkeypatch,
) -> None:
    topology = _scoped_remote_topology()
    host = topology.host("server")
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    monkeypatch.setattr(
        lifecycle,
        "_validate_scoped_target",
        lambda *_args, **_kwargs: pytest.fail(
            "same-job preflight already checked scoped identity and paths"
        ),
    )
    monkeypatch.setattr(
        lifecycle,
        "_gpu_policies",
        lambda *_args: pytest.fail("start guard does not need GPU inventory"),
    )
    monkeypatch.setattr(
        lifecycle,
        "_gpu_devices",
        lambda *_args: pytest.fail("start guard does not need GPU inventory"),
    )
    monkeypatch.setattr(
        lifecycle,
        "_scoped_instance_state",
        lambda *_args: {"system_id": "lab", "turn": {"mode": "none"}},
    )

    class Session:
        def __init__(self) -> None:
            self.commands = []

        def run(self, argv, *, check=True):
            command = tuple(str(value) for value in argv)
            self.commands.append(command)
            if command[:3] == ("/usr/local/bin/elesim-instance", "lab", "status"):
                return RemoteCommandResult(0, "sim\n")
            return RemoteCommandResult(0)

    session = Session()
    status = lifecycle.status_after_runtime_preflight(session, host)

    assert status["state"] == "running"
    assert "gpu_policy" not in status
    assert "gpu_devices" not in status
    assert any(
        command[:3] == ("/usr/local/bin/elesim-instance", "lab", "status")
        for command in session.commands
    )


def test_scoped_remote_lifecycle_rejects_unenrolled_legacy_unit() -> None:
    topology = _scoped_remote_topology()
    unit = topology.host("server").primary_unit
    unbound = replace(unit, install_uuid="", project="")
    host = replace(topology.host("server"), units=(unbound,))
    topology = replace(topology, hosts=(topology.host("laptop"), host)).validate()
    with pytest.raises(RuntimeError, match="no enrolled install UUID"):
        InstalledElesimLifecycle(topology, scoped=True)._validate_scoped_target(
            object(), unbound, local=False
        )


def test_scoped_native_lifecycle_binds_authenticated_install_identity() -> None:
    base = _topology()
    robot_host = base.host("robot")
    robot_unit = replace(
        robot_host.primary_unit,
        install_uuid=SCOPED_INSTALL,
        install_root="/opt/elesim-robot",
        bin_dir="/usr/local/bin",
    )
    robot_host = replace(robot_host, units=(robot_unit,))
    topology = replace(
        base,
        hosts=tuple(robot_host if host.host_id == "robot" else host for host in base.hosts),
    ).validate()

    class Session:
        def __init__(self, payload: str, exit_status: int = 0) -> None:
            self.payload = payload
            self.exit_status = exit_status

        def run(self, argv, *, check=True):
            assert tuple(argv) == ("/usr/local/bin/elesim-net", "identity")
            return RemoteCommandResult(self.exit_status, self.payload)

    identity = json.dumps(
        {
            "schema_version": 1,
            "install_mode": "native",
            "install_uuid": SCOPED_INSTALL,
            "prefix": "/opt/elesim-robot",
            "bin_dir": "/usr/local/bin",
        }
    )
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    lifecycle._validate_scoped_target(Session(identity), robot_unit, local=False)

    with pytest.raises(RemoteCommandError, match="identity"):
        lifecycle._validate_scoped_target(Session("", exit_status=1), robot_unit, local=False)

    with pytest.raises(RuntimeError, match="identity is invalid"):
        lifecycle._validate_scoped_target(Session("{}"), robot_unit, local=False)


def test_scoped_installed_lifecycle_validates_and_uses_instance_commands() -> None:
    topology = ConnectionTopology(
        "lab",
        "trusted-network",
        (
            ManagedHost(
                "server",
                True,
                DdsEndpoint("100.64.0.2", "tailscale0"),
                None,
                (RoleAssignment("sim", "sim-main"),),
            ),
        ),
    ).validate()

    class ScopedSession:
        def __init__(self) -> None:
            self.commands = []

        def run(self, argv, *, check=True):
            values = tuple(argv)
            self.commands.append((values, check))
            if values[:2] == ("test", "-L"):
                return RemoteCommandResult(1)
            if values[:2] in {
                ("test", "-e"),
                ("test", "-x"),
                ("test", "-w"),
            }:
                return RemoteCommandResult(0)
            if values[:2] == ("/usr/local/bin/elesim-net", "show"):
                return RemoteCommandResult(
                    0,
                    json.dumps(
                        {
                            "roles": ["sim"],
                            "assigned_roles": ["sim"],
                            "prefix": "/opt/elesim",
                            "bin_dir": "/usr/local/bin",
                            "install_mode": "container",
                            "dds": {},
                        }
                    ),
                )
            if values[0].endswith("elesim-instance") and values[2] == "status":
                return RemoteCommandResult(0, "sim\n")
            return RemoteCommandResult(0)

    session = ScopedSession()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    host = topology.local_host
    lifecycle.stop(session, host, host.roles)
    lifecycle.start(session, host, host.roles)
    lifecycle.launch(session, host)
    assert [
        command
        for command, _check in session.commands
        if command and command[0].split("/")[-1] in {"elesim", "elesim-instance"}
    ] == [
        ("/usr/local/bin/elesim-instance", "lab", "down"),
        ("/usr/local/bin/elesim-instance", "lab", "up", "--no-build"),
        ("/usr/local/bin/elesim-instance", "lab", "up", "--defer-image-cleanup"),
    ]


def test_scoped_lifecycle_rejects_legacy_configuration_and_restore() -> None:
    topology = _scoped_remote_topology()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)

    with pytest.raises(RuntimeError, match="install-wide configuration"):
        lifecycle.configure(
            object(),
            topology.host("server"),
            None,
            PurePosixPath("/opt/elesim/security"),
        )
    with pytest.raises(RuntimeError, match="configuration rollback"):
        lifecycle.restore(
            object(),
            topology.host("server"),
            {"dds": {}, "network": {}},
        )


def test_scoped_security_upload_failure_cleans_only_exact_staging_generation() -> None:
    topology = _scoped_remote_topology()
    host = topology.host("server")
    unit = host.primary_unit

    class FailingUploadSession(FakeSession):
        def upload_bytes(self, path, content, mode) -> None:
            if len(self.uploads) == 1:
                raise RuntimeError("injected upload failure")
            super().upload_bytes(path, content, mode)

    session = FailingUploadSession()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    lifecycle.scoped_identity = lambda _session, _unit: {  # type: ignore[method-assign]
        "install_uuid": SCOPED_INSTALL
    }
    instance = SimpleNamespace(
        system_id="lab",
        security_generation="g2",
        release_key="a" * 64,
        domain_id=0,
        rmw_implementation="rmw_cyclonedds_cpp",
        discovery_mode="static",
        static_peers=(),
        interface="tailscale0",
        security_profile="sros2",
        endpoints=(SimpleNamespace(role="sim", endpoint_id="sim-main"),),
    )

    with pytest.raises(RuntimeError, match="injected upload failure"):
        lifecycle.register_scoped_instance(
            session,
            host,
            unit,
            instance,
            object(),
            _bundle("server"),
        )

    assert session.commands[-1][0] == (
        "/usr/local/bin/elesim-register",
        "cleanup-staging",
        "--system",
        "lab",
        "--security-generation",
        "g2",
    )
    assert all("rm" not in command for command, _check in session.commands)


def test_runtime_launch_options_are_bounded_and_use_normal_runtime_launcher() -> None:
    host = _topology().host("server")
    options = RuntimeLaunchOptions.from_payload(
        {"gpu_inherit": True, "gpu_device": "3", "viewer": True}
    )
    assert options is not None
    assert options.launcher_flags() == (
        "--cuda-visible-devices",
        "3",
        "--view",
    )
    assert _lifecycle_command(host, action="launch", runtime_options=options) == (
        "/usr/local/bin/elesim-up",
        "--no-build",
        "--cuda-visible-devices",
        "3",
        "--view",
        "sim",
    )
    assert _lifecycle_command(
        host,
        action="launch",
        runtime_options=options,
        viewer_user="operator",
    ) == (
        "/usr/local/bin/elesim-up",
        "--no-build",
        "--cuda-visible-devices",
        "3",
        "--view",
        "--viewer-user",
        "operator",
        "sim",
    )
    with pytest.raises(ValueError, match="viewer SSH user"):
        _lifecycle_command(
            host,
            action="launch",
            runtime_options=options,
            viewer_user="operator;id",
        )
    with pytest.raises(ValueError, match="gpu_device"):
        RuntimeLaunchOptions.from_payload(
            {"gpu_inherit": True, "gpu_device": "gpu0", "viewer": False}
        )
    with pytest.raises(ValueError, match="unsupported fields"):
        RuntimeLaunchOptions.from_payload(
            {"gpu_inherit": False, "gpu_device": "", "viewer": False, "env": {}}
        )


def test_runtime_launch_options_keep_free_distinct_from_cpu_override() -> None:
    free = RuntimeLaunchOptions.from_payload(
        {
            "pilot_gpu_inherit": True,
            "pilot_gpu_device": "",
            "sim_gpu_inherit": True,
            "sim_gpu_device": "",
            "viewer": False,
        }
    )
    cpu = RuntimeLaunchOptions.from_payload(
        {
            "pilot_gpu_inherit": False,
            "pilot_gpu_device": "",
            "sim_gpu_inherit": False,
            "sim_gpu_device": "",
            "viewer": False,
        }
    )
    assert free is not None and cpu is not None
    assert free.role_values("sim") == (True, "")
    assert free.launcher_flags(("sim",)) == ()
    assert cpu.role_values("sim") == (False, "")
    assert cpu.launcher_flags(("sim",)) == ("--cuda-visible-devices", "")


def test_role_specific_runtime_launch_options_select_the_unit_role() -> None:
    options = RuntimeLaunchOptions.from_payload(
        {
            "pilot_gpu_inherit": False,
            "pilot_gpu_device": "",
            "sim_gpu_inherit": True,
            "sim_gpu_device": "GPU-abc123",
            "viewer": False,
        }
    )
    assert options is not None
    assert options.role_values("pilot") == (False, "")
    assert options.role_values("sim") == (True, "GPU-abc123")
    assert options.launcher_flags(("pilot",)) == (
        "--cuda-visible-devices",
        "",
    )
    assert options.launcher_flags(("sim",)) == (
        "--cuda-visible-devices",
        "GPU-abc123",
    )


def test_viewer_launch_flag_is_scoped_to_the_sim_unit() -> None:
    topology = _topology()
    options = RuntimeLaunchOptions(True, "2", True)
    session = FakeSession()

    InstalledElesimLifecycle(topology).launch(
        session,
        topology.host("laptop"),
        options,
    )

    command = session.commands[-1][0]
    assert command[:4] == (
        "/usr/local/bin/elesim-up",
        "--no-build",
        "--cuda-visible-devices",
        "2",
    )
    assert "--view" not in command


def test_remote_viewer_launch_uses_the_ssh_account_for_display_selection() -> None:
    topology = _topology()
    options = RuntimeLaunchOptions(True, "2", True)
    session = FakeSession()

    InstalledElesimLifecycle(topology).launch(
        session,
        topology.host("server"),
        options,
        viewer_user=topology.host("server").ssh.user,
    )

    command = session.commands[-1][0]
    assert command[-4:] == ("--view", "--viewer-user", "operator", "sim")


def test_viewer_cleanup_is_scoped_to_the_container_sim_unit() -> None:
    topology = _topology()
    lifecycle = InstalledElesimLifecycle(topology)
    session = FakeSession()

    lifecycle.cleanup_viewer(session, topology.host("server"), ("sim",))

    assert session.commands[-1][0] == (
        "/usr/local/bin/elesim-viewer-cleanup",
    )
    command_count = len(session.commands)
    lifecycle.cleanup_viewer(
        session,
        topology.host("laptop"),
        ("pilot", "ui"),
    )
    assert len(session.commands) == command_count


def test_mixed_host_lifecycle_commands_remain_unit_scoped() -> None:
    host = ManagedHost(
        "jetson",
        False,
        DdsEndpoint("100.64.0.31", "tailscale0"),
        _ssh("jetson.example"),
        jetson=True,
        units=(
            DeploymentUnit(
                "runtime",
                (RoleAssignment("pilot", "pilot-main"), RoleAssignment("ui", "ui-main")),
                install_root="/opt/elesim-runtime",
            ),
            DeploymentUnit(
                "robot-native",
                (RoleAssignment("robot", "robot-main"),),
                install_mode="native",
                install_root="/opt/elesim-robot",
                bin_dir="/opt/elesim-robot/bin",
                lifecycle="systemd",
            ),
        ),
    ).validate()

    runtime = host.runtime_units[0]
    robot = host.robot_units[0]
    assert _lifecycle_command(runtime, action="start")[-3:] == (
        "start",
        "pilot",
        "ui",
    )
    assert _lifecycle_command(runtime, action="build")[-3:] == (
        "build",
        "pilot",
        "ui",
    )
    assert _lifecycle_command(robot, action="start") == (
        "sudo",
        "-n",
        "systemctl",
        "start",
        "elesim-robot.service",
    )


def test_mixed_host_native_view_uses_install_security_root_without_sibling_scope() -> None:
    host = ManagedHost(
        "jetson",
        False,
        DdsEndpoint("100.64.0.31", "tailscale0"),
        _ssh("jetson.example"),
        jetson=True,
        units=(
            DeploymentUnit(
                "runtime",
                (RoleAssignment("pilot", "pilot-main"),),
                install_root="/opt/elesim",
                bin_dir="/usr/local/bin",
            ),
            DeploymentUnit(
                "robot-native",
                (RoleAssignment("robot", "robot-main"),),
                install_mode="native",
                install_root="/opt/elesim-robot",
                bin_dir="/opt/elesim-robot/bin",
                lifecycle="systemd",
            ),
        ),
    ).validate()
    topology = ConnectionTopology(
        "lab",
        "sros2",
        (
            ManagedHost(
                "laptop",
                True,
                DdsEndpoint("100.64.0.30", "tailscale0"),
                None,
                (RoleAssignment("ui", "ui-main"),),
            ),
            host,
        ),
        dds_graph=DdsGraphSettings(discovery_mode="static"),
    ).validate()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    operations = SshHostOperations(
        secure_deployment._UnavailableConnector(), lifecycle, topology
    )
    native = replace(host, units=host.robot_units)

    assert operations._security_root_for(native) == PurePosixPath("/opt/elesim-robot/security")
    assert operations._security_root_for_unit(
        native, native.primary_unit
    ) == PurePosixPath("/opt/elesim-robot/security")
    with pytest.raises(ValueError, match="does not belong"):
        operations._security_root_for_unit(native, host.runtime_units[0])


def test_bundle_manifest_is_bounded_hashed_and_contains_no_payload() -> None:
    bundle = _bundle("server")

    manifest = bundle.manifest()

    assert manifest["host_id"] == "server"
    files = {entry["path"]: entry for entry in manifest["files"]}
    assert len(files) == len(manifest["files"])
    assert set(files) == {item.relative_path for item in bundle.files}
    private_file = files["enclaves/server/key.pem"]
    assert private_file["mode"] == "0600"
    assert private_file["sha256"] == hashlib.sha256(b"private").hexdigest()
    assert b"private" not in bundle.manifest_bytes()


def test_role_scoped_bundle_keeps_only_selected_role_material() -> None:
    bundle = SecurityBundle(
        "lab",
        "jetson",
        "g2",
        (
            SecurityFile("keystore/public/identity_ca.cert.pem", b"public", 0o644),
            SecurityFile("public/legacy_identity_ca.cert.pem", b"legacy", 0o644),
            SecurityFile("keystore/enclaves/elesim/lab/pilot/main/key.pem", b"pilot"),
            SecurityFile("keystore/enclaves/elesim/lab/robot/main/key.pem", b"robot"),
            SecurityFile("apps/pilot/keystore/enclaves/elesim/lab/pilot/main/key.pem", b"pilot"),
            SecurityFile("apps/robot/keystore/enclaves/elesim/lab/robot/main/key.pem", b"robot"),
        ),
    ).validate()

    robot_view = bundle.for_roles(("robot",))

    assert [item.relative_path for item in robot_view.files] == [
        "keystore/public/identity_ca.cert.pem",
        "public/legacy_identity_ca.cert.pem",
        "keystore/enclaves/elesim/lab/robot/main/key.pem",
        "apps/robot/keystore/enclaves/elesim/lab/robot/main/key.pem",
    ]

    pilot_view = bundle.for_roles(("pilot",))
    assert [item.relative_path for item in pilot_view.files] == [
        "keystore/public/identity_ca.cert.pem",
        "public/legacy_identity_ca.cert.pem",
        "keystore/enclaves/elesim/lab/pilot/main/key.pem",
        "apps/pilot/keystore/enclaves/elesim/lab/pilot/main/key.pem",
    ]


def test_authority_export_directory_adapter_skips_the_old_manifest(
    tmp_path: Path,
) -> None:
    exported = tmp_path / "bundle"
    key = exported / "keystore/enclaves/elesim/lab/pilot/main/key.pem"
    key.parent.mkdir(parents=True)
    key.write_bytes(b"role-key")
    key.chmod(0o600)
    (exported / "manifest.json").write_text("{}", encoding="utf-8")

    bundle = SecurityBundle.from_directory(
        system_id="lab", host_id="laptop", generation="g2", root=exported
    )

    assert [file.relative_path for file in bundle.files] == [
        "keystore/enclaves/elesim/lab/pilot/main/key.pem"
    ]


@pytest.mark.parametrize(
    "path, size, reason",
    [
        ("../escape", 1, "path escapes"),
        ("/absolute", 1, "path escapes"),
        ("authority/private/root.pem", 1, "authority private material"),
        ("public/identity_ca.key.pem", 1, "authority private key"),
        ("manifest.json", 1, "generated by the deployment layer"),
        ("large", 1024 * 1024 + 1, "file is too large"),
    ],
)
def test_bundle_rejects_escape_authority_private_and_oversized_files(path, size, reason) -> None:
    file = SecurityFile(path, b"x" * size)
    with pytest.raises(ValueError, match=reason):
        SecurityBundle("lab", "server", "g2", (file,)).validate()


def test_paramiko_connector_uses_pinned_key_and_explicit_identity_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, direct_ssh_socket,
) -> None:
    clients = []

    class Client:
        def __init__(self):
            self.policy = None
            self.arguments = None
            self.closed = False
            clients.append(self)

        def set_missing_host_key_policy(self, policy) -> None:
            self.policy = policy

        def connect(self, **arguments) -> None:
            self.arguments = arguments

        def close(self) -> None:
            self.closed = True

    monkeypatch.setitem(sys.modules, "paramiko", SimpleNamespace(SSHClient=Client))
    identity = tmp_path / "id_ed25519"
    endpoint = SshEndpoint(
        "server.example", 2222, "operator", str(identity), FINGERPRINT
    )

    session = ParamikoConnector(timeout_s=4).connect(endpoint)

    assert clients[0].arguments["password"] is None
    assert clients[0].arguments["allow_agent"] is False
    assert clients[0].arguments["look_for_keys"] is False
    assert clients[0].arguments["key_filename"] == str(identity)
    assert clients[0].arguments["port"] == 2222
    with pytest.raises(HostKeyVerificationError, match="mismatch"):
        clients[0].policy.missing_host_key(
            None, "server.example", SimpleNamespace(asbytes=lambda: b"wrong-key")
        )
    session.__exit__(None, None, None)
    assert clients[0].closed


@pytest.mark.parametrize("identity", ["", "/operator/id_ed25519"])
@pytest.mark.parametrize("failure", [False, True, "auth", "pin"])
def test_openssh_uses_fingerprint_proxy_route_and_preserves_authentication(
    monkeypatch: pytest.MonkeyPatch, identity: str, failure: bool | str,
    unavailable_direct_ssh,
) -> None:
    from elesim_setup.credentials import tailscale_proxy_command

    class SSHException(Exception):
        pass

    class AuthenticationException(SSHException):
        pass

    proxies = []

    class Proxy:
        def __init__(self, command):
            self.command = command
            self.closed = False
            self.process = SimpleNamespace(
                poll=lambda: 2,
                stderr=io.BytesIO(b"elesim-host-proxy: local tailscaled unavailable\n"),
            )
            proxies.append(self)

        def close(self):
            self.closed = True

    class Client:
        def set_missing_host_key_policy(self, policy):
            self.policy = policy

        def connect(self, **arguments):
            self.arguments = arguments
            assert "sock" in arguments, "fingerprint and login must use the same route"
            if failure == "auth":
                raise AuthenticationException("authentication rejected")
            if failure == "pin":
                self.policy.missing_host_key(
                    None, arguments["hostname"], SimpleNamespace(asbytes=lambda: b"wrong-key")
                )
            if failure:
                raise SSHException("No existing session")

        def close(self):
            if "sock" in self.arguments:
                self.arguments["sock"].close()

    client = Client()
    monkeypatch.setenv("ELESIM_TAILSCALE_PROXY", "1")
    monkeypatch.setenv("ELESIM_TAILSCALE_PROXY_BIN", "/usr/local/bin/elesim-host-proxy")
    monkeypatch.setenv("ELESIM_TAILSCALE_PROXY_SOCKET", "/run/elesim/helper.sock")
    monkeypatch.setitem(sys.modules, "paramiko.proxy", SimpleNamespace(ProxyCommand=Proxy))
    monkeypatch.setitem(sys.modules, "paramiko", SimpleNamespace(
        SSHClient=lambda: client, SSHException=SSHException,
        AuthenticationException=AuthenticationException,
    ))
    endpoint = SshEndpoint("100.64.0.20", 2222, "operator", identity, FINGERPRINT)

    if failure:
        error, message = {
            True: (RuntimeError, "local tailscaled unavailable"),
            "auth": (AuthenticationException, "authentication rejected"),
            "pin": (HostKeyVerificationError, "mismatch"),
        }[failure]
        with pytest.raises(error, match=message):
            ParamikoConnector().connect(endpoint)
        assert proxies[0].closed
        return

    session = ParamikoConnector().connect(endpoint)
    assert proxies[0].command == tailscale_proxy_command(endpoint.host, endpoint.port)
    assert client.arguments["port"] == 2222
    assert client.arguments["username"] == "operator"
    assert client.arguments["allow_agent"] is (identity == "")
    assert client.arguments["look_for_keys"] is False
    assert client.arguments.get("key_filename", "") == identity
    with pytest.raises(HostKeyVerificationError, match="mismatch"):
        client.policy.missing_host_key(
            None, endpoint.host, SimpleNamespace(asbytes=lambda: b"wrong-key")
        )
    assert not proxies[0].closed
    session.__exit__(None, None, None)
    assert proxies[0].closed


def test_paramiko_resolves_tilde_against_operator_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, direct_ssh_socket,
) -> None:
    clients = []

    class Client:
        def set_missing_host_key_policy(self, _policy) -> None:
            pass

        def connect(self, **arguments) -> None:
            self.arguments = arguments
            clients.append(self)

        def close(self) -> None:
            pass

    operator_home = tmp_path / "host-home"
    container_home = tmp_path / "generated-container-home"
    monkeypatch.setenv("HOME", str(container_home))
    monkeypatch.setenv("ELESIM_OPERATOR_HOME", str(operator_home))
    monkeypatch.setitem(
        sys.modules,
        "paramiko",
        SimpleNamespace(SSHClient=Client),
    )

    session = ParamikoConnector().connect(_ssh(identity="~/.ssh/id_ed25519"))

    assert clients[0].arguments["key_filename"] == str(
        operator_home / ".ssh/id_ed25519"
    )
    session.__exit__(None, None, None)


def test_paramiko_connector_agent_mode_does_not_search_key_files(
    monkeypatch: pytest.MonkeyPatch, direct_ssh_socket,
) -> None:
    actual = ssh_sha256_fingerprint(b"server-key")

    class Client:
        def set_missing_host_key_policy(self, policy) -> None:
            self.policy = policy

        def connect(self, **arguments) -> None:
            self.arguments = arguments

        def close(self) -> None:
            pass

    client = Client()
    monkeypatch.setitem(
        sys.modules, "paramiko", SimpleNamespace(SSHClient=lambda: client)
    )
    endpoint = SshEndpoint("server.example", 22, "operator", "", actual)

    session = ParamikoConnector().connect(endpoint)

    assert client.arguments["allow_agent"] is True
    assert client.arguments["look_for_keys"] is False
    assert "key_filename" not in client.arguments
    client.policy.missing_host_key(
        None, "server.example", SimpleNamespace(asbytes=lambda: b"server-key")
    )
    session.__exit__(None, None, None)


def test_paramiko_session_drains_and_bounds_verbose_remote_output() -> None:
    class Channel:
        @staticmethod
        def recv_exit_status() -> int:
            return 0

    class Stream(io.BytesIO):
        channel = Channel()

    class Client:
        closed = False

        @staticmethod
        def exec_command(_command, timeout):
            assert timeout == 1800
            return None, Stream(b"out\n"), Stream(b"x" * (96 * 1024))

        def close(self) -> None:
            self.closed = True

    result = _ParamikoSession(Client(), command_timeout_s=2).run(
        ("docker", "compose", "build", "sim")
    )

    assert result.exit_status == 0
    assert result.stdout == "out\n"
    assert result.stderr.startswith("[earlier remote output truncated]\n")
    assert result.stderr.endswith("x" * (64 * 1024))


def test_paramiko_session_allows_slow_detached_compose_lifecycle() -> None:
    class Channel:
        @staticmethod
        def recv_exit_status() -> int:
            return 0

    class Stream(io.BytesIO):
        channel = Channel()

    class Client:
        @staticmethod
        def exec_command(_command, timeout):
            assert timeout == 300
            return None, Stream(), Stream()

    result = _ParamikoSession(Client(), command_timeout_s=2).run(
        (
            "docker",
            "compose",
            "-p",
            "elesim-runtime",
            "up",
            "-d",
            "--no-build",
        )
    )

    assert result.exit_status == 0


def test_managed_command_timeout_keeps_build_and_lifecycle_limits_separate() -> None:
    assert _command_timeout(("docker", "compose", "build", "sim"), 2) == 1800
    assert _command_timeout(("docker", "compose", "up", "-d"), 2) == 300
    assert _command_timeout(("/usr/local/bin/elesim-up", "--no-build", "sim"), 2) == 300
    assert _command_timeout(("/usr/local/bin/elesim-tailscale", "login"), 2) == 600
    assert (
        _command_timeout(
            ("/usr/local/bin/elesim-net", "doctor", "--timeout", "300", "--json"),
            2,
        )
        == 360
    )
    assert (
        _command_timeout(
            ("/usr/local/bin/elesim-tailscale", "status", "--json"), 2
        )
        == 2
    )
    assert _command_timeout(("elesim-net", "show"), 2) == 2
    assert _command_timeout(("elesim-net", "show"), 120) == 20
    assert _command_timeout(("elesim-status",), 120) == 20
    assert _command_timeout(("elesim-instance", "lab", "status"), 120) == 20
    assert _command_timeout(("elesim-net", "doctor", "--timeout", "300", "--expect-peer", "status"), 120) == 360


def test_local_runtime_launcher_is_forwarded_to_the_host_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forwarded: list[tuple[tuple[str, ...], str, float]] = []

    def fake_helper(
        argv,
        *,
        socket_path: str,
        timeout_s: float,
        output=None,
    ) -> RemoteCommandResult:
        assert output is None
        forwarded.append((tuple(argv), socket_path, timeout_s))
        return RemoteCommandResult(0, "started\n", "")

    monkeypatch.setenv("ELESIM_HOST_HELPER_SOCKET", "/run/elesim-helper.sock")
    monkeypatch.setattr(secure_deployment, "_run_through_host_helper", fake_helper)

    result = _LocalSession(timeout_s=2).run(
        ("/opt/elesim/bin/elesim-up", "--no-build", "sim")
    )

    assert result.stdout == "started\n"
    assert forwarded == [
        (
            ("/opt/elesim/bin/elesim-up", "--no-build", "sim"),
            "/run/elesim-helper.sock",
            300,
        )
    ]


def test_local_runtime_doctor_outlives_its_inner_probe_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forwarded: list[float] = []

    def fake_helper(
        _argv,
        *,
        socket_path: str,
        timeout_s: float,
        output=None,
    ) -> RemoteCommandResult:
        assert socket_path == "/run/elesim-helper.sock"
        assert output is None
        forwarded.append(timeout_s)
        return RemoteCommandResult(0, '{"ok": true}\n', "")

    monkeypatch.setenv("ELESIM_HOST_HELPER_SOCKET", "/run/elesim-helper.sock")
    monkeypatch.setattr(secure_deployment, "_run_through_host_helper", fake_helper)

    result = _LocalSession(timeout_s=30).run(
        (
            "/opt/elesim/bin/elesim-net",
            "doctor",
            "--timeout",
            "300",
            "--json",
        )
    )

    assert result.exit_status == 0
    assert forwarded == [360]


def test_local_gpu_inventory_probe_is_forwarded_to_the_host_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forwarded: list[tuple[tuple[str, ...], str, float]] = []

    def fake_helper(
        argv,
        *,
        socket_path: str,
        timeout_s: float,
        output=None,
    ) -> RemoteCommandResult:
        assert output is None
        forwarded.append((tuple(argv), socket_path, timeout_s))
        return RemoteCommandResult(0, "0, GPU-test\n", "")

    monkeypatch.setenv("ELESIM_HOST_HELPER_SOCKET", "/run/elesim-helper.sock")
    monkeypatch.setattr(secure_deployment, "_run_through_host_helper", fake_helper)

    result = _LocalSession(timeout_s=2).run(
        ("/opt/elesim/bin/elesim-status", "--gpu-devices")
    )

    assert result.stdout == "0, GPU-test\n"
    assert forwarded == [
        (
            ("/opt/elesim/bin/elesim-status", "--gpu-devices"),
            "/run/elesim-helper.sock",
            2,
        )
    ]


def test_local_viewer_cleanup_is_forwarded_to_the_host_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forwarded: list[tuple[tuple[str, ...], str, float]] = []

    def fake_helper(
        argv,
        *,
        socket_path: str,
        timeout_s: float,
        output=None,
    ) -> RemoteCommandResult:
        assert output is None
        forwarded.append((tuple(argv), socket_path, timeout_s))
        return RemoteCommandResult(0, "", "")

    monkeypatch.setenv("ELESIM_HOST_HELPER_SOCKET", "/run/elesim-helper.sock")
    monkeypatch.setattr(secure_deployment, "_run_through_host_helper", fake_helper)

    _LocalSession(timeout_s=2).run(
        ("/opt/elesim/bin/elesim-viewer-cleanup",)
    )

    assert forwarded == [
        (
            ("/opt/elesim/bin/elesim-viewer-cleanup",),
            "/run/elesim-helper.sock",
            2,
        )
    ]


def test_paramiko_session_streams_live_channel_output() -> None:
    class Channel:
        def __init__(self) -> None:
            self.stdout = [b"#1 load\n", b"#2 build\n"]
            self.stderr = [b"warning\n"]

        def recv_ready(self) -> bool:
            return bool(self.stdout)

        def recv(self, _size: int) -> bytes:
            return self.stdout.pop(0)

        def recv_stderr_ready(self) -> bool:
            return bool(self.stderr)

        def recv_stderr(self, _size: int) -> bytes:
            return self.stderr.pop(0)

        def exit_status_ready(self) -> bool:
            return not self.stdout and not self.stderr

        @staticmethod
        def recv_exit_status() -> int:
            return 0

    channel = Channel()

    class Stream(io.BytesIO):
        pass

    stdout = Stream()
    stdout.channel = channel
    stderr = Stream()
    stderr.channel = channel

    class Client:
        @staticmethod
        def exec_command(_command, timeout):
            assert timeout == 1800
            return None, stdout, stderr

        @staticmethod
        def close() -> None:
            pass

    output: list[tuple[str, str]] = []
    result = _ParamikoSession(Client(), command_timeout_s=2).run_streaming(
        ("docker", "compose", "build", "sim"),
        output=lambda stream, text: output.append((stream, text)),
    )

    assert output == [
        ("stdout", "#1 load\n"),
        ("stdout", "#2 build\n"),
        ("stderr", "warning\n"),
    ]
    assert result.stdout == "#1 load\n#2 build\n"
    assert result.stderr == "warning\n"


def test_paramiko_connector_uses_tailscale_ssh_auth_none_without_a_key(
    monkeypatch: pytest.MonkeyPatch, unavailable_direct_ssh,
) -> None:
    key_bytes = b"tailscale-server-key"
    fingerprint = ssh_sha256_fingerprint(key_bytes)

    class RawSocket:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    raw_socket = RawSocket()
    monkeypatch.setenv("ELESIM_TAILSCALE_PROXY", "1")
    monkeypatch.setenv(
        "ELESIM_TAILSCALE_PROXY_BIN", "/usr/local/bin/elesim-tailscale"
    )
    monkeypatch.setenv(
        "ELESIM_TAILSCALE_PROXY_SOCKET", "/var/run/tailscale/tailscaled.sock"
    )
    monkeypatch.setitem(
        sys.modules,
        "paramiko.proxy",
        SimpleNamespace(ProxyCommand=lambda _command: raw_socket),
    )

    class Key:
        def asbytes(self) -> bytes:
            return key_bytes

    class Transport:
        instances = []

        def __init__(self, connection) -> None:
            self.connection = connection
            self.authenticated = False
            self.username = None
            self.closed = False
            self.__class__.instances.append(self)

        def start_client(self, timeout) -> None:
            self.timeout = timeout

        def get_remote_server_key(self):
            return Key()

        def auth_none(self, username):
            self.username = username
            self.authenticated = True

        def is_authenticated(self) -> bool:
            return self.authenticated

        def set_keepalive(self, seconds: int) -> None:
            self.keepalive = seconds

        def close(self) -> None:
            self.closed = True
            self.connection.close()

    class Client:
        def __init__(self) -> None:
            self._transport = None
            self.closed = False

        def close(self) -> None:
            self.closed = True
            self._transport.close()

    monkeypatch.setitem(
        sys.modules,
        "paramiko",
        SimpleNamespace(Transport=Transport, SSHClient=Client),
    )
    endpoint = SshEndpoint(
        "100.64.0.20",
        22,
        "operator",
        "",
        fingerprint,
        auth_mode="tailscale",
    )

    session = ParamikoConnector(timeout_s=4).connect(endpoint)
    transport = Transport.instances[0]

    assert transport.username == "operator"
    assert transport.authenticated is True
    assert transport.auth_timeout == 4
    assert transport.keepalive == 15
    assert raw_socket.closed is False
    session.__exit__(None, None, None)
    assert transport.closed is True
    assert raw_socket.closed is True


@pytest.mark.parametrize("banner,expected", [
    ("", "action=check"),
    ("SSH-2.0-OpenSSH_8.9p1 Ubuntu-private", "select OpenSSH"),
])
def test_paramiko_connector_reports_tailscale_check_reauth_failure(
    monkeypatch: pytest.MonkeyPatch, banner: str, expected: str,
) -> None:
    import elesim_connections.secure_deployment as secure_deployment

    key_bytes = b"tailscale-server-key"
    raw_socket = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(
        "elesim_setup.credentials._open_direct_ssh_connection",
        lambda *_args, **_kwargs: raw_socket,
    )

    class Key:
        def asbytes(self) -> bytes:
            return key_bytes

    class AuthenticationException(Exception):
        pass

    class Transport:
        remote_version = banner

        def __init__(self, _connection) -> None:
            self.closed = False

        def start_client(self, timeout) -> None:
            pass

        def get_remote_server_key(self):
            return Key()

        def auth_none(self, username):
            raise AuthenticationException("rejected")

        def auth_password(self, username, password):
            raise AuthenticationException("rejected")

        def is_authenticated(self) -> bool:
            return False

        def close(self) -> None:
            self.closed = True

    monkeypatch.setitem(
        sys.modules,
        "paramiko",
        SimpleNamespace(
            AuthenticationException=AuthenticationException,
            Transport=Transport,
            SSHClient=lambda: object(),
        ),
    )
    endpoint = SshEndpoint(
        "100.64.0.20",
        22,
        "operator",
        "",
        ssh_sha256_fingerprint(key_bytes),
        auth_mode="tailscale",
    )

    with pytest.raises(secure_deployment.SshAuthenticationError, match="Tailscale SSH authentication failed") as error:
        ParamikoConnector(timeout_s=4).connect(endpoint)
    assert expected in str(error.value)
    assert "Ubuntu-private" not in str(error.value)


def test_paramiko_connector_does_not_treat_transport_failure_as_auth_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import elesim_connections.secure_deployment as secure_deployment

    key_bytes = b"tailscale-server-key"
    raw_socket = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(
        "elesim_setup.credentials._open_direct_ssh_connection",
        lambda *_args, **_kwargs: raw_socket,
    )

    class AuthenticationException(Exception):
        pass

    class Key:
        def asbytes(self) -> bytes:
            return key_bytes

    class Transport:
        password_attempted = False

        def __init__(self, _connection) -> None:
            pass

        def start_client(self, timeout) -> None:
            pass

        def get_remote_server_key(self):
            return Key()

        def auth_none(self, username):
            raise RuntimeError("transport EOF")

        def auth_password(self, username, password):
            self.__class__.password_attempted = True

        def close(self) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "paramiko",
        SimpleNamespace(
            AuthenticationException=AuthenticationException,
            Transport=Transport,
            SSHClient=lambda: object(),
        ),
    )
    endpoint = SshEndpoint(
        "100.64.0.20",
        22,
        "operator",
        "",
        ssh_sha256_fingerprint(key_bytes),
        auth_mode="tailscale",
    )

    with pytest.raises(RuntimeError, match="transport EOF"):
        ParamikoConnector(timeout_s=4).connect(endpoint)
    assert Transport.password_attempted is False


def test_paramiko_connector_surfaces_tailscale_proxy_failure(
    monkeypatch: pytest.MonkeyPatch, unavailable_direct_ssh,
) -> None:
    class SSHException(Exception):
        pass

    class Proxy:
        def __init__(self, _command: str) -> None:
            self.process = SimpleNamespace(
                poll=lambda: 2,
                stderr=io.BytesIO(
                    b"elesim-host-proxy: host Tailscale nc failed "
                    b"for 100.64.0.20:22 (exit 1): peer offline\n"
                ),
            )

        def close(self) -> None:
            pass

    class Transport:
        def __init__(self, _connection: object) -> None:
            pass

        def start_client(self, timeout: float) -> None:
            raise SSHException("No existing session")

        def close(self) -> None:
            pass

    monkeypatch.setenv("ELESIM_TAILSCALE_PROXY", "1")
    monkeypatch.setenv(
        "ELESIM_TAILSCALE_PROXY_BIN", "/usr/local/bin/elesim-host-proxy"
    )
    monkeypatch.setenv(
        "ELESIM_TAILSCALE_PROXY_SOCKET", "/run/elesim/helper.sock"
    )
    monkeypatch.setitem(
        sys.modules,
        "paramiko.proxy",
        SimpleNamespace(ProxyCommand=Proxy),
    )
    monkeypatch.setitem(
        sys.modules,
        "paramiko",
        SimpleNamespace(
            SSHException=SSHException,
            Transport=Transport,
            SSHClient=lambda: object(),
        ),
    )
    endpoint = SshEndpoint(
        "100.64.0.20",
        22,
        "operator",
        "",
        FINGERPRINT,
        auth_mode="tailscale",
    )

    with pytest.raises(RuntimeError, match="peer offline") as error:
        ParamikoConnector(timeout_s=4).connect(endpoint)
    assert "Broken pipe" not in str(error.value)


class FakeSession:
    def __init__(self) -> None:
        self.commands: list[tuple[tuple[str, ...], bool]] = []
        self.uploads: list[tuple[PurePosixPath, bytes, int]] = []
        self.readlink = ""

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        pass

    def run(self, argv, *, check=True) -> RemoteCommandResult:
        values = tuple(argv)
        self.commands.append((values, check))
        if values[0] == "readlink":
            return RemoteCommandResult(0, self.readlink)
        if values[:2] in {("test", "-e"), ("test", "-L")}:
            return RemoteCommandResult(1)
        if values[:2] == ("sha256sum", "--"):
            path = PurePosixPath(values[2])
            content = next(
                uploaded
                for uploaded_path, uploaded, _mode in self.uploads
                if uploaded_path == path
            )
            return RemoteCommandResult(0, f"{hashlib.sha256(content).hexdigest()}  {path}\n")
        return RemoteCommandResult(0)

    def upload_bytes(self, path, content, mode) -> None:
        self.uploads.append((path, content, mode))


@pytest.mark.parametrize("native_peer", (False, True))
def test_scoped_registration_forwards_graph_wide_role_ids(native_peer: bool) -> None:
    topology = _scoped_remote_topology()
    if native_peer:
        topology = replace(topology, hosts=(*topology.hosts, _topology().host("robot"))).validate()
    host = topology.host("server")
    unit = host.primary_unit
    session = FakeSession()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    lifecycle.scoped_identity = lambda _session, _unit: {  # type: ignore[method-assign]
        "install_uuid": SCOPED_INSTALL
    }
    instance = SimpleNamespace(
        system_id="lab",
        security_generation="",
        release_key="a" * 64,
        domain_id=17,
        rmw_implementation="rmw_cyclonedds_cpp",
        discovery_mode="static",
        static_peers=("100.64.0.1",),
        interface="tailscale0",
        security_profile="trusted-network",
        endpoints=(SimpleNamespace(role="sim", endpoint_id="sim-2"),),
        pilot_id="pilot-1",
        robot_id="robot-custom",
        sim_id="sim-2",
        ui_id="ui-3",
    )

    lifecycle.register_scoped_instance(
        session,
        host,
        unit,
        instance,
        object(),
    )

    command = session.commands[-1][0]
    pairs = tuple(
        command[index + 1]
        for index, value in enumerate(command[:-1])
        if value == "--graph-endpoint"
    )
    robot_id = "robot-main" if native_peer else "robot-custom"
    assert pairs == ("pilot:pilot-1", f"robot:{robot_id}", "sim:sim-2", "ui:ui-3")


def test_colocated_role_launches_keep_pilot_and_sim_gpu_choices_independent() -> None:
    topology = ConnectionTopology(
        "lab_sim",
        "trusted-network",
        (
            ManagedHost(
                "all-in-one",
                True,
                DdsEndpoint("100.64.0.40", "tailscale0"),
                None,
                (
                    RoleAssignment("pilot", "pilot-main"),
                    RoleAssignment("sim", "sim-default"),
                    RoleAssignment("ui", "ui-main"),
                ),
            ),
        ),
    ).validate()
    options = RuntimeLaunchOptions.from_payload(
        {
            "pilot_gpu_inherit": True,
            "pilot_gpu_device": "1",
            "sim_gpu_inherit": True,
            "sim_gpu_device": "2",
            "viewer": True,
        }
    )
    assert options is not None
    session = FakeSession()

    InstalledElesimLifecycle(topology).launch(
        session,
        topology.host("all-in-one"),
        options,
    )

    launches = [
        command
        for command, _check in session.commands
        if command and command[0].endswith("/elesim-up")
    ]
    assert launches == [
        (
            "/usr/local/bin/elesim-up",
            "--no-build",
            "--cuda-visible-devices",
            "1",
            "pilot",
        ),
        (
            "/usr/local/bin/elesim-up",
            "--no-build",
            "--cuda-visible-devices",
            "2",
            "--view",
            "sim",
        ),
        (
            "/usr/local/bin/elesim-up",
            "--no-build",
            "ui",
        ),
    ]


class BareSession(FakeSession):
    """Session shape returned by a connector that is not itself a context manager."""

    __enter__ = None
    __exit__ = None

    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeConnector:
    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.endpoints = []

    def connect(self, endpoint):
        self.endpoints.append(endpoint)
        return self.session


class FakeLifecycle:
    def __init__(self) -> None:
        self.launch_calls = []

    def preflight(self, _session, _host, _root):
        return RemoteCapabilities(True, True, False, True, "x86_64")

    def runtime_network_check(self, _session, _host) -> None:
        pass

    def runtime_launch_preflight(self, _session, _host) -> None:
        pass

    def snapshot(self, _session, host):
        return {"roles": list(host.roles)}

    def configure(self, _session, _host, _generation, _root) -> None:
        pass

    def restore(self, _session, _host, _configuration) -> None:
        pass

    def stop(self, _session, _host, _roles) -> None:
        pass

    def start(self, _session, _host, _roles) -> None:
        pass

    def build(self, _session, _host, _output) -> None:
        pass

    def launch(
        self,
        _session,
        _host,
        _runtime_options=None,
        viewer_user=None,
    ) -> None:
        self.launch_calls.append(viewer_user)

    def status(self, _session, host):
        return {"running_roles": list(host.roles)}

    def verify(self, _session, _host, _generation, _running_roles) -> None:
        pass


def test_ssh_host_operations_stage_manifest_then_atomically_activate() -> None:
    host = _topology().host("server")
    topology = _topology()
    session = FakeSession()
    connector = FakeConnector(session)
    operations = SshHostOperations(
        connector, FakeLifecycle(), topology
    )

    operations.stage(host, _bundle("server"))
    operations.activate(host, "g2")

    uploaded_names = [path.name for path, _content, _mode in session.uploads]
    assert uploaded_names[-1] == "manifest.json"
    assert {"identity_ca.cert.pem", "key.pem"}.issubset(uploaded_names)
    move_stage = [argv for argv, _check in session.commands if argv[0] == "mv"][0]
    assert move_stage[-1] == "/opt/elesim/security/generations/g2"
    activation = [
        argv for argv, _check in session.commands if argv[:2] == ("mv", "-Tf")
    ]
    assert activation[0][-1] == "/opt/elesim/security/current"
    assert len(connector.endpoints) == 1
    assert connector.endpoints[0].host == "server.example"
    assert connector.endpoints[0].host != host.dds.address
    operations.close()


def test_ssh_host_operations_borrow_non_context_connector_session() -> None:
    host = _topology().host("server")
    session = BareSession()
    operations = SshHostOperations(
        FakeConnector(session), FakeLifecycle(), _topology()
    )

    operations.stage(host, _bundle("server"))
    operations.close()

    assert session.closed


def test_ssh_host_operations_passes_the_management_user_to_viewer_launch() -> None:
    topology = _topology()
    host = topology.host("server")
    lifecycle = FakeLifecycle()
    operations = SshHostOperations(
        FakeConnector(FakeSession()), lifecycle, topology
    )

    operations.launch(host, RuntimeLaunchOptions(True, "0", True))

    assert lifecycle.launch_calls == ["operator"]


def test_local_host_operations_use_install_root_security_directory(
    tmp_path: Path,
) -> None:
    raw = _topology().to_dict()
    raw["hosts"][0]["install_root"] = str(tmp_path / "install")
    raw["hosts"][0]["bin_dir"] = str(tmp_path / "bin")
    topology = ConnectionTopology.from_dict(raw)
    host = topology.host("laptop")
    Path(host.install_root).mkdir()
    operations = LocalHostOperations(FakeLifecycle(), topology)

    operations.stage(host, _bundle("laptop"))
    operations.activate(host, "g2")

    current = Path(host.install_root) / "security/current"
    assert current.is_symlink()
    assert current.resolve().name == "g2"
    assert (current / "manifest.json").is_file()
    pilot_root = Path(host.install_root) / "security/apps/pilot"
    ui_root = Path(host.install_root) / "security/apps/ui"
    assert (pilot_root / "enclaves/pilot/key.pem").read_bytes() == (
        b"g2-pilot"
    )
    assert (ui_root / "enclaves/ui/key.pem").read_bytes() == b"g2-ui"


def test_activation_clears_installed_but_unassigned_role_views(tmp_path: Path) -> None:
    raw = _topology().to_dict()
    raw["hosts"][1]["install_root"] = str(tmp_path / "install")
    raw["hosts"][1]["bin_dir"] = str(tmp_path / "bin")
    raw["hosts"][1]["local"] = True
    raw["hosts"][0]["local"] = False
    raw["hosts"][0]["ssh"] = raw["hosts"][1]["ssh"]
    raw["hosts"][1]["ssh"] = None
    topology = ConnectionTopology.from_dict(raw)
    host = topology.host("server")
    inactive = Path(host.install_root) / "security/apps/pilot"
    (inactive / "public").mkdir(parents=True)
    (inactive / "enclaves").mkdir()
    (inactive / "enclaves/key.pem").write_bytes(b"old-pilot-key")

    class InstalledSupersetLifecycle(FakeLifecycle):
        def snapshot(self, _session, _host):
            return {"roles": ["pilot", "sim", "ui"], "assigned_roles": ["pilot"]}

    operations = LocalHostOperations(InstalledSupersetLifecycle(), topology)
    operations.stage(host, _bundle("server"))
    operations.activate(host, "g2")

    assert not (inactive / "public").exists()
    assert not (inactive / "enclaves").exists()
    active = Path(host.install_root) / "security/apps/sim/enclaves/sim/key.pem"
    assert active.read_bytes() == b"g2-sim"


def test_role_view_switch_and_clear_keep_stable_root_inode(tmp_path: Path) -> None:
    raw = _topology().to_dict()
    raw["hosts"][0]["install_root"] = str(tmp_path / "install")
    raw["hosts"][0]["bin_dir"] = str(tmp_path / "bin")
    topology = ConnectionTopology.from_dict(raw)
    host = topology.host("laptop")
    role_root = Path(host.install_root) / "security/apps/pilot"
    role_root.mkdir(parents=True)
    inode = role_root.stat().st_ino
    operations = LocalHostOperations(FakeLifecycle(), topology)

    operations.stage(host, _bundle("laptop", "g1"))
    operations.activate(host, "g1")
    previous = HostActivationState("g1", {"dds": {}, "network": {}})
    operations.stage(host, _bundle("laptop", "g2"))
    operations.activate(host, "g2")
    assert role_root.stat().st_ino == inode
    assert (role_root / "enclaves/pilot/key.pem").read_bytes() == (
        b"g2-pilot"
    )

    operations.rollback(host, previous)
    assert role_root.stat().st_ino == inode
    assert (role_root / "enclaves/pilot/key.pem").read_bytes() == (
        b"g1-pilot"
    )
    operations.rollback(
        host,
        HostActivationState(None, {"dds": {}, "network": {}}),
    )
    assert role_root.stat().st_ino == inode
    assert not (role_root / "public").exists()
    assert not (role_root / "enclaves").exists()


def test_role_view_activation_refuses_symlink_root(tmp_path: Path) -> None:
    raw = _topology().to_dict()
    raw["hosts"][0]["install_root"] = str(tmp_path / "install")
    raw["hosts"][0]["bin_dir"] = str(tmp_path / "bin")
    topology = ConnectionTopology.from_dict(raw)
    host = topology.host("laptop")
    security = Path(host.install_root) / "security"
    target = tmp_path / "wrong-role-root"
    target.mkdir(parents=True)
    (security / "apps").mkdir(parents=True)
    (security / "apps/pilot").symlink_to(target, target_is_directory=True)
    operations = LocalHostOperations(FakeLifecycle(), topology)
    operations.stage(host, _bundle("laptop"))

    with pytest.raises(RuntimeError, match="symlink"):
        operations.activate(host, "g2")


class LifecycleSession(FakeSession):
    def run(self, argv, *, check=True) -> RemoteCommandResult:
        values = tuple(argv)
        self.commands.append((values, check))
        if values[-1:] == ("show",):
            return RemoteCommandResult(
                0,
                json.dumps(
                    {
                        "roles": ["sim"],
                        "prefix": "/opt/elesim",
                        "bin_dir": "/usr/local/bin",
                        "install_mode": "container",
                        "dds": {},
                        "network": {
                            "turn_urls": [
                                "turn:100.64.0.2:3478?transport=udp"
                            ]
                        },
                        "turn": {
                            "mode": "managed",
                            "realm": "elesim.local",
                            "public_host": "100.64.0.2",
                            "secret_file": "/opt/elesim/secrets/turn.secret",
                        },
                    }
                ),
            )
        if values[:2] == ("uname", "-m"):
            return RemoteCommandResult(0, "x86_64\n")
        if values[:2] == ("test", "-f"):
            return RemoteCommandResult(0)
        if values[:2] == ("test", "-L"):
            return RemoteCommandResult(1)
        if values[-2:] == ("config", "--services"):
            return RemoteCommandResult(0, "sim coturn\n")
        return RemoteCommandResult(0, "26.1\n" if values[0] == "docker" else "")


@pytest.mark.parametrize("assigned", [("pilot",), ("sim", "ui")])
def test_lifecycle_accepts_installed_superset_and_scopes_commands(assigned) -> None:
    from dataclasses import replace
    topology = _topology()
    base_host = topology.host("server")
    unit = replace(base_host.primary_unit, assignments=tuple(
        RoleAssignment(role, f"{role}-main") for role in assigned
    ))
    host = ManagedHost(
        base_host.host_id, base_host.local, base_host.dds, base_host.ssh,
        units=(unit,),
    )
    class SupersetSession(LifecycleSession):
        def run_streaming(self, argv, *, output, check=True):
            return self.run(argv, check=check)

        def run(self, argv, *, check=True):
            result = super().run(argv, check=check)
            if tuple(argv)[-1:] == ("show",):
                raw = json.loads(result.stdout)
                raw["roles"] = ["pilot", "sim", "ui"]
                raw["assigned_roles"] = list(assigned)
                return RemoteCommandResult(0, json.dumps(raw))
            return result
    session = SupersetSession()
    lifecycle = InstalledElesimLifecycle(topology)
    lifecycle.preflight(session, host, PurePosixPath("/opt/elesim/security"))
    lifecycle.runtime_launch_preflight(session, host)
    lifecycle.configure(session, host, "g2", PurePosixPath("/opt/elesim/security"))
    lifecycle.build(session, host, lambda *_: None)
    lifecycle.start(session, host, assigned)
    commands = [argv for argv, _ in session.commands]
    assert [argv[argv.index("build") + 1:] for argv in commands if "build" in argv] == [assigned]
    configured = next(argv for argv in commands if "configure" in argv)
    assert tuple(configured[i+1] for i, value in enumerate(configured) if value == "--assigned-role") == assigned
    started = next(argv for argv in commands if "start" in argv)
    assert set(started[started.index("start")+1:]) == set(assigned) | ({"coturn"} if "sim" in assigned else set())


def test_lifecycle_rejects_missing_assigned_role_before_mutation() -> None:
    topology = _topology()
    session = LifecycleSession()  # Only Sim is installed; laptop needs Pilot/UI.
    with pytest.raises(RuntimeError, match="not installed"):
        InstalledElesimLifecycle(topology).preflight(
            session, topology.host("laptop"), PurePosixPath("/opt/elesim/security")
        )
    assert all("configure" not in argv and "start" not in argv for argv, _ in session.commands)


class SidecarNetworkSession:
    def __init__(self, statuses: list[dict[str, str]]) -> None:
        self.statuses = list(statuses)
        self.events: list[str] = []

    def run(self, argv, *, check=True) -> RemoteCommandResult:
        values = tuple(argv)
        if values[-1:] == ("show",):
            self.events.append("show")
            return RemoteCommandResult(
                0,
                json.dumps(
                    {
                        "roles": ["sim"],
                        "prefix": "/opt/elesim",
                        "bin_dir": "/usr/local/bin",
                        "install_mode": "container",
                        "container_network": {"mode": "tailscale-sidecar"},
                    }
                ),
            )
        if values[-2:] == ("status", "--json"):
            self.events.append(f"status:{check}")
            if not self.statuses:
                raise AssertionError("unexpected extra Tailscale status call")
            return RemoteCommandResult(0, json.dumps(self.statuses.pop(0)))
        if values[-1:] == ("start",):
            self.events.append("start")
            return RemoteCommandResult(0)
        raise AssertionError(f"unexpected command: {values!r}")

    def run_streaming(self, argv, *, output, check=True) -> RemoteCommandResult:
        values = tuple(argv)
        if values[-1:] != ("login",):
            raise AssertionError(f"unexpected streaming command: {values!r}")
        self.events.append("login")
        output("stdout", "already authenticated\n")
        return RemoteCommandResult(0)


def test_runtime_network_preparation_skips_login_for_a_ready_sidecar() -> None:
    topology = _topology()
    host = topology.host("server")
    session = SidecarNetworkSession(
        [{"BackendState": "Running", "IPv4": "100.64.0.42"}]
    )
    output: list[tuple[str, str]] = []

    address = InstalledElesimLifecycle(topology).prepare_runtime_network(
        session, host, lambda stream, text: output.append((stream, text))
    )

    assert address == "100.64.0.42"
    assert session.events == ["show", "status:False"]
    assert output == []


def test_runtime_network_preparation_requires_explicit_sidecar_login() -> None:
    topology = _topology()
    host = topology.host("server")
    session = SidecarNetworkSession(
        [{"BackendState": "NeedsLogin", "IPv4": ""}] * 2
    )
    output: list[tuple[str, str]] = []

    with pytest.raises(RuntimeError, match="elesim-tailscale login"):
        InstalledElesimLifecycle(topology).prepare_runtime_network(
            session, host, lambda stream, text: output.append((stream, text))
        )

    assert session.events == ["show", "status:False", "start", "status:False"]
    assert output == []


def test_runtime_network_preparation_uses_existing_start_path_for_a_stopped_sidecar() -> None:
    topology = _topology()
    session = SidecarNetworkSession(
        [{"BackendState": "Stopped", "IPv4": ""},
         {"BackendState": "Running", "IPv4": "100.64.0.42"}]
    )

    address = InstalledElesimLifecycle(topology).prepare_runtime_network(
        session, topology.host("server"), lambda stream, text: None
    )

    assert address == "100.64.0.42"
    assert session.events == ["show", "status:False", "start", "status:False"]


def test_concrete_lifecycle_preflight_and_managed_configuration_command() -> None:
    topology = _topology()
    host = topology.host("server")
    session = LifecycleSession()
    lifecycle = InstalledElesimLifecycle(topology)

    capabilities = lifecycle.preflight(
        session, host, PurePosixPath("/opt/elesim/security")
    )
    assert not any("namespace-check" in argv for argv, _check in session.commands)
    lifecycle.runtime_network_check(session, host)
    lifecycle.runtime_launch_preflight(session, host)
    lifecycle.configure(
        session, host, "g2", PurePosixPath("/opt/elesim/security")
    )
    lifecycle.stop(session, host, host.roles)
    lifecycle.start(session, host, host.roles)

    assert capabilities.docker
    assert capabilities.security_root_writable
    assert (
        (
            "/usr/local/bin/elesim-net",
            "namespace-check",
            "--dds-interface",
            "tailscale0",
            "--dds-address",
            "100.64.0.2",
            "--dds-peer",
            "100.64.0.2",
            "--dds-peer",
            "100.64.0.1",
            "--dds-peer",
            "100.64.0.3",
        ),
        True,
    ) in session.commands
    assert (
        (("/usr/local/bin/elesim-net", "configuration-check"), True)
        in session.commands
    )
    configure = next(
        argv for argv, _check in session.commands if "configure" in argv
    )

    assert "--dds-security-provisioning" in configure
    assert configure[configure.index("--dds-security-generation") + 1] == "g2"
    assert configure[configure.index("--dds-security-bundle") + 1] == (
        "/opt/elesim/security/current/keystore"
    )
    assert configure[configure.index("--dds-enclave") + 1] == "/elesim/lab"
    assert configure[configure.index("--sim-id") + 1] == "sim-main"
    assert configure[configure.index("--pilot-id") + 1] == "pilot-main"
    assert configure[configure.index("--ui-id") + 1] == "ui-main"
    assert configure[configure.index("--robot-id") + 1] == "robot-main"
    assert configure[configure.index("--turn-mode") + 1] == "managed"
    assert configure[configure.index("--turn-url") + 1] == (
        "turn:100.64.0.2:3478?transport=udp"
    )
    assert configure[configure.index("--turn-secret-file") + 1] == (
        "/opt/elesim/secrets/turn.secret"
    )
    compose_commands = [
        argv
        for argv, _check in session.commands
        if PurePosixPath(argv[0]).name == "elesim-compose"
    ]
    assert (
        "/usr/local/bin/elesim-compose",
        "-f",
        "/opt/elesim/containers/compose.yaml",
        "--progress",
        "quiet",
        "stop",
        "sim",
        "coturn",
    ) in compose_commands
    assert (
        "/usr/local/bin/elesim-compose",
        "-f",
        "/opt/elesim/containers/compose.yaml",
        "start",
        "sim",
        "coturn",
    ) in compose_commands


@pytest.mark.parametrize(
    "capabilities, message",
    [
        (RemoteCapabilities(False, True, False, False, "x86_64"), "requires Docker"),
        (RemoteCapabilities(True, True, False, False, "aarch64"), "requires an amd64"),
    ],
)
def test_runtime_read_only_security_does_not_bypass_runtime_requirements(
    capabilities: RemoteCapabilities, message: str
) -> None:
    with pytest.raises(RuntimeError, match=message):
        capabilities.require_for(_topology().host("server"), require_security_write=False)


def test_preflight_checks_writable_security_mount_not_read_only_install_prefix() -> None:
    topology = _topology()
    host = topology.host("server")

    class ManagerMountSession(LifecycleSession):
        def run(self, argv, *, check=True) -> RemoteCommandResult:
            values = tuple(argv)
            if values[:2] == ("test", "-w"):
                self.commands.append((values, check))
                # The manager sees the installation prefix through a read-only
                # home mount, while the exact security bind is writable.
                return RemoteCommandResult(
                    0 if values[2] == "/opt/elesim/security" else 1
                )
            return super().run(argv, check=check)

    session = ManagerMountSession()
    capabilities = InstalledElesimLifecycle(topology).preflight(
        session, host, PurePosixPath("/opt/elesim/security")
    )

    assert capabilities.security_root_writable
    assert ("test", "-w", "/opt/elesim/security") in {
        argv for argv, _check in session.commands
    }
    assert ("test", "-w", "/opt/elesim") not in {
        argv for argv, _check in session.commands
    }


def test_lifecycle_preflight_rejects_symlinked_managed_turn_secret() -> None:
    class SymlinkSession(LifecycleSession):
        def run(self, argv, *, check=True) -> RemoteCommandResult:
            if tuple(argv)[:2] == ("test", "-L"):
                return RemoteCommandResult(0)
            return super().run(argv, check=check)

    topology = _topology()
    with pytest.raises(RuntimeError, match="secret path is a symlink"):
        InstalledElesimLifecycle(topology).preflight(
            SymlinkSession(),
            topology.host("server"),
            PurePosixPath("/opt/elesim/security"),
        )


def test_lifecycle_preflight_rejects_symlinked_managed_turn_secret_ancestor() -> None:
    class AncestorSymlinkSession(LifecycleSession):
        def run(self, argv, *, check=True) -> RemoteCommandResult:
            values = tuple(argv)
            if values[:2] == ("test", "-L") and values[2] == "/opt/elesim/secrets":
                return RemoteCommandResult(0)
            return super().run(argv, check=check)

    topology = _topology()
    with pytest.raises(RuntimeError, match="secret path is a symlink"):
        InstalledElesimLifecycle(topology).preflight(
            AncestorSymlinkSession(),
            topology.host("server"),
            PurePosixPath("/opt/elesim/security"),
        )


def test_managed_turn_secret_must_stay_under_sim_install_root() -> None:
    host = _topology().host("server")
    state = {
        "network": {"turn_urls": ["turn:100.64.0.2:3478?transport=udp"]},
        "turn": {
            "mode": "managed",
            "realm": "elesim.local",
            "public_host": "100.64.0.2",
            "secret_file": "/etc/shadow",
        },
    }

    with pytest.raises(RuntimeError, match="under the Sim installation root"):
        _managed_turn_from_state(state, host)


def test_pending_managed_turn_uses_current_sim_address() -> None:
    host = _topology().host("server")
    state = {
        "network": {"turn_urls": []},
        "turn": {
            "mode": "managed",
            "realm": "elesim.local",
            "public_host": "",
            "secret_file": "/opt/elesim/secrets/turn.secret",
        },
    }

    assert _managed_turn_from_state(state, host) == {
        "turn_url": "turn:100.64.0.2:3478?transport=udp",
        "turn_realm": "elesim.local",
        "turn_public_host": "100.64.0.2",
        "turn_secret_file": "/opt/elesim/secrets/turn.secret",
    }


def test_runtime_doctor_requests_strict_peer_json() -> None:
    class DoctorSession:
        def __init__(self) -> None:
            self.commands: list[tuple[tuple[str, ...], bool]] = []

        def run(self, argv, *, check=True) -> RemoteCommandResult:
            command = tuple(argv)
            self.commands.append((command, check))
            return RemoteCommandResult(
                1,
                json.dumps({"ok": False, "results": []}),
                "peer is still pending\n",
            )

    topology = _topology()
    session = DoctorSession()
    report = InstalledElesimLifecycle(topology).runtime_doctor(
        session,
        topology.host("server"),
        ("pilot-main", "ui-main", ""),
        8.0,
    )

    assert report == {"ok": False, "results": []}
    assert len(session.commands) == 1
    command, check = session.commands[0]
    assert command[:3] == (
        "/usr/local/bin/elesim-net",
        "doctor",
        "--timeout",
    )
    assert 0.0 < float(command[3]) <= 8.0
    assert command[4:] == (
        "--json",
        "--strict-peers",
        "--readiness-only",
        "--expect-peer",
        "pilot-main",
        "--expect-peer",
        "ui-main",
    )
    assert check is False


def test_scoped_runtime_doctor_selects_registered_instance_view() -> None:
    class DoctorSession:
        def __init__(self) -> None:
            self.commands: list[tuple[str, ...]] = []

        def run(self, argv, *, check=True) -> RemoteCommandResult:
            command = tuple(argv)
            self.commands.append(command)
            return RemoteCommandResult(0, json.dumps({"ok": True, "results": []}), "")

    topology = _scoped_remote_topology()
    session = DoctorSession()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    lifecycle._validate_scoped_target = lambda *args, **kwargs: None

    report = lifecycle.runtime_doctor(
        session,
        topology.host("server"),
        ("ui-main",),
        8.0,
    )

    assert report == {"ok": True, "results": []}
    assert len(session.commands) == 1
    command = session.commands[0]
    assert command[0:2] == ("/usr/local/bin/elesim-net", "doctor")
    assert command[command.index("--instance-system") : command.index("--instance-system") + 4] == (
        "--instance-system",
        "lab",
        "--instance-role",
        "sim",
    )
    assert command[-2:] == ("--expect-peer", "ui-main")


def test_runtime_doctor_explains_non_json_remote_output() -> None:
    class DoctorSession:
        @staticmethod
        def run(_argv, *, check=True) -> RemoteCommandResult:
            return RemoteCommandResult(2, "build progress\n", "docker failed\n")

    topology = _topology()
    with pytest.raises(RuntimeError, match="invalid JSON.*server") as error:
        InstalledElesimLifecycle(topology).runtime_doctor(
            DoctorSession(), topology.host("server"), (), 4.0
        )
    assert "exit=2" in str(error.value)
    assert "stdout='build progress'" in str(error.value)
    assert "stderr='docker failed'" in str(error.value)


@pytest.mark.parametrize("status,stdout,expected_error", [
    pytest.param(0, '{"ok": true, "results": []}', None, id="healthy"),
    pytest.param(1, '{"ok": false, "results": []}', None, id="negative-report"),
    pytest.param(2, '{"ok": true}', "execution failed", id="command-failed"),
    pytest.param(1, '{"ok": true}', "execution failed", id="exit-conflicts-with-report"),
    pytest.param(0, '', "invalid JSON", id="empty-output"),
    pytest.param(0, 'build progress\n{"ok": true}', "invalid JSON", id="polluted-output"),
])
def test_doctor_separates_compose_warnings_and_execution_failures(status, stdout, expected_error):
    class DoctorSession:
        def run(self, argv, *, check=True):
            return RemoteCommandResult(status, stdout, "Found orphan containers\nNo services to build\n")

    topology = _topology()
    def probe():
        return InstalledElesimLifecycle(topology).runtime_doctor(
            DoctorSession(), topology.host("server"), (), 4.0
        )
    if expected_error:
        with pytest.raises(RuntimeError, match=expected_error) as error:
            probe()
        assert "server/" in str(error.value)
        assert f"exit={status}" in str(error.value)
    else:
        assert probe() == json.loads(stdout)


def test_runtime_network_check_never_mixes_ssh_ports_into_dds_preflight() -> None:
    raw = _topology().to_dict()
    raw["hosts"][1]["ssh"].update(
        {"port": 22, "identity_file": "", "auth_mode": "tailscale"}
    )
    topology = ConnectionTopology.from_dict(raw)
    session = LifecycleSession()

    InstalledElesimLifecycle(topology).runtime_network_check(
        session, topology.host("laptop")
    )

    probe = next(
        argv for argv, _check in session.commands if "namespace-check" in argv
    )
    assert "--tcp-peer" not in probe
    assert "100.64.0.2" in probe
    raw["hosts"][1]["ssh"]["host"] = raw["hosts"][1]["dds"]["address"]
    shared = ConnectionTopology.from_dict(raw)
    session = LifecycleSession()
    InstalledElesimLifecycle(shared).runtime_network_check(
        session, shared.host("laptop")
    )
    probe = next(
        argv for argv, _check in session.commands if "namespace-check" in argv
    )
    assert "--tcp-peer" not in probe
    assert "100.64.0.2" in probe


@pytest.mark.parametrize("network_mode", ["direct-host", "tailscale-sidecar"])
def test_runtime_preflight_combines_state_and_namespace_without_write_probe(
    network_mode: str,
) -> None:
    raw = _topology().to_dict()
    raw["security_profile"] = "trusted-network"
    topology = ConnectionTopology.from_dict(raw)
    host = topology.host("server")

    class RuntimePreflightSession(LifecycleSession):
        def run(self, argv, *, check=True):
            values = tuple(argv)
            if len(values) > 1 and values[1] == "runtime-preflight":
                self.commands.append((values, check))
                return RemoteCommandResult(
                    0,
                    json.dumps(
                        {
                            "schema_version": 1,
                            "install_state": {
                                "roles": ["sim"],
                                "assigned_roles": ["sim"],
                                "prefix": host.install_root,
                                "bin_dir": host.bin_dir,
                                "install_mode": "container",
                                "dds": {
                                    "security_profile": "trusted-network",
                                    "security_provisioning": "none",
                                },
                                "network": {"turn_urls": []},
                                "turn": {"mode": "none"},
                                "container_network": {"mode": network_mode},
                            },
                            "instance_state": None,
                            "namespace": {
                                "interface": host.dds.interface,
                                "address": host.dds.address,
                                "peers": list(topology.discovery_peers(host.host_id)),
                            },
                        }
                    ),
                )
            return super().run(argv, check=check)

    session = RuntimePreflightSession()
    capabilities = InstalledElesimLifecycle(topology).runtime_preflight(
        session, host, PurePosixPath("/opt/elesim/security")
    )

    command = next(argv for argv, _check in session.commands if "runtime-preflight" in argv)
    assert "--check-configuration" in command
    assert "--dds-interface" in command
    assert capabilities.docker
    assert not capabilities.security_root_writable
    assert not any("show" == argv[-1] for argv, _check in session.commands)
    assert not any("namespace-check" in argv for argv, _check in session.commands)
    assert not any(
        argv[-1] in {"/usr/bin/systemctl", "/etc/nv_tegra_release"}
        for argv, _check in session.commands
    )
    assert sum(argv == ("uname", "-m") for argv, _check in session.commands) == 1
    assert sum(
        "configuration-check" in argv for argv, _check in session.commands
    ) == (1 if network_mode == "tailscale-sidecar" else 0)


def test_runtime_turn_file_probe_checks_file_and_ancestors_in_one_call(tmp_path) -> None:
    tmp_path = tmp_path.resolve()
    root = tmp_path / "turn"
    root.mkdir()
    real = root / "secret"
    real.write_text("unused by the probe")
    link = tmp_path / "linked"
    link.symlink_to(root, target_is_directory=True)
    broken = root / "broken"
    broken.symlink_to(root / "missing")
    host = _scoped_remote_topology().host("server")
    commands = []

    def run(argv, **_kwargs):
        commands.append(argv)
        result = subprocess.run(argv, capture_output=True, text=True)
        assert not result.stdout
        return RemoteCommandResult(result.returncode, result.stdout, result.stderr)

    def check(path):
        secure_deployment._check_runtime_turn_file(
            SimpleNamespace(run=run), host, host.runtime_units[0], str(path),
            label="managed Coturn secret",
        )

    check(real)
    for path in (link / "secret", broken):
        with pytest.raises(RuntimeError, match="symlink"):
            check(path)
    for path in (root, root / "missing"):
        with pytest.raises(RuntimeError, match="file is missing"):
            check(path)
    assert len(commands) == 5


def test_lifecycle_status_ignores_manager_service() -> None:
    class StatusSession:
        def run(self, argv, *, check=True) -> RemoteCommandResult:
            return RemoteCommandResult(0, "manager\n")

    topology = _topology()
    status = InstalledElesimLifecycle(topology).status(
        StatusSession(), topology.host("laptop")
    )

    assert status["state"] == "stopped"
    assert status["running_roles"] == []
    assert status["containers_present"] is False


def test_lifecycle_status_counts_managed_coturn_for_sim_readiness() -> None:
    class SimStatusSession:
        def __init__(self, services: str) -> None:
            self.services = services

        def run(self, _argv, *, check=True) -> RemoteCommandResult:
            return RemoteCommandResult(0, self.services)

    topology = _topology()
    lifecycle = InstalledElesimLifecycle(topology)
    without_relay = lifecycle.status(
        SimStatusSession("sim\n"), topology.host("server")
    )
    assert without_relay["state"] == "degraded"
    assert without_relay["containers_present"] is True
    assert "managed Coturn" in without_relay["detail"]

    with_relay = lifecycle.status(
        SimStatusSession("sim\ncoturn\n"), topology.host("server")
    )
    assert with_relay["state"] == "running"
    assert with_relay["containers_present"] is True


def _instance_turn_state(turn_mode: str) -> dict:
    if turn_mode == "managed":
        turn = {
            "mode": "managed",
            "realm": "lab",
            "public_host": "100.64.0.2",
            "secret_file": "/opt/elesim/instances/lab/secrets/turn.secret",
        }
        urls = ["turn:100.64.0.2:49200?transport=udp"]
    elif turn_mode == "external":
        turn = {
            "mode": "external",
            "credential_file": "/run/turn/credentials.json",
        }
        urls = ["turn:relay.example:3478?transport=udp"]
    else:
        turn = {"mode": "none"}
        urls = []
    return {"system_id": "lab", "turn": turn, "turn_urls": urls}


@pytest.mark.parametrize(
    ("turn_mode", "running", "expected"),
    (
        ("external", "sim\n", "running"),
        ("none", "sim\n", "running"),
        ("managed", "sim\n", "degraded"),
        ("managed", "sim\ncoturn\n", "running"),
    ),
)
def test_scoped_status_uses_instance_turn_mode_for_coturn_readiness(
    turn_mode: str, running: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ScopedStatusSession:
        def run(self, argv, *, check=True) -> RemoteCommandResult:
            values = tuple(str(value) for value in argv)
            if values[:3] == ("/usr/local/bin/elesim-instance", "lab", "status"):
                return RemoteCommandResult(0, running)
            return RemoteCommandResult(0)

    instance_state = _instance_turn_state(turn_mode)
    topology = _scoped_remote_topology()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    monkeypatch.setattr(lifecycle, "_validate_scoped_target", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        lifecycle,
        "_scoped_instance_state",
        lambda *args, **kwargs: instance_state,
    )
    monkeypatch.setattr(lifecycle, "_gpu_devices", lambda *args, **kwargs: [])

    status = lifecycle.status(ScopedStatusSession(), topology.host("server"))

    assert status["state"] == expected
    if turn_mode == "managed" and running == "sim\n":
        assert "managed Coturn" in status["detail"]


def test_scoped_plan_normalizes_versioned_identity_for_manager() -> None:
    from elesim_connections.connections import ConnectionDeploymentRunner

    topology = _scoped_remote_topology()
    unit = topology.host("server").runtime_units[0]
    payload = {
        "identity": {"schema_version": 1, "install_uuid": SCOPED_INSTALL, "project": SCOPED_PROJECT},
        "compute": {}, "instance": None, "releases": [],
    }
    session = SimpleNamespace(run=lambda *_args, **_kwargs: RemoteCommandResult(0, json.dumps(payload)))
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    result = lifecycle.scoped_plan_snapshot(session, unit, "lab", "")

    assert result is not None
    assert ConnectionDeploymentRunner._validate_scoped_identity(result["identity"], unit) == (
        SCOPED_INSTALL, SCOPED_PROJECT,
    )


@pytest.mark.parametrize("turn_mode", ("managed", "external", "none"))
def test_scoped_verify_uses_instance_turn_mode_for_coturn_readiness(
    turn_mode: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ScopedVerifySession:
        def run(self, argv, *, check=True) -> RemoteCommandResult:
            values = tuple(str(value) for value in argv)
            if values[:3] == ("/usr/local/bin/elesim-instance", "lab", "status"):
                return RemoteCommandResult(0, "sim\n")
            return RemoteCommandResult(0, "")

    topology = _scoped_remote_topology()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    monkeypatch.setattr(lifecycle, "_validate_scoped_target", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        lifecycle,
        "snapshot",
        lambda *args, **kwargs: {
            "dds": {
                "system_id": "lab",
                "domain_id": topology.dds_graph.domain_id,
                "rmw_implementation": "rmw_cyclonedds_cpp",
                "discovery_mode": "static",
                "static_peers": ["100.64.0.2", "100.64.0.1"],
                "interface": "tailscale0",
                "security_profile": "trusted-network",
            }
        },
    )
    monkeypatch.setattr(
        lifecycle,
        "_scoped_instance_state",
        # The install-level snapshot deliberately contains no TURN data.
        lambda *args, **kwargs: _instance_turn_state(turn_mode),
    )

    if turn_mode == "managed":
        with pytest.raises(RuntimeError, match="managed Coturn is not running"):
            lifecycle.verify(
                ScopedVerifySession(), topology.host("server"), None, ("sim",)
            )
    else:
        lifecycle.verify(
            ScopedVerifySession(), topology.host("server"), None, ("sim",)
        )


def test_lifecycle_status_queries_configured_services_once_per_unit_and_poll() -> None:
    class ChangingStatusSession:
        def __init__(self) -> None:
            self.configured = "sim\ncoturn\ntailscale\n"
            self.created = self.configured
            self.config_calls = 0
            self.sidecar_calls = 0

        def run(self, argv, *, check=True) -> RemoteCommandResult:
            values = tuple(str(value) for value in argv)
            if values[-2:] == ("config", "--services"):
                self.config_calls += 1
                return RemoteCommandResult(0, self.configured)
            if values[-3:] == ("ps", "--all", "--services"):
                return RemoteCommandResult(0, self.created)
            if values[-4:] == ("ps", "--status", "running", "--services"):
                return RemoteCommandResult(0, self.configured)
            if values[-2:] == ("status", "--json"):
                self.sidecar_calls += 1
                return RemoteCommandResult(
                    0, '{"BackendState":"Running","IPv4":"100.64.0.2"}'
                )
            return RemoteCommandResult(0)

    topology = _topology()
    session = ChangingStatusSession()
    lifecycle = InstalledElesimLifecycle(topology)

    first = lifecycle.status(session, topology.host("server"))
    assert first["state"] == "running"
    assert first["containers_present"] is True
    assert session.config_calls == 1
    assert session.sidecar_calls == 1

    session.created = "sim\n"
    second = lifecycle.status(session, topology.host("server"))
    assert second["containers_present"] is False
    assert session.config_calls == 2
    assert session.sidecar_calls == 2

    session.configured = "sim\n"
    third = lifecycle.status(session, topology.host("server"))
    assert third["state"] == "degraded"
    assert third["containers_present"] is True
    assert session.config_calls == 3
    # No persistent cache: removing the configured sidecar stops its queries.
    assert session.sidecar_calls == 2


def test_lifecycle_status_reports_installed_role_gpu_policy() -> None:
    class SimStatusSession:
        def run(self, argv, *, check=True) -> RemoteCommandResult:
            values = tuple(str(value) for value in argv)
            if values[-2:] == ("config", "--services"):
                return RemoteCommandResult(0, "sim\ncoturn\n")
            if values[:2] == ("/usr/local/bin/elesim-net", "show"):
                return RemoteCommandResult(
                    0,
                    json.dumps(
                        {
                            "compute": {
                                "gpu_mode": "specific",
                                "gpu_device": "GPU-fixed-123",
                            }
                        }
                    ),
                )
            return RemoteCommandResult(0, "sim\ncoturn\n")

    topology = _topology()
    status = InstalledElesimLifecycle(topology).status(
        SimStatusSession(), topology.host("server")
    )

    assert status["gpu_policy"] == {
        "sim": {"mode": "specific", "device": "GPU-fixed-123"}
    }


@pytest.mark.parametrize(
    "failed_tail",
    (
        ("ps", "--all", "--services"),
        ("ps", "--status", "running", "--services"),
        ("config", "--services"),
    ),
)
def test_lifecycle_status_surfaces_compose_query_failures(
    failed_tail: tuple[str, ...],
) -> None:
    class FailedStatusSession:
        @staticmethod
        def run(argv, *, check=True) -> RemoteCommandResult:
            values = tuple(argv)
            if values[-len(failed_tail) :] == failed_tail:
                return RemoteCommandResult(7, "", "compose query failed\n")
            return RemoteCommandResult(0, "pilot\nui\n")

    topology = _topology()
    with pytest.raises(RemoteCommandError, match="compose query failed") as captured:
        InstalledElesimLifecycle(topology).status(
            FailedStatusSession(), topology.host("laptop")
        )

    assert captured.value.argv[-len(failed_tail) :] == failed_tail
    assert captured.value.result.exit_status == 7


def test_simulation_only_configuration_does_not_emit_robot_endpoint() -> None:
    topology = ConnectionTopology(
        "lab_sim",
        "trusted-network",
        (
            ManagedHost(
                "laptop",
                True,
                DdsEndpoint("100.64.0.40", "tailscale0"),
                None,
                (
                    RoleAssignment("pilot", "pilot-main"),
                    RoleAssignment("sim", "sim-main"),
                    RoleAssignment("ui", "ui-main"),
                ),
            ),
        ),
    ).validate()
    host = topology.host("laptop")
    session = LifecycleSession()
    lifecycle = InstalledElesimLifecycle(topology)

    lifecycle.configure(session, host, None, PurePosixPath("/opt/elesim/security"))

    configure = next(
        argv for argv, _check in session.commands if "configure" in argv
    )
    assert "--robot-id" not in configure
    assert configure[configure.index("--sim-id") + 1] == "sim-main"
    assert configure[configure.index("--turn-mode") + 1] == "none"
    assert "--clear-turn" in configure


@dataclass
class FakeOperations:
    host_id: str
    events: list[str]
    fail_once: str = ""

    def _event(self, name: str) -> None:
        rendered = f"{name}:{self.host_id}"
        self.events.append(rendered)
        if self.fail_once == name:
            self.fail_once = ""
            raise RuntimeError(rendered)

    def preflight(self, host):
        self._event("preflight")
        return RemoteCapabilities(
            docker=bool(host.runtime_units),
            systemd=bool(host.robot_units),
            jetson=host.jetson,
            security_root_writable=True,
            architecture="x86_64",
        )

    def runtime_network_check(self, _host):
        return None

    def capture_state(self, host):
        self._event("current")
        return HostActivationState("g1", {"dds": {}}, host.roles)

    def stage(self, _host, _bundle):
        self._event("stage")

    def discard_generation(self, _host, _generation):
        self._event("discard")

    def stop(self, _host, _roles=None):
        self._event("stop")

    def activate(self, _host, _generation):
        self._event("activate")

    def configure_topology(self, _host):
        self._event("configure")

    def start(self, _host, _roles=None):
        self._event("start")

    def build(self, _host, _output):
        self._event("build")

    def launch(self, _host):
        self._event("launch")

    def status(self, host):
        return {"running_roles": list(host.roles)}

    def verify(self, _host, _generation, _running_roles=()):
        self._event("verify")

    def verify_topology(self, _host, _running_roles=()):
        self._event("verify-topology")

    def rollback(self, _host, _previous):
        self._event("rollback")


def _rollout_parts(*, fail_host: str = "", fail_once: str = ""):
    topology = _topology()
    events: list[str] = []
    operations = {
        host.host_id: FakeOperations(
            host.host_id,
            events,
            fail_once=fail_once if host.host_id == fail_host else "",
        )
        for host in topology.hosts
    }
    bundles = {host.host_id: _bundle(host.host_id) for host in topology.hosts}
    return topology, events, operations, bundles


def test_issue_and_apply_preflights_before_issuing_generation() -> None:
    topology, events, operations, _bundles = _rollout_parts(
        fail_host="laptop", fail_once="preflight"
    )

    class Issuer:
        called = False

        def issue(self, _topology, _generation):
            self.called = True
            raise AssertionError("generation issuance must follow preflight")

    issuer = Issuer()
    with pytest.raises(RolloutError, match="during preflight"):
        GenerationRollout(topology, operations).issue_and_apply(issuer, "g2")

    assert issuer.called is False
    assert events == ["preflight:laptop"]


def test_issue_and_apply_captures_every_host_before_issuing_generation() -> None:
    topology, events, operations, bundles = _rollout_parts()

    class Issuer:
        def issue(self, _topology, _generation):
            assert events == [
                "preflight:laptop",
                "preflight:server",
                "preflight:robot",
                "current:laptop",
                "current:server",
                "current:robot",
            ]
            events.append("issue")
            return SimpleNamespace(
                generation="g2",
                bundles=bundles,
                activate_authority=lambda: None,
                rollback_authority=lambda: None,
            )

    result = GenerationRollout(topology, operations).issue_and_apply(Issuer(), "g2")

    assert result.generation == "g2"
    assert events[6] == "issue"


def test_simulation_only_trusted_rollout_accepts_one_compose_host() -> None:
    topology = ConnectionTopology(
        "lab_sim",
        "trusted-network",
        (
            ManagedHost(
                "laptop",
                True,
                DdsEndpoint("100.64.0.40", "tailscale0"),
                None,
                (
                    RoleAssignment("pilot", "pilot-main"),
                    RoleAssignment("sim", "sim-main"),
                    RoleAssignment("ui", "ui-main"),
                ),
            ),
        ),
    ).validate()
    events: list[str] = []
    operations = {"laptop": FakeOperations("laptop", events)}

    result = TopologyRollout(topology, operations).apply()

    assert result.previous_generations == {"laptop": "g1"}
    assert events[-1] == "verify-topology:laptop"


def test_rollout_stages_every_host_before_stopping_any_runtime() -> None:
    topology, events, operations, bundles = _rollout_parts()

    result = GenerationRollout(topology, operations).apply("g2", bundles)

    first_stop = next(i for i, event in enumerate(events) if event.startswith("stop:"))
    assert sorted(event for event in events[:first_stop] if event.startswith("stage:")) == [
        "stage:laptop", "stage:robot", "stage:server",
    ], events
    assert not any(event.startswith("stage:") for event in events[first_stop:]), events
    assert result.previous_generations == {
        "laptop": "g1",
        "server": "g1",
        "robot": "g1",
    }
    assert events[-3:] == ["verify:laptop", "verify:server", "verify:robot"]


def test_initial_security_rollout_does_not_start_roles_that_were_stopped() -> None:
    topology, events, _operations, bundles = _rollout_parts()

    class StoppedOperations(FakeOperations):
        def capture_state(self, host):
            self._event("current")
            return HostActivationState(
                None,
                {
                    "roles": list(host.roles),
                    "prefix": host.install_root,
                    "bin_dir": host.bin_dir,
                    "install_mode": host.install_mode,
                    "dds": {},
                },
                (),
            )

    stopped_operations = {
        host.host_id: StoppedOperations(host.host_id, events)
        for host in topology.hosts
    }

    GenerationRollout(topology, stopped_operations).apply("g2", bundles)

    assert not any(event.startswith("stop:") for event in events)
    assert not any(event.startswith("start:") for event in events)
    assert [event for event in events if event.startswith("verify:")] == [
        "verify:laptop",
        "verify:server",
        "verify:robot",
    ]


def test_rollout_failure_restores_every_switched_host_before_restart() -> None:
    topology, events, operations, bundles = _rollout_parts(
        fail_host="server", fail_once="verify"
    )

    with pytest.raises(RolloutError, match="during verify") as captured:
        GenerationRollout(topology, operations).apply("g2", bundles)

    assert captured.value.rollback_errors == ()
    recovery = events[events.index("verify:server") + 1:]
    assert [event for event in recovery if event.startswith(("rollback:", "start:"))] == [
        "rollback:robot",
        "rollback:server",
        "rollback:laptop",
        "start:laptop",
        "start:server",
        "start:robot",
    ], recovery


def test_rollout_failure_restores_switched_hosts_when_every_role_was_stopped() -> None:
    topology, events, _operations, bundles = _rollout_parts()

    class StoppedOperations(FakeOperations):
        def capture_state(self, host):
            self._event("current")
            return HostActivationState("g1", {"dds": {}}, ())

    operations = {
        host.host_id: StoppedOperations(
            host.host_id,
            events,
            fail_once="verify" if host.host_id == "server" else "",
        )
        for host in topology.hosts
    }

    with pytest.raises(RolloutError, match="during verify"):
        GenerationRollout(topology, operations).apply("g2", bundles)

    assert [event for event in events if event.startswith("rollback:")] == [
        "rollback:robot",
        "rollback:server",
        "rollback:laptop",
    ]
    assert not any(event.startswith("start:") for event in events)


def test_stage_failure_never_stops_a_runtime() -> None:
    topology, events, operations, bundles = _rollout_parts(
        fail_host="server", fail_once="stage"
    )

    with pytest.raises(RolloutError, match="during stage"):
        GenerationRollout(topology, operations).apply("g2", bundles)

    assert not any(event.startswith("stop:") for event in events)
    assert not any(event.startswith("rollback:") for event in events)


def test_authority_commit_failure_rolls_back_live_hosts() -> None:
    topology, events, operations, bundles = _rollout_parts()

    def fail_commit() -> None:
        raise RuntimeError("authority metadata write failed")

    with pytest.raises(RolloutError, match="commit-authority"):
        GenerationRollout(topology, operations).apply(
            "g2", bundles, commit=fail_commit
        )

    assert [event for event in events if event.startswith("rollback:")] == [
        "rollback:robot",
        "rollback:server",
        "rollback:laptop",
    ]


def test_progress_callback_cancellation_triggers_runtime_rollback() -> None:
    topology, events, operations, bundles = _rollout_parts()
    progress_events: list[tuple[str, str | None]] = []

    def cancel(phase: str, host_id: str | None) -> None:
        progress_events.append((phase, host_id))
        if (phase, host_id) == ("switch", "server"):
            raise RuntimeError("cancelled")

    with pytest.raises(RolloutError) as captured:
        GenerationRollout(topology, operations).apply(
            "g2", bundles, progress=cancel
        )

    assert str(captured.value.cause) == "cancelled"
    assert ("switch", "server") in progress_events
    assert "rollback:laptop" in events


def test_trusted_network_topology_rollout_changes_no_security_bundle() -> None:
    topology, events, operations, _bundles = _rollout_parts()
    raw = topology.to_dict()
    raw["security_profile"] = "trusted-network"
    trusted = ConnectionTopology.from_dict(raw)

    result = TopologyRollout(trusted, operations).apply()

    assert not any(event.startswith("stage:") for event in events)
    assert not any(event.startswith("activate:") for event in events)
    last_configure = max(
        index for index, event in enumerate(events) if event.startswith("configure:")
    )
    first_start = min(
        index for index, event in enumerate(events) if event.startswith("start:")
    )
    assert last_configure < first_start
    assert result.previous_generations["server"] == "g1"


@pytest.mark.parametrize("bad_identity", [False, True])
def test_remote_sim_preflight_batches_reads_and_checks_enrollment(bad_identity):
    topology = _scoped_remote_topology()
    host = topology.host("server")
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    unit = host.units[0]
    calls = []

    def run(argv, *, check=True):
        calls.append(argv)
        assert argv[:3] == ("python3", "-IBS", "-c")
        preflight, identity, arch = json.loads(argv[-1])
        assert preflight[1] == "runtime-preflight"
        assert preflight[-2:] == ["--instance-system", "lab"]
        assert identity == [preflight[0], "identity"]
        assert arch == ["uname", "-m"]
        payload = {
            "schema_version": 1,
            "namespace": {
                "interface": host.dds.interface,
                "address": host.dds.address,
                "peers": list(topology.discovery_peers(host.host_id)),
            },
            "instance_state": {"endpoints": [{"role": "sim"}], "turn": {"mode": "none"}},
            "install_state": {
                "roles": ["sim"], "assigned_roles": ["sim"],
                "prefix": unit.install_root, "bin_dir": unit.bin_dir,
                "install_mode": "container",
                "container_network": {"mode": "direct-host"},
                "dds": {"security_profile": "trusted-network", "security_provisioning": "none"},
                "network": {"turn_urls": []}, "turn": {"mode": "none"},
            },
        }
        owner = {
            "schema_version": 1, "project": SCOPED_PROJECT,
            "install_uuid": "foreign" if bad_identity else SCOPED_INSTALL,
        }
        return RemoteCommandResult(0, json.dumps([json.dumps(payload), json.dumps(owner), "x86_64\n"]))

    args = (SimpleNamespace(run=run), host, PurePosixPath("/opt/elesim/security"))
    if bad_identity:
        with pytest.raises(RuntimeError, match="identity mismatch"):
            lifecycle.runtime_preflight(*args)
    else:
        assert lifecycle.runtime_preflight(*args).architecture == "x86_64"
    assert len(calls) == 1


def test_inspection_channel_reads_fresh_state_and_rejects_unknown_commands(tmp_path):
    from elesim_connections.secure_deployment import _InspectionChannel

    class Client:
        def exec_command(self, command, timeout):
            import shlex
            self.process = subprocess.Popen(
                shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.process.stdout.channel = SimpleNamespace(
                settimeout=lambda seconds: None, close=self.process.stdin.close,
            )
            return self.process.stdin, self.process.stdout, self.process.stderr

    client = Client()
    state = tmp_path / "state.json"
    read = ("cat", str(state))
    channel = _InspectionChannel(client, (read,), 5)
    try:
        assert channel.query(("cat", str(tmp_path / "other"))) is None
        assert channel.query(read).exit_status != 0
        state.write_text("one")
        assert channel.query(read).stdout == "one"
        state.write_text("two")
        assert channel.query(read).stdout == "two"
    finally:
        channel.close()
        assert client.process.wait(timeout=5) == 0
        client.process.stdout.close()
        client.process.stderr.close()


@pytest.mark.parametrize("reply", [b"", b"[0,0]", b'[1,0,"",""]\n', b'[0,0,"*",""]\n'])
def test_inspection_channel_rejects_invalid_response(reply):
    from elesim_connections.secure_deployment import _InspectionChannel

    stream = io.BytesIO(reply)
    stream.channel = SimpleNamespace(settimeout=lambda seconds: None)
    client = SimpleNamespace(exec_command=lambda *a, **k: (io.BytesIO(), stream, io.BytesIO()))
    channel = _InspectionChannel(client, (("uname", "-m"),), 5)
    with pytest.raises((RuntimeError, ValueError)):
        channel.query(("uname", "-m"))


@pytest.mark.parametrize("status,body", [
    (3, None), (0, '{"system_id":"lab","role_compute":{"ui":{"gpu_mode":"inherit"}}}'),
    (0, None), (0, '{'), (0, '{"system_id":"another"}'), (1, None), (255, None),
])
def test_prepare_ui_policy_before_registration(status, body):
    topology = _scoped_remote_topology()
    lifecycle = InstalledElesimLifecycle(topology, scoped=True)
    reads = []

    class Session:
        def run(self, argv, *, check=True):
            if argv[1] == "show":
                return RemoteCommandResult(0, '{"compute":{"gpu_mode":"inherit"},"ui_compute":{"gpu_mode":"cpu"}}')
            if argv[:2] == ("python3", "-c"):
                return RemoteCommandResult(status)
            assert argv[0] == "cat"
            reads.append(argv)
            if body is None:
                raise secure_deployment.RemoteCommandError(argv, RemoteCommandResult(1, "", "missing"))
            return RemoteCommandResult(0, body)

    for _ in range(2):
        if status == 3 or (body and '"lab"' in body):
            policy, errors = lifecycle._gpu_policies(Session(), topology.host("laptop"))
            assert not errors
            assert policy["ui"]["selected_mode"] == ("cpu" if status == 3 else "inherit")
        else:
            with pytest.raises(RuntimeError, match="laptop/.*system=lab.*UI GPU"):
                lifecycle._gpu_policies(Session(), topology.host("laptop"))
    assert len(reads) == (2 if status == 0 else 0)


@pytest.mark.parametrize("denied", ["start", "stop", "is-active", None])
def test_robot_policy_queries_never_actuate(denied):
    calls = []
    def run(argv, *, check):
        calls.append(argv)
        assert not check
        if argv[:4] == ("sudo", "-n", "systemctl", "show"):
            return secure_deployment.RemoteCommandResult(0, "loaded")
        assert argv[:4] == ("sudo", "-n", "-l", "systemctl")
        assert argv[-1] == "elesim-robot.service"
        return secure_deployment.RemoteCommandResult(int(argv[4] == denied))
    unit = SimpleNamespace(roles=("robot",), unit_id="arm")
    session = SimpleNamespace(run=run)
    if denied:
        with pytest.raises(RuntimeError, match=f"edge/arm.*systemctl {denied}"):
            secure_deployment._check_robot_permissions(session, "edge", unit)
    else:
        secure_deployment._check_robot_permissions(session, "edge", unit)
        assert len(calls) == 5


@pytest.mark.parametrize("action", ["launch", "stop", "start", "status"])
def test_native_broker_never_falls_back_to_systemctl(monkeypatch, action):
    topology = _topology()
    host = topology.host("robot")
    unit = replace(host.primary_unit, install_uuid=SCOPED_INSTALL)
    host = replace(host, units=(unit,))
    manager = InstalledElesimLifecycle(topology, scoped=True)
    monkeypatch.setattr(manager, "_validate_scoped_target", lambda *args, **kwargs: None)
    calls = []
    class Session:
        def run(self, argv, **kwargs):
            if argv[:5] == ("python3", "-I", "-B", "-S", "-c"):
                assert "native-activation.json" in argv[5] and "control.json" in argv[5]
                return RemoteCommandResult(0, "managed")
            calls.append(argv)
            assert argv[0].endswith("/elesim-native") and argv[1:6] == (
                "--system", topology.system_id, "lifecycle", "--uuid", SCOPED_INSTALL)
            running = argv[-1] == "start"
            return RemoteCommandResult(0, json.dumps(dict(
                state="running" if running else "inactive", registered=True, containers_present=True,
                running_roles=["robot"] if running else [], owner=topology.system_id if running else "")))
    session = Session()
    if action == "status":
        assert manager.status(session, host, include_gpu_inventory=False)["state"] == "inactive"
    elif action == "launch":
        manager.launch(session, host)
    else:
        getattr(manager, action)(session, host, ("robot",))
    assert [c[-1] for c in calls] == ["start" if action == "launch" else action]


@pytest.mark.parametrize("action", ["launch", "stop", "start", "status"])
def test_versioned_native_rejects_legacy_systemctl_fallback(monkeypatch, action):
    topology = _topology()
    host = topology.host("robot")
    manager = InstalledElesimLifecycle(topology, scoped=True, require_managed_robot=True)
    monkeypatch.setattr(manager, "_validate_scoped_target", lambda *args, **kwargs: None)

    def run(argv, **kwargs):
        assert argv[:5] == ("python3", "-I", "-B", "-S", "-c")
        assert "native-activation.json" in argv[5]
        return RemoteCommandResult(0, "legacy")

    session = SimpleNamespace(run=run)
    with pytest.raises(RuntimeError, match="native activation broker"):
        if action == "status":
            manager.status(session, host, include_gpu_inventory=False)
        elif action == "launch":
            manager.launch(session, host)
        else:
            getattr(manager, action)(session, host, ("robot",))
