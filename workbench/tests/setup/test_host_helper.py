import base64
import json
import os
import socket
import threading
import time
from pathlib import Path

import pytest

from elesim_setup.host_helper import (
    HostHelperError,
    VERSION_JOB_TIMEOUT_S,
    _Server,
    _command_limit,
    _validate_command,
    _normalize_tailscale_target,
)
from elesim_setup.host_proxy import _upload_stdin, main as host_proxy_main
from elesim_connections.secure_deployment import _run_through_host_helper


def _paths() -> tuple[Path, Path]:
    return Path("/opt/elesim/containers/compose.yaml"), Path("/opt/elesim/bin")


def _compose_wrapper(bin_dir: Path) -> str:
    return str(bin_dir / "elesim-compose")


def test_host_helper_allows_only_fixed_compose_lifecycle_shapes() -> None:
    compose, bin_dir = _paths()
    _validate_command(
        (str(bin_dir / "elesim-status"), "--gpu-devices"),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
    )

    prefix = (
        _compose_wrapper(bin_dir),
        "-p",
        "elesim-runtime",
        "-f",
        str(compose),
    )
    for suffix in (
        ("config", "--quiet"),
        ("config", "--services"),
        ("ps", "--all", "--services"),
        ("ps", "--status", "running", "--services"),
        ("build", "pilot", "ui"),
        ("stop", "sim"),
        ("stop", "sim", "coturn"),
        ("start", "pilot"),
        ("up", "-d", "--no-build", "pilot", "sim", "coturn"),
    ):
        _validate_command(
            (*prefix, *suffix),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )
    _validate_command(
        (
            _compose_wrapper(bin_dir),
            "--progress",
            "plain",
            "-p",
            "elesim-runtime",
            "-f",
            str(compose),
            "build",
            "pilot",
            "ui",
        ),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
    )
    _validate_command(
        (
            str(bin_dir / "elesim-up"),
            "--no-build",
            "--cuda-visible-devices",
            "2",
            "--view",
            "--viewer-user",
            "operator",
            "sim",
            "coturn",
        ),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
    )
    with pytest.raises(HostHelperError):
        _validate_command(
            (
                str(bin_dir / "elesim-up"),
                "--no-build",
                "--view",
                "--viewer-user",
                "operator;id",
                "sim",
            ),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )
    with pytest.raises(HostHelperError, match="requires --view"):
        _validate_command(
            (
                str(bin_dir / "elesim-up"),
                "--no-build",
                "--viewer-user",
                "operator",
                "sim",
            ),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )
    _validate_command(
        (str(bin_dir / "elesim-viewer-cleanup"),),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
    )

    _validate_command(
        (
            _compose_wrapper(bin_dir),
            "--elesim-cuda-visible-devices",
            "2",
            "--elesim-sim-viewer",
            "1",
            *prefix[1:],
            "up",
            "-d",
            "--no-build",
            "sim",
        ),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
    )


def test_host_helper_bounds_runtime_launch_options() -> None:
    compose, bin_dir = _paths()
    prefix = (
        _compose_wrapper(bin_dir),
        "-p",
        "elesim-runtime",
        "-f",
        str(compose),
    )
    for options in (
        ("--elesim-cuda-visible-devices", "gpu0"),
        ("--elesim-sim-viewer", "2"),
    ):
        with pytest.raises(HostHelperError):
            _validate_command(
                (
                    _compose_wrapper(bin_dir),
                    *options,
                    *prefix[1:],
                    "up",
                    "-d",
                    "--no-build",
                    "sim",
                ),
                compose=compose,
                bin_dir=bin_dir,
                project="elesim-runtime",
            )
    with pytest.raises(HostHelperError, match="only for an up"):
        _validate_command(
            (
                _compose_wrapper(bin_dir),
                "--elesim-cuda-visible-devices",
                "2",
                *prefix[1:],
                "start",
                "sim",
            ),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )
    with pytest.raises(HostHelperError, match="must use --no-build"):
        _validate_command(
            (str(bin_dir / "elesim-up"), "--view", "sim"),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )
    with pytest.raises(HostHelperError, match="requires the Sim"):
        _validate_command(
            (str(bin_dir / "elesim-up"), "--no-build", "--view", "pilot"),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )
    with pytest.raises(HostHelperError):
        _validate_command(
            (str(bin_dir / "elesim-viewer-cleanup"), "--all"),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )


def test_host_helper_rejects_direct_docker_access() -> None:
    compose, bin_dir = _paths()
    for argv in (
        ("docker", "run", "--privileged", "alpine"),
        ("docker", "compose", "-p", "elesim-runtime", "-f", str(compose), "stop", "pilot"),
    ):
        with pytest.raises(HostHelperError, match="escapes the managed Compose project"):
            _validate_command(argv, compose=compose, bin_dir=bin_dir, project="elesim-runtime")


@pytest.mark.parametrize(
    "project, path, options, action, reason",
    [
        ("other", None, (), ("stop", "pilot"), "escapes the managed Compose project"),
        ("elesim-runtime", "/tmp/compose.yaml", (), ("build", "pilot"), "escapes the managed Compose project"),
        ("elesim-runtime", None, (), ("build", "manager"), "role selection"),
        ("elesim-runtime", None, (), ("down",), "not an allowed EleSim lifecycle action"),
        ("elesim-runtime", None, ("--progress", "plain"), ("start", "pilot"), "allowed only for builds"),
        ("elesim-runtime", None, (), ("up", "-d", "--no-build", "coturn"), "Coturn may only accompany"),
    ],
    ids=["project", "compose-file", "manager-build", "down", "progress-on-start", "coturn-alone"],
)
def test_host_helper_rejects_daemon_escape_shapes(project, path, options, action, reason) -> None:
    compose, bin_dir = _paths()
    args = (*options, "-p", project, "-f", path or str(compose), *action)
    boundary = dict(compose=compose, bin_dir=bin_dir, project="elesim-runtime")
    with pytest.raises(HostHelperError, match="escapes the managed Compose project"):
        _validate_command(("docker", "compose", *args), **boundary)
    with pytest.raises(HostHelperError, match=reason):
        _validate_command((_compose_wrapper(bin_dir), *args), **boundary)


def test_host_helper_limits_network_cli_to_installed_wrapper() -> None:
    compose, bin_dir = _paths()
    _validate_command(
        (str(bin_dir / "elesim-tailscale"), "start"),
        compose=compose, bin_dir=bin_dir, project="elesim-runtime",
    )
    _validate_command(
        (str(bin_dir / "elesim-tailscale"), "login", "--if-needed"),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
    )
    for selector in ("GPU-fixed-123", "MIG-GPU-abc/1/2"):
        _validate_command(
            (
                str(bin_dir / "elesim-up"),
                "--no-build",
                "--cuda-visible-devices",
                selector,
                "sim",
            ),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )
    _validate_command(
        (str(bin_dir / "elesim-net"), "show"),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
    )
    _validate_command(
        (str(bin_dir / "elesim-net"), "configuration-check"),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
    )
    _validate_command(
        (str(bin_dir / "elesim-net"), "namespace-check"),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
    )
    _validate_command(
        (
            str(bin_dir / "elesim-net"),
            "runtime-preflight",
            "--instance-system",
            "lab",
        ),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
        instance_system="lab",
    )
    with pytest.raises(HostHelperError, match="does not match"):
        _validate_command(
            (
                str(bin_dir / "elesim-net"),
                "runtime-preflight",
                "--instance-system",
                "other",
            ),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
            instance_system="lab",
        )
    with pytest.raises(HostHelperError):
        _validate_command(
            ("/tmp/elesim-net", "show"),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )
    with pytest.raises(HostHelperError):
        _validate_command(
            (str(bin_dir / "elesim-net"), "uninstall"),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )


def test_host_helper_scoped_staging_cleanup_is_manager_system_bound() -> None:
    compose, bin_dir = _paths()
    register = str(bin_dir / "elesim-register")
    valid = (
        register,
        "cleanup-staging",
        "--system",
        "alpha",
        "--security-generation",
        "g1",
    )
    _validate_command(
        valid,
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
        instance_system="alpha",
    )
    for invalid in (
        (*valid[:3], "bravo", *valid[4:]),
        (*valid[:5], "../g1"),
        (*valid[:5], "G1"),
    ):
        with pytest.raises(HostHelperError):
            _validate_command(
                invalid,
                compose=compose,
                bin_dir=bin_dir,
                project="elesim-runtime",
                instance_system="alpha",
            )


def test_host_helper_rejects_unscoped_compose_up() -> None:
    compose, bin_dir = _paths()
    with pytest.raises(HostHelperError, match="at least one service"):
        _validate_command(
            (
                _compose_wrapper(bin_dir),
                "-p",
                "elesim-runtime",
                "-f",
                str(compose),
                "up",
                "-d",
                "--no-build",
            ),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )


def test_host_helper_rejects_remove_orphans_on_compose_up() -> None:
    compose, bin_dir = _paths()
    with pytest.raises(HostHelperError):
        _validate_command(
            (
                _compose_wrapper(bin_dir),
                "-p",
                "elesim-runtime",
                "-f",
                str(compose),
                "up",
                "-d",
                "--no-build",
                "--remove-orphans",
                "sim",
            ),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime",
        )


def test_tailscale_target_accepts_ipv6_and_rejects_path_values() -> None:
    assert _normalize_tailscale_target("fd7a:115c:a1e0::1234") == "fd7a:115c:a1e0::1234"
    assert _normalize_tailscale_target("[fd7a:115c:a1e0::1234]") == "fd7a:115c:a1e0::1234"
    assert _normalize_tailscale_target("sim.example") == "sim.example"
    assert _normalize_tailscale_target("/tmp/socket") is None
    assert _normalize_tailscale_target("sim example") is None


def test_tailscale_stream_releases_small_banner_before_eof(tmp_path: Path) -> None:
    compose = tmp_path / "compose.yaml"
    compose.write_text("services: {}\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    proxy = tmp_path / "tailscale"
    proxy.write_text(
        "#!/usr/bin/env python3\n"
        "import os\n"
        "os.write(1, b'SSH-2.0-test\\r\\n')\n"
        "data = os.read(0, 4)\n"
        "os.write(1, b'echo:' + data)\n",
        encoding="utf-8",
    )
    proxy.chmod(0o755)
    socket_path = tmp_path / "helper.sock"
    server = _Server(
        str(socket_path),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
        tailscale_bin=proxy,
    )
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(1)
            connection.connect(str(socket_path))
            connection.sendall(
                json.dumps(
                    {"operation": "tailscale-nc", "host": "100.64.0.2", "port": 22}
                ).encode("utf-8")
                + b"\n"
            )
            assert _recv_line(connection) == b'{"ok":true}\n'
            banner = b"SSH-2.0-test\r\n"
            assert _recv_exact(connection, len(banner)) == banner
            connection.sendall(b"kex!")
            connection.shutdown(socket.SHUT_WR)
            assert _recv_exact(connection, 9) == b"echo:kex!"
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=1)


def test_tailscale_stream_rejects_failed_connection_before_success(
    tmp_path: Path,
) -> None:
    compose = tmp_path / "compose.yaml"
    compose.write_text("services: {}\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    proxy = tmp_path / "tailscale"
    proxy.write_text(
        "#!/bin/sh\n"
        "printf 'peer is offline or SSH is disabled\\n' >&2\n"
        "exit 7\n",
        encoding="utf-8",
    )
    proxy.chmod(0o755)
    socket_path = tmp_path / "helper.sock"
    server = _Server(
        str(socket_path),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
        tailscale_bin=proxy,
    )
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(1)
            connection.connect(str(socket_path))
            connection.sendall(
                b'{"operation":"tailscale-nc","host":"100.64.0.2","port":22}\n'
            )
            response = json.loads(_recv_line(connection))
        assert response["ok"] is False
        assert "exit 7" in response["error"]
        assert "peer is offline or SSH is disabled" in response["error"]
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=1)


def test_host_proxy_reports_helper_refusal_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Connection:
        response = bytearray(b'{"ok":false,"error":"peer offline"}\n')

        @staticmethod
        def connect(_path: str) -> None:
            pass

        @staticmethod
        def sendall(_content: bytes) -> None:
            pass

        def recv(self, _size: int) -> bytes:
            if not self.response:
                return b""
            return bytes((self.response.pop(0),))

        @staticmethod
        def close() -> None:
            pass

    monkeypatch.setattr(
        "elesim_setup.host_proxy.socket.socket", lambda *_args: Connection()
    )

    assert host_proxy_main(
        ("--socket", "/run/elesim/helper.sock", "nc", "100.64.0.2", "22")
    ) == 2
    error = capsys.readouterr().err
    assert "elesim-host-proxy: peer offline" in error
    assert "Traceback" not in error


def test_host_proxy_upload_treats_peer_close_as_normal_eof() -> None:
    left, right = socket.socketpair()
    input_fd = os.open(os.devnull, os.O_RDONLY)
    try:
        right.close()
        _upload_stdin(left, input_fd)
    finally:
        os.close(input_fd)
        left.close()


def test_host_helper_streams_actual_command_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compose = tmp_path / "compose.yaml"
    compose.write_text("services: {}\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "elesim-compose"
    wrapper.write_text(
        "#!/bin/sh\nexec docker compose \"$@\"\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/usr/bin/env python3\n"
        "import os, time\n"
        "os.write(1, b'#1 loading build definition\\n')\n"
        "time.sleep(0.05)\n"
        "os.write(2, b'#2 building role image\\n')\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    socket_path = tmp_path / "helper.sock"
    server = _Server(
        str(socket_path),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
        tailscale_bin=None,
    )
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    output: list[tuple[str, str]] = []
    try:
        result = _run_through_host_helper(
            (
                    str(wrapper),
                    "--progress",
                "plain",
                "-p",
                "elesim-runtime",
                "-f",
                str(compose),
                "build",
                "pilot",
            ),
            socket_path=str(socket_path),
            timeout_s=2,
            output=lambda stream, text: output.append((stream, text)),
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=1)

    assert result.exit_status == 0
    assert ("stdout", "#1 loading build definition\n") in output
    assert ("stderr", "#2 building role image\n") in output


def test_host_helper_enforces_client_command_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compose = tmp_path / "compose.yaml"
    compose.write_text("services: {}\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "elesim-compose"
    wrapper.write_text(
        "#!/bin/sh\nexec docker compose \"$@\"\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/usr/bin/env python3\n"
        "import time\n"
        "time.sleep(2)\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    socket_path = tmp_path / "helper.sock"
    server = _Server(
        str(socket_path),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
        tailscale_bin=None,
    )
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        with pytest.raises(RuntimeError, match="command timed out"):
            _run_through_host_helper(
                (
                    str(wrapper),
                    "-p",
                    "elesim-runtime",
                    "-f",
                    str(compose),
                    "up",
                    "-d",
                    "--no-build",
                    "pilot",
                ),
                socket_path=str(socket_path),
                timeout_s=0.8,
            )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=1)


def test_host_helper_terminates_command_when_stream_client_disconnects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compose = tmp_path / "compose.yaml"
    compose.write_text("services: {}\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "elesim-compose"
    wrapper.write_text(
        "#!/bin/sh\nexec docker compose \"$@\"\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    pid_file = tmp_path / "child.pid"
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "os.write(1, b'#1 long build\\n')\n"
        "while True: time.sleep(0.05)\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    socket_path = tmp_path / "helper.sock"
    server = _Server(
        str(socket_path),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime",
        tailscale_bin=None,
    )
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        connection.settimeout(1)
        connection.connect(str(socket_path))
        connection.sendall(
            json.dumps(
                {
                    "operation": "run",
                    "argv": [
                        str(wrapper),
                        "--progress",
                        "plain",
                        "-p",
                        "elesim-runtime",
                        "-f",
                        str(compose),
                        "build",
                        "pilot",
                    ],
                    "stream": True,
                }
            ).encode("utf-8")
            + b"\n"
        )
        frame = json.loads(_recv_line(connection))
        assert base64.b64decode(frame["data"]) == b"#1 long build\n"
        connection.close()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not pid_file.exists():
            time.sleep(0.01)
        assert pid_file.exists()
        child_pid = int(pid_file.read_text(encoding="utf-8"))
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)
        else:
            pytest.fail("host helper left a child build running after disconnect")
    finally:
        try:
            connection.close()
        except OSError:
            pass
        server.shutdown()
        server.server_close()
        worker.join(timeout=1)


def test_host_proxy_releases_small_stdin_packet_before_eof() -> None:
    left, right = socket.socketpair()
    read_fd, write_fd = os.pipe()
    worker = threading.Thread(target=_upload_stdin, args=(left, read_fd), daemon=True)
    worker.start()
    try:
        right.settimeout(1)
        os.write(write_fd, b"kex")
        assert _recv_exact(right, 3) == b"kex"
    finally:
        os.close(write_fd)
        worker.join(timeout=1)
        os.close(read_fd)
        left.close()
        right.close()


def _recv_line(connection: socket.socket) -> bytes:
    result = bytearray()
    while not result.endswith(b"\n"):
        result.extend(_recv_exact(connection, 1))
    return bytes(result)


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    result = bytearray()
    while len(result) < size:
        chunk = connection.recv(size - len(result))
        assert chunk, f"host helper closed after {len(result)} of {size} bytes"
        result.extend(chunk)
    return bytes(result)


def test_editor_helper_accepts_valid_systems_but_not_install_mutation():
    compose, bin_dir = _paths()
    kwargs = dict(compose=compose, bin_dir=bin_dir,
                  project="elesim-runtime-0123456789abcdef", instance_system="*")
    _validate_command((str(bin_dir / "elesim-status"), "--gpu-devices"), **kwargs)
    with pytest.raises(HostHelperError):
        _validate_command((str(bin_dir / "elesim-status"),), **kwargs)
    for system in ("lab", "second"):
        _validate_command((str(bin_dir / "elesim-instance"), system, "status"), **kwargs)
    with pytest.raises(HostHelperError):
        _validate_command((str(bin_dir / "elesim-instance"), "../bad", "up"), **kwargs)
    with pytest.raises(HostHelperError):
        _validate_command((str(bin_dir / "elesim-net"), "configure"), **kwargs)


def test_host_helper_scoped_dispatcher_is_bound_to_manager_system() -> None:
    compose, bin_dir = _paths()
    instance = str(bin_dir / "elesim-instance")
    _validate_command(
        (instance, "lab", "up", "--no-build"),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime-0123456789abcdef",
        instance_system="lab",
    )
    with pytest.raises(HostHelperError, match="does not match"):
        _validate_command(
            (instance, "other", "status"),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime-0123456789abcdef",
            instance_system="lab",
        )


def test_host_helper_scoped_manager_cannot_use_install_compose_lifecycle() -> None:
    compose, bin_dir = _paths()
    prefix = (
        _compose_wrapper(bin_dir),
        "-p",
        "elesim-runtime-0123456789abcdef",
        "-f",
        str(compose),
    )
    for action in ("up", "down", "start", "stop", "restart", "rm"):
        with pytest.raises(HostHelperError, match="install-wide Compose lifecycle"):
            _validate_command(
                (*prefix, action, "sim"),
                compose=compose,
                bin_dir=bin_dir,
                project="elesim-runtime-0123456789abcdef",
                instance_system="lab",
            )

    # Read-only inspection and an immutable-context build remain available to
    # update/release tooling.  Instance lifecycle itself is a separate exact
    # dispatcher command and is covered by the neighboring test.
    for suffix in (
        ("config", "--quiet"),
        ("ps", "--status", "running", "--services"),
        ("build", "pilot", "sim"),
    ):
        _validate_command(
            (*prefix, *suffix),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime-0123456789abcdef",
            instance_system="lab",
        )
    _validate_command(
        (
            _compose_wrapper(bin_dir),
            "-f",
            str(compose),
            "config",
            "--quiet",
        ),
        compose=compose,
        bin_dir=bin_dir,
        project="elesim-runtime-0123456789abcdef",
        instance_system="lab",
    )
    with pytest.raises(HostHelperError):
        _validate_command(
            (
                *prefix[:1],
                "-p",
                "other-project",
                "-f",
                str(compose),
                "config",
                "--quiet",
            ),
            compose=compose,
            bin_dir=bin_dir,
            project="elesim-runtime-0123456789abcdef",
            instance_system="lab",
        )


@pytest.mark.parametrize(
    "arguments, rejection",
    [
        (("down", "test"), None),
        (("down", "other"), "system does not match"),
        (("down", "../test"), "system does not match"),
        (("down", "test", "--purge"), "accepts only down"),
        (("up", "test"), "accepts only down"),
    ],
)
def test_operator_down_is_scoped_to_manager_system(arguments, rejection) -> None:
    compose, bin_dir = _paths()
    options = dict(compose=compose, bin_dir=bin_dir,
                   project="elesim-test", instance_system="test")
    command = (str(bin_dir / "elesim"), *arguments)
    if rejection is None:
        _validate_command(command, **options)
    else:
        with pytest.raises(HostHelperError, match=rejection):
            _validate_command(command, **options)


def test_quiet_compose_progress_is_allowed_only_for_validated_stop() -> None:
    compose, bin_dir = _paths()
    options = dict(compose=compose, bin_dir=bin_dir, project="elesim-test")
    prefix = (str(bin_dir / "elesim-compose"), "-f", str(compose), "--progress", "quiet")
    _validate_command((*prefix, "stop", "sim"), **options)
    with pytest.raises(HostHelperError, match="allowed only for stop"):
        _validate_command((*prefix, "up", "sim"), **options)
    with pytest.raises(HostHelperError, match="role selection"):
        _validate_command((*prefix, "stop", "foreign"), **options)
    with pytest.raises(HostHelperError, match="exact elesim-instance"):
        _validate_command(
            (*prefix, "stop", "sim"),
            **{**options, "instance_system": "test"},
        )


@pytest.mark.parametrize("arguments", [
    ("versions", "test"), ("versions", "test", "--hosts"),
    ("update", "test", "--review", "a"*64), ("update", "test", "--plan"),
    ("overwrite", "test", "a", "--review", "0"*64), ("overwrite", "test", "B" * 40, "--plan"),
    ("rollback", "test", "--plan"), ("rollback", "test", "--review", "1"*64),
    ("freeze", "test"), ("discard-update", "test"), ("recover-update", "test"),
    ("create", "experiment_2", "--from", "test", "--branch", "feature/demo", "--without-robot"),
    ("create", "other", "--from", "test", "--commit", "A"),
    ("track", "test", "--branch", "feat/my-ik"),
    ("track", "test", "--branch", "demo", "--exclude-from-all"),
])
def test_manager_can_only_request_scoped_version_operations(arguments):
    compose, bin_dir = _paths()
    command = (str(bin_dir / "elesim"), *arguments)
    for system in ("*", "test"):
        _validate_command(command, compose=compose, bin_dir=bin_dir, project="p", instance_system=system)
    for system in ("foreign", ""):
        with pytest.raises(HostHelperError):
            _validate_command(command, compose=compose, bin_dir=bin_dir, project="p", instance_system=system)


@pytest.mark.parametrize("arguments", [
    ("update",), ("update", "--installation"), ("update", "test", "--all"),
    ("update", "test"), ("overwrite", "test", "a"), ("rollback", "test"),
    ("update", "test", "--review", "0" * 63), ("update", "test", "--review", "g" * 64),
    ("freeze", "test", "--all"), ("discard-update", "test", "--force"),
    ("create", "test", "--from", "test", "--branch", "main"),
    ("create", "../other", "--from", "test", "--branch", "main"),
    ("create", "other", "--from", "test", "--branch", "../main"),
    ("create", "other", "--from", "test", "--branch", "main", "--replace"),
    ("create", "other", "--from", "test", "--commit", "HEAD"),
    ("create", "other", "--from", "test", "--branch"),
    ("create", "other", "--from", "test", "--branch", "x", "--without-robot", "--force"),
    ("remove", "test", "--all-hosts"), ("_version-host", "test", "irrelevant"),
    ("versions", "test", "--plan"), ("versions", "test", "--hosts", "foreign"),
    ("overwrite", "test", "9" * 41),
    ("overwrite", "test", "--plan"), ("overwrite", "test", "1234", "--force"),
    ("track", "test", "--branch", "../main"), ("track", "test", "--branch", "-h"),
    ("track", "test", "--branch", "main", "--exec", "false"),
])
def test_manager_rejects_version_command_injection(arguments):
    compose, bin_dir = _paths()
    with pytest.raises(HostHelperError):
        _validate_command((str(bin_dir / "elesim"), *arguments),
                          compose=compose, bin_dir=bin_dir, project="p", instance_system="*")


def test_extended_deadline_only_for_long_running_version_changes():
    _, bin_dir = _paths()
    operator = str(bin_dir / "elesim")
    for args in [("update", "test", "--review", "a"*64),
                 ("create", "other", "--from", "test", "--branch", "main")]:
        assert _command_limit((operator, *args)) == VERSION_JOB_TIMEOUT_S > 5 * 7200
    for args in [("update", "test", "--plan"), ("track", "test", "--branch", "main"),
                 ("down", "test"), ("versions", "test")]:
        assert _command_limit((operator, *args)) == 1800
