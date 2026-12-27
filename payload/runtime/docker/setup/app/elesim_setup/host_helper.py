"""Short-lived host broker for the containerized connection manager.

The manager receives neither the Docker daemon socket nor the tailscaled local
API.  This stdlib-only broker accepts only the generated EleSim runtime/Compose
command shapes and an optional bounded Tailscale TCP proxy on a private Unix
socket.
"""

from __future__ import annotations

import argparse
import base64
import ipaddress
import json
import math
import os
import re
import select
import shlex
import socket
import socketserver
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Sequence


_MAX_REQUEST = 256 * 1024
_MAX_OUTPUT = 64 * 1024
_MAX_PROXY_ERROR = 4 * 1024
_PROXY_CONNECT_TIMEOUT_S = 10.0
_DEFAULT_COMMAND_TIMEOUT_S = 5 * 60
_MAX_COMMAND_TIMEOUT_S = 30 * 60
# Up to four container installs and one native install can each spend two
# hours in prepare. Only the scoped version commands may use this budget.
VERSION_JOB_TIMEOUT_S = 12 * 60 * 60


def _command_limit(argv: Sequence[str]) -> int:
    if (len(argv) >= 3 and Path(argv[0]).name == "elesim"
            and argv[1] in {"update", "overwrite", "rollback", "create"}
            and argv[-1] != "--plan"):
        return VERSION_JOB_TIMEOUT_S
    return _MAX_COMMAND_TIMEOUT_S


_ROLES = frozenset({"pilot", "sim", "ui"})
# A scoped manager may inspect/build the install's immutable base context, but
# it must never use that context as an implicit runtime graph.  Per-system
# lifecycle is exposed only by ``elesim-instance``; accepting any of these
# Compose verbs here would let a legacy connection-manager operation start,
# stop, or recreate the install-wide role services behind that boundary.
_SCOPED_COMPOSE_MUTATIONS = frozenset(
    {
        "up",
        "down",
        "start",
        "stop",
        "restart",
        "kill",
        "rm",
        "pause",
        "unpause",
        "scale",
    }
)
_HOSTNAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")
_GPU_SELECTOR = re.compile(
    r"^(?:[0-9]{1,6}|GPU-[A-Za-z0-9_-]{1,124}|"
    r"MIG-GPU-[A-Za-z0-9_-]{1,116}/[0-9]+/[0-9]+)$"
)
_VIEWER_USER = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,31}$")


class HostHelperError(RuntimeError):
    pass


class _Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(
        self,
        socket_path: str,
        *,
        compose: Path,
        bin_dir: Path,
        project: str,
        tailscale_bin: Path | None,
        instance_system: str = "",
    ) -> None:
        self.compose = compose.resolve()
        self.bin_dir = bin_dir.resolve()
        self.project = project
        self.tailscale_bin = tailscale_bin
        self.instance_system = instance_system
        super().__init__(socket_path, _Handler)


class _Handler(socketserver.StreamRequestHandler):
    def setup(self) -> None:
        super().setup()
        self._reply_lock = threading.Lock()

    def handle(self) -> None:
        try:
            line = self.rfile.readline(_MAX_REQUEST + 1)
            if not line or len(line) > _MAX_REQUEST or not line.endswith(b"\n"):
                raise HostHelperError("invalid host-helper request framing")
            request = json.loads(line.decode("utf-8"))
            if not isinstance(request, dict):
                raise HostHelperError("host-helper request must be an object")
            operation = request.get("operation")
            if operation == "run":
                self._run(request)
            elif operation == "upload":
                self._upload(request)
            elif operation == "tailscale-nc":
                self._tailscale_nc(request)
            else:
                raise HostHelperError("unsupported host-helper operation")
        except (HostHelperError, OSError, ValueError, json.JSONDecodeError) as exc:
            self._reply({"ok": False, "error": str(exc)[:1024]})

    @property
    def helper(self) -> _Server:
        return self.server  # type: ignore[return-value]

    def _run(self, request: dict[str, object]) -> None:
        raw = request.get("argv")
        if not isinstance(raw, list) or not raw or not all(
            isinstance(value, str) and "\x00" not in value for value in raw
        ):
            raise HostHelperError("host-helper argv is invalid")
        argv = tuple(raw)
        _validate_command(
            argv,
            compose=self.helper.compose,
            bin_dir=self.helper.bin_dir,
            project=self.helper.project,
            instance_system=self.helper.instance_system,
        )
        stream = request.get("stream", False)
        if not isinstance(stream, bool):
            raise HostHelperError("host-helper stream flag is invalid")
        raw_timeout = request.get("timeout_s", _DEFAULT_COMMAND_TIMEOUT_S)
        if isinstance(raw_timeout, bool):
            raise HostHelperError("host-helper timeout is invalid")
        try:
            timeout_s = float(raw_timeout)
        except (TypeError, ValueError) as exc:
            raise HostHelperError("host-helper timeout is invalid") from exc
        limit = _command_limit(argv)
        if not math.isfinite(timeout_s) or not 0 < timeout_s <= limit:
            raise HostHelperError(
                f"host-helper timeout must be in (0, {limit:g}]"
            )

        def emit(name: str, chunk: bytes) -> None:
            if not self._reply(
                {
                    "type": "output",
                    "stream": name,
                    "data": base64.b64encode(chunk).decode("ascii"),
                }
            ):
                # The manager may time out and close its helper socket while
                # a long Docker build is still producing output.  Propagate
                # that disconnect into ``_run_bounded`` so it terminates the
                # child instead of leaving an orphan build behind.
                raise BrokenPipeError("host-helper client disconnected")

        returncode, stdout, stderr, out_cut, err_cut = _run_bounded(
            argv,
            on_output=emit if stream else None,
            cancelled=self._client_disconnected,
            timeout_s=timeout_s,
        )
        self._reply(
            {
                "ok": True,
                "type": "result",
                "returncode": returncode,
                "stdout": base64.b64encode(stdout).decode("ascii"),
                "stderr": base64.b64encode(stderr).decode("ascii"),
                "stdout_truncated": out_cut,
                "stderr_truncated": err_cut,
            }
        )

    def _upload(self, request: dict[str, object]) -> None:
        raw_path = request.get("path")
        raw_data = request.get("data")
        raw_mode = request.get("mode", 0o600)
        if not isinstance(raw_path, str) or not raw_path.startswith("/"):
            raise HostHelperError("host-helper upload path is invalid")
        try:
            path = Path(raw_path)
            data = base64.b64decode(str(raw_data), validate=True)
            mode = int(raw_mode)
        except (ValueError, TypeError):
            raise HostHelperError("host-helper upload payload is invalid")
        root = (self.helper.compose.parent.parent / "maintenance" / ".connection-scoped").resolve()
        try:
            candidate = path.resolve(strict=False)
        except OSError as exc:
            raise HostHelperError("host-helper upload path is invalid") from exc
        if root not in candidate.parents or path.is_symlink() or len(data) > 1024 * 1024:
            raise HostHelperError("host-helper upload escapes the scoped staging root")
        current = path
        while True:
            if current.is_symlink():
                raise HostHelperError("host-helper upload path contains a symlink")
            if current == current.parent:
                break
            current = current.parent
        if mode not in {0o600, 0o644}:
            raise HostHelperError("host-helper upload mode is invalid")
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(path, "xb") as stream:
            stream.write(data)
        path.chmod(mode)
        self._reply({"ok": True, "type": "result", "returncode": 0,
                     "stdout": "", "stderr": ""})

    def _tailscale_nc(self, request: dict[str, object]) -> None:
        binary = self.helper.tailscale_bin
        if binary is None:
            raise HostHelperError("host Tailscale CLI is unavailable")
        host = request.get("host")
        port = request.get("port")
        target = _normalize_tailscale_target(host) if isinstance(host, str) else None
        if target is None:
            raise HostHelperError("invalid Tailscale target")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise HostHelperError("invalid Tailscale target port")
        process = subprocess.Popen(
            (str(binary), "nc", target, str(port)),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            initial = _wait_tailscale_proxy(
                process,
                target=target,
                port=port,
                timeout_s=_PROXY_CONNECT_TIMEOUT_S,
            )
        except BaseException:
            _terminate_process(process)
            raise
        if not self._reply({"ok": True}):
            _terminate_process(process)
            return
        try:
            self.connection.sendall(initial)
        except (BrokenPipeError, ConnectionResetError, OSError):
            _terminate_process(process)
            return

        stderr_worker = threading.Thread(
            target=_drain_pipe,
            args=(process.stderr,),
            daemon=True,
        )
        stderr_worker.start()

        def upload() -> None:
            assert process.stdin is not None
            try:
                while True:
                    data = self.connection.recv(32 * 1024)
                    if not data:
                        break
                    process.stdin.write(data)
                    process.stdin.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                # The SSH/Tailscale peer is allowed to close its half of the
                # stream first after a successful command.  This is teardown,
                # not a failed rollout; the reader side will reap the proxy.
                return
            finally:
                try:
                    process.stdin.close()
                except (OSError, ValueError):
                    pass

        worker = threading.Thread(target=upload, daemon=True)
        worker.start()
        assert process.stdout is not None
        try:
            while True:
                # BufferedReader.read(size) may wait for the complete size.
                # SSH starts with tiny, bidirectional banner/KEX packets, so
                # forwarding must release whatever the pipe currently has.
                data = os.read(process.stdout.fileno(), 32 * 1024)
                if not data:
                    break
                try:
                    self.connection.sendall(data)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    # The client went away while the proxied command was
                    # shutting down.  Do not turn that normal EOF into a
                    # second traceback from the request handler.
                    break
        finally:
            try:
                process.stdout.close()
            except (OSError, ValueError):
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    def _reply(self, payload: dict[str, object]) -> bool:
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"
        with self._reply_lock:
            try:
                self.connection.sendall(encoded)
            except (BrokenPipeError, ConnectionResetError, OSError):
                # A disconnected proxy cannot receive an error response.
                return False
        return True

    def _client_disconnected(self) -> bool:
        """Detect a closed request socket even while a child is quiet."""

        try:
            readable, _writable, _exceptional = select.select(
                [self.connection], [], [], 0
            )
        except (OSError, ValueError):
            return True
        if not readable:
            return False
        try:
            data = self.connection.recv(
                1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
            )
        except BlockingIOError:
            return False
        except (ConnectionResetError, OSError):
            return True
        return data == b""


def _wait_tailscale_proxy(
    process: subprocess.Popen[bytes],
    *,
    target: str,
    port: int,
    timeout_s: float,
) -> bytes:
    """Wait for the remote SSH banner before declaring the proxy usable."""

    assert process.stdout is not None
    assert process.stderr is not None
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    error = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _terminate_process(process)
            raise HostHelperError(
                f"host Tailscale nc timed out waiting for SSH at {target}:{port}"
            )
        readable, _writable, _exceptional = select.select(
            [process.stdout, process.stderr], [], [], min(remaining, 0.1)
        )
        if process.stdout in readable:
            data = os.read(process.stdout.fileno(), 32 * 1024)
            if data:
                return data
        if process.stderr in readable and len(error) < _MAX_PROXY_ERROR:
            chunk = os.read(
                process.stderr.fileno(), _MAX_PROXY_ERROR - len(error)
            )
            error.extend(chunk)
        returncode = process.poll()
        if returncode is not None:
            if len(error) < _MAX_PROXY_ERROR:
                error.extend(process.stderr.read(_MAX_PROXY_ERROR - len(error)))
            detail = " ".join(
                error.decode("utf-8", errors="replace").strip().split()
            )
            suffix = f": {detail}" if detail else ""
            raise HostHelperError(
                f"host Tailscale nc failed for {target}:{port} "
                f"(exit {returncode}){suffix}"
            )


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _drain_pipe(pipe: object) -> None:
    if pipe is None:
        return
    try:
        while os.read(pipe.fileno(), 32 * 1024):  # type: ignore[attr-defined]
            pass
    except (OSError, ValueError):
        pass


def _validate_command(
    argv: Sequence[str], *, compose: Path, bin_dir: Path, project: str,
    instance_system: str = "",
) -> None:
    # An unbound GUI editor may address validated systems in this installation.
    # Keep it truthy so install-wide mutation prohibitions still apply; an
    # empty value retains the separate legacy helper behavior.
    net = str(bin_dir / "elesim-net")
    if argv[0] == net and len(argv) >= 2 and argv[1] in {
        "show",
        "identity",
        "releases",
        "configuration-check",
        "namespace-check",
        "runtime-preflight",
        "configure",
        "restore-snapshot",
        "doctor",
    }:
        if instance_system and argv[1] in {"configure", "restore-snapshot"}:
            raise HostHelperError(
                "scoped host helper refuses install-wide elesim-net mutation; "
                "use the exact elesim-instance registration command"
            )
        if instance_system and argv[1] == "runtime-preflight":
            arguments = tuple(argv[2:])
            try:
                index = arguments.index("--instance-system")
                selected_system = arguments[index + 1]
            except (ValueError, IndexError):
                selected_system = next(
                    (
                        value.split("=", 1)[1]
                        for value in arguments
                        if value.startswith("--instance-system=")
                    ),
                    "",
                )
            if selected_system and instance_system not in {"*", selected_system}:
                raise HostHelperError(
                    "runtime preflight system does not match this manager"
                )
        return
    tailscale = str(bin_dir / "elesim-tailscale")
    if tuple(argv) in {
        (tailscale, "start"),
        (tailscale, "login"),
        (tailscale, "login", "--if-needed"),
        (tailscale, "status"),
        (tailscale, "status", "--json"),
    }:
        return
    if tuple(argv) == ("docker", "version", "--format", "{{.Server.Version}}"):
        return
    status = str(bin_dir / "elesim-status")
    if tuple(argv) == (status, "--gpu-devices"):
        return
    if tuple(argv) == (status,) and not instance_system:
        return
    viewer_cleanup = str(bin_dir / "elesim-viewer-cleanup")
    if tuple(argv) == (viewer_cleanup,):
        if instance_system:
            raise HostHelperError(
                "scoped host helper refuses install-wide viewer cleanup"
            )
        return
    if argv[0] == str(bin_dir / "elesim"):
        if len(argv) < 3:
            raise HostHelperError("operator wrapper requires a system id")
        action, system, rest = argv[1], argv[2], tuple(argv[3:])
        if action == "create" and instance_system:
            if (len(rest) not in (4, 5) or rest[0] != "--from" or rest[1] == system
                    or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", system)
                    or rest[4:] not in {(), ("--without-robot",)}):
                raise HostHelperError("invalid scoped create request")
            # A new ID is not the scope of this manager. Only its saved
            # system is allowed as the template, with no replacement flags.
            system, rest = rest[1], rest[2:4]
        if instance_system not in {"", "*"} and system != instance_system:
            raise HostHelperError("scoped lifecycle system does not match this manager")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", system):
            raise HostHelperError("scoped lifecycle system is invalid")
        if action == "down" and not rest:
            return
        if instance_system:
            if action == "versions" and rest == ("--hosts",):
                return
            if action in {"versions", "freeze", "discard-update", "recover-update"} and not rest:
                return
            if action == "create" and rest[0] == "--commit" and re.fullmatch(r"[0-9a-fA-F]{1,40}", rest[1]):
                return
            if action in {"update", "overwrite", "rollback"}:
                if action == "overwrite":
                    if not rest or not re.fullmatch(r"[0-9a-fA-F]{1,40}", rest[0]):
                        raise HostHelperError("invalid overwrite commit")
                    rest = rest[1:]
                if rest == ("--plan",) or (
                    len(rest) == 2 and rest[0] == "--review" and re.fullmatch(r"[0-9a-f]{64}", rest[1])
                ):
                    return
            if (action in {"track", "create"} and len(rest) >= 2 and rest[0] == "--branch"
                    and rest[2:] in {(), ("--exclude-from-all",)}):
                from .source_target import validate_branch

                try:
                    validate_branch(rest[1])
                except ValueError as exc:
                    raise HostHelperError("invalid tracking branch") from exc
                return
        raise HostHelperError("operator wrapper accepts only down or a scoped version command")
    instance = str(bin_dir / "elesim-instance")
    if argv[0] == instance:
        if len(argv) < 3:
            raise HostHelperError("scoped lifecycle command is incomplete")
        system, action = argv[1], argv[2]
        if instance_system not in {"", "*"} and system != instance_system:
            raise HostHelperError("scoped lifecycle system does not match this manager")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", system):
            raise HostHelperError("scoped lifecycle system is invalid")
        if action not in {"up", "down", "status", "logs", "cleanup-images"}:
            raise HostHelperError("scoped lifecycle action is invalid")
        remainder = tuple(argv[3:])
        if action == "up":
            if remainder not in {(), ("--no-build",), ("--preflight",), ("--defer-image-cleanup",)}:
                raise HostHelperError("invalid scoped up option")
        elif remainder:
            raise HostHelperError("scoped lifecycle command has unsupported options")
        return
    register = str(bin_dir / "elesim-register")
    if argv[0] == register:
        if len(argv) < 2 or argv[1] not in {
            "register",
            "replace",
            "remove",
            "cleanup-staging",
        }:
            raise HostHelperError("scoped registration command is invalid")
        # The wrapper itself owns argument parsing and release/security
        # validation.  Keep the broker boundary narrow: no shell, no Docker
        # project selector, and only the exact system selected for this
        # manager.  In particular, a failed upload may clean only its own
        # system's generation staging directory.
        if any("\x00" in value for value in argv[1:]):
            raise HostHelperError("scoped registration command contains NUL")
        if instance_system:
            try:
                system_index = argv.index("--system", 2)
                system = argv[system_index + 1]
            except (ValueError, IndexError):
                raise HostHelperError(
                    "scoped registration system is missing or incomplete"
                )
            if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", system):
                raise HostHelperError("scoped registration system is invalid")
            if instance_system != "*" and system != instance_system:
                raise HostHelperError(
                    "scoped registration system does not match this manager"
                )
        if argv[1] == "cleanup-staging":
            if (
                len(argv) != 6
                or argv[2] != "--system"
                or not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", argv[3])
                or (instance_system != "*" and argv[3] != instance_system)
            ):
                raise HostHelperError("staging cleanup command is invalid")
            if argv[4] != "--security-generation" or not re.fullmatch(
                r"[a-z0-9][a-z0-9_.-]{0,95}", argv[5]
            ):
                raise HostHelperError("staging cleanup generation is invalid")
        return
    runtime_up = str(bin_dir / "elesim-up")
    if argv[0] == runtime_up:
        option_end = 1
        no_build = False
        viewer = False
        cuda_visible = False
        viewer_user = False
        while option_end < len(argv):
            option = argv[option_end]
            if option == "--no-build":
                if no_build:
                    raise HostHelperError("--no-build may only be specified once")
                no_build = True
                option_end += 1
                continue
            if option == "--view":
                if viewer:
                    raise HostHelperError("--view may only be specified once")
                viewer = True
                option_end += 1
                continue
            if option == "--cuda-visible-devices":
                if cuda_visible or option_end + 1 >= len(argv):
                    raise HostHelperError("CUDA_VISIBLE_DEVICES option is invalid")
                value = str(argv[option_end + 1])
                if value and not _GPU_SELECTOR.fullmatch(value):
                    raise HostHelperError("CUDA_VISIBLE_DEVICES option is invalid")
                cuda_visible = True
                option_end += 2
                continue
            if option == "--viewer-user":
                if (
                    viewer_user
                    or option_end + 1 >= len(argv)
                    or not _VIEWER_USER.fullmatch(argv[option_end + 1])
                ):
                    raise HostHelperError("Viewer SSH user option is invalid")
                viewer_user = True
                option_end += 2
                continue
            break
        if not no_build:
            raise HostHelperError("connection-manager launches must use --no-build")
        services = tuple(argv[option_end:])
        _validate_runtime_services(services)
        if viewer and "sim" not in services:
            raise HostHelperError("--view requires the Sim service")
        if viewer_user and not viewer:
            raise HostHelperError("--viewer-user requires --view")
        return
    compose_wrapper = str(bin_dir / "elesim-compose")
    option_end = 1
    while option_end < len(argv):
        option = argv[option_end]
        if option == "--elesim-cuda-visible-devices":
            if option_end + 1 >= len(argv):
                raise HostHelperError("CUDA_VISIBLE_DEVICES option is missing a value")
            value = str(argv[option_end + 1])
            if value and not _GPU_SELECTOR.fullmatch(value):
                raise HostHelperError("CUDA_VISIBLE_DEVICES option is invalid")
            option_end += 2
            continue
        if option == "--elesim-sim-viewer":
            if option_end + 1 >= len(argv) or argv[option_end + 1] not in {"0", "1"}:
                raise HostHelperError("Sim viewer option is invalid")
            option_end += 2
            continue
        break
    # The generated wrapper pins the project through the Compose file's
    # top-level ``name``.  Accept that canonical form as well as the older
    # explicit ``-p <project>`` form used by legacy wrappers; never accept an
    # arbitrary project selector.  This keeps legacy manager lifecycle calls
    # working while preserving the host-helper's path/project boundary.
    prefixes = (
        (
            compose_wrapper,
            *argv[1:option_end],
            "-p",
            project,
            "-f",
            str(compose),
        ),
        (compose_wrapper, *argv[1:option_end], "-f", str(compose)),
    )
    progress_prefixes = (
        (
            compose_wrapper,
            "--progress",
            "plain",
            "-p",
            project,
            "-f",
            str(compose),
        ),
        (
            compose_wrapper,
            "--progress",
            "plain",
            "-f",
            str(compose),
        ),
    )
    matched_progress_prefix = next(
        (
            candidate
            for candidate in progress_prefixes
            if tuple(argv[: len(candidate)]) == candidate
        ),
        None,
    )
    if matched_progress_prefix is not None:
        suffix = tuple(argv[len(matched_progress_prefix) :])
        if suffix and suffix[0] == "build":
            _validate_roles(suffix[1:])
            return
        raise HostHelperError("Compose progress output is allowed only for builds")
    matched_prefix = next(
        (
            candidate
            for candidate in prefixes
            if tuple(argv[: len(candidate)]) == candidate
        ),
        None,
    )
    if matched_prefix is None:
        raise HostHelperError("Docker command escapes the managed Compose project")
    suffix = tuple(argv[len(matched_prefix) :])
    if suffix[:2] == ("--progress", "quiet"):
        quiet_suffix = suffix[2:]
        if instance_system and quiet_suffix and quiet_suffix[0] in _SCOPED_COMPOSE_MUTATIONS:
            raise HostHelperError(
                "scoped host helper refuses install-wide Compose lifecycle; "
                "use the exact elesim-instance command"
            )
        if quiet_suffix and quiet_suffix[0] == "stop":
            _validate_runtime_services(quiet_suffix[1:])
            return
        raise HostHelperError("quiet Compose progress is allowed only for stop")
    if instance_system and suffix and suffix[0] in _SCOPED_COMPOSE_MUTATIONS:
        raise HostHelperError(
            "scoped host helper refuses install-wide Compose lifecycle; "
            "use the exact elesim-instance command"
        )
    has_runtime_options = option_end > 1
    if has_runtime_options and suffix[:3] != (
        "up",
        "-d",
        "--no-build",
    ):
        raise HostHelperError(
            "runtime launch options are allowed only for an up lifecycle"
        )
    if suffix in {
        ("config", "--quiet"),
        ("config", "--services"),
        ("ps", "--all", "--services"),
        ("ps", "--status", "running", "--services"),
    }:
        return
    if suffix and suffix[0] in {"start", "stop", "build"}:
        services = suffix[1:]
        if suffix[0] == "build":
            _validate_roles(services)
        else:
            _validate_runtime_services(services)
        return
    if suffix[:3] == ("up", "-d", "--no-build"):
        _validate_runtime_services(suffix[3:])
        return
    raise HostHelperError("Docker command is not an allowed EleSim lifecycle action")


def _validate_roles(values: Sequence[str]) -> None:
    if not values or len(set(values)) != len(values) or not set(values).issubset(_ROLES):
        raise HostHelperError("Docker lifecycle role selection is invalid")


def _validate_runtime_services(values: Sequence[str]) -> None:
    """Validate role services plus the Sim-owned managed Coturn service."""

    services = tuple(values)
    if not services:
        raise HostHelperError("Docker lifecycle must name at least one service")
    roles = services
    if services[-1] == "coturn":
        roles = services[:-1]
        if "sim" not in roles:
            raise HostHelperError("Coturn may only accompany the Sim service")
    _validate_roles(roles)


def _normalize_tailscale_target(value: str) -> str | None:
    """Normalize an optional bracketed IP literal for the Tailscale CLI."""

    text = str(value).strip()
    if not text:
        return None
    unbracketed = text
    if text.startswith("[") or text.endswith("]"):
        if not (text.startswith("[") and text.endswith("]")):
            return None
        unbracketed = text[1:-1]
    try:
        address = ipaddress.ip_address(unbracketed)
    except ValueError:
        return text if _HOSTNAME.fullmatch(text) else None
    if address.is_unspecified or address.is_multicast:
        return None
    return unbracketed


def _run_bounded(
    argv: Sequence[str],
    *,
    on_output: Callable[[str, bytes], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    timeout_s: float = _DEFAULT_COMMAND_TIMEOUT_S,
) -> tuple[int, bytes, bytes, bool, bool]:
    if not math.isfinite(float(timeout_s)) or not 0 < float(timeout_s) <= _command_limit(argv):
        raise ValueError("host-helper command timeout is out of bounds")
    process = subprocess.Popen(tuple(argv), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    results: dict[str, tuple[bytes, bool]] = {}
    failures: list[Exception] = []

    def drain(name: str, stream: object) -> None:
        retained = bytearray()
        truncated = False
        try:
            while True:
                chunk = os.read(stream.fileno(), 32 * 1024)  # type: ignore[attr-defined]
                if not chunk:
                    break
                if on_output is not None:
                    on_output(name, chunk)
                retained.extend(chunk)
                if len(retained) > _MAX_OUTPUT:
                    del retained[: len(retained) - _MAX_OUTPUT]
                    truncated = True
        except Exception as exc:
            failures.append(exc)
            process.terminate()
        finally:
            results[name] = bytes(retained), truncated

    workers = (
        threading.Thread(target=drain, args=("stdout", process.stdout), daemon=True),
        threading.Thread(target=drain, args=("stderr", process.stderr), daemon=True),
    )
    for worker in workers:
        worker.start()
    deadline = time.monotonic() + float(timeout_s)
    cancelled_error: BaseException | None = None
    timeout_error: TimeoutError | None = None
    while True:
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(tuple(argv), float(timeout_s))
            returncode = process.wait(timeout=min(0.1, remaining))
            break
        except subprocess.TimeoutExpired:
            expired = time.monotonic() >= deadline
            if not expired and (cancelled is None or not cancelled()):
                continue
            process.terminate()
            try:
                returncode = process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                returncode = process.wait()
            if expired:
                timeout_error = TimeoutError(
                    f"host-helper command timed out after {float(timeout_s):.1f} seconds: "
                    f"{shlex.join(tuple(str(value) for value in argv))}"
                )
            else:
                cancelled_error = BrokenPipeError("host-helper client disconnected")
            break
    for worker in workers:
        worker.join()
    if failures:
        raise failures[0]
    if cancelled_error is not None:
        raise cancelled_error
    if timeout_error is not None:
        raise timeout_error
    stdout, out_cut = results["stdout"]
    stderr, err_cut = results["stderr"]
    return returncode, stdout, stderr, out_cut, err_cut


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="elesim-host-helper")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--compose", type=Path, required=True)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--instance-system", default="")
    parser.add_argument("--tailscale-bin", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    socket_path = Path(args.socket)
    if not socket_path.is_absolute() or socket_path.exists():
        raise SystemExit("host-helper socket must be a new absolute path")
    compose = args.compose.resolve(strict=True)
    bin_dir = args.bin_dir.resolve(strict=True)
    net = bin_dir / "elesim-net"
    if net.is_symlink() or not net.is_file() or not os.access(net, os.X_OK):
        raise SystemExit("managed elesim-net wrapper is unavailable")
    tailscale_bin = None
    if args.tailscale_bin is not None:
        candidate = args.tailscale_bin.resolve(strict=True)
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise SystemExit("Tailscale CLI is not executable")
        tailscale_bin = candidate
    server = _Server(
        str(socket_path),
        compose=compose,
        bin_dir=bin_dir,
        project=str(args.project),
        tailscale_bin=tailscale_bin,
        instance_system=str(args.instance_system),
    )
    os.chmod(socket_path, 0o600)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        return 130
    finally:
        server.server_close()
        if socket_path.exists() or socket_path.is_symlink():
            socket_path.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
