"""Loopback-only browser wizard for EleSim installation."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .capabilities import HostCapabilities, detect_host_capabilities
from .install_progress import InstallCancelled, InstallProgress
from .network import detect_tailscale, is_tailscale_interface
from .profiles import normalize_roles
from .request import SetupRequest


InstallRunner = Callable[[SetupRequest, Callable[[str], None]], None]
_MAX_BODY_BYTES = 1_048_576


def web_root() -> Path:
    return Path(__file__).resolve().parent / "setup_web"


def _setup_tailscale_interfaces() -> tuple[str, ...]:
    """Return host interfaces that the setup container may safely prefill.

    The bootstrap runs the wizard in a temporary container, so the container
    cannot inspect the Jetson's kernel interfaces directly. Bootstrap passes
    the host-only names through an environment variable. Direct invocation
    still probes the local namespace as a convenience.
    """

    raw = os.environ.get("ELESIM_HOST_TAILSCALE_INTERFACES", "")
    values = tuple(
        value
        for value in (item.strip() for item in raw.split(","))
        if is_tailscale_interface(value)
    )
    if values:
        return tuple(dict.fromkeys(values))
    detected = detect_tailscale()
    return (detected.interface,) if detected.available and detected.interface else ()


@dataclass
class InstallJob:
    status: str = "idle"
    logs: list[str] = field(default_factory=list)
    error: str = ""
    started_at: float | None = None
    finished_at: float | None = None

    def snapshot(self) -> dict[str, object]:
        return {
            "status": self.status,
            "logs": list(self.logs),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class WizardApplication:
    def __init__(
        self,
        *,
        source_root: Path,
        invocation_dir: Path,
        capabilities: HostCapabilities,
        repository: str,
        ref: str,
        token: str,
        runner: InstallRunner,
        allowed_roots: Sequence[Path] | None = None,
    ) -> None:
        self.source_root = source_root.expanduser().resolve()
        self.invocation_dir = invocation_dir.expanduser().resolve()
        self.capabilities = capabilities
        self.repository = repository
        self.ref = ref
        self.token = token
        home = Path.home().resolve()
        roots = allowed_roots or (home, self.invocation_dir)
        self.allowed_roots = tuple(dict.fromkeys(path.expanduser().resolve() for path in roots))
        self.runner = runner
        self.tailscale_interfaces = _setup_tailscale_interfaces()
        self.job = InstallJob()
        self._job_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self.release_command: Path | None = None
        self.developer_command: Path | None = None
        self.close_requested = False

    def context(self) -> dict[str, object]:
        return {
            "repository": self.repository,
            "ref": self.ref,
            "defaults": {
                "prefix": str(self.invocation_dir),
                "bin_dir": str(self.invocation_dir / "bin"),
                "developer_workspace": str(self.invocation_dir),
                "dds_system_id": "elesim",
                "dds_domain_id": 1,
                "dds_rmw_implementation": "rmw_cyclonedds_cpp",
                "dds_discovery_mode": "multicast",
                "dds_static_peers": "",
                "dds_interface": "",
                "dds_security_profile": "sros2",
                "dds_security_provisioning": "managed",
                "dds_keystore": "",
                "dds_enclave": "",
            },
            "tailscale": {
                "interfaces": list(self.tailscale_interfaces),
                "default_interface": self.tailscale_interfaces[0]
                if self.tailscale_interfaces
                else "",
            },
            "capabilities": self.capabilities.to_dict(),
            "allowed_roots": [str(path) for path in self.allowed_roots],
        }

    def list_directories(self, requested: Path) -> dict[str, object]:
        directory = requested.expanduser().resolve()
        self._require_allowed(directory)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        children: list[dict[str, str]] = []
        try:
            entries = sorted(directory.iterdir(), key=lambda path: path.name.casefold())
        except OSError as exc:
            raise PermissionError(str(exc)) from exc
        for child in entries:
            try:
                resolved = child.resolve()
                self._require_allowed(resolved)
                if child.is_dir():
                    children.append(
                        {"name": child.name, "path": str(resolved), "kind": "directory"}
                    )
            except (OSError, PermissionError):
                continue
        parent = directory.parent.resolve()
        return {
            "path": str(directory),
            "parent": str(parent) if parent != directory and self._is_allowed(parent) else "",
            "directories": children,
        }

    def build_request(self, payload: Mapping[str, Any]) -> SetupRequest:
        trusted = dict(payload)
        trusted["source_root"] = str(self.source_root)
        trusted["repository"] = self.repository
        trusted["ref"] = self.ref
        request = SetupRequest.from_dict(trusted)
        roles = normalize_roles(request.roles)
        if "sim" in roles and request.dds.security_profile == "sros2":
            if request.turn.mode != "managed":
                raise ValueError(
                    "SROS2 Sim installation requires the managed TURN included with Sim. "
                    "An existing relay cannot be selected in the installer"
                )
        elif "sim" in roles and request.turn.mode != "none":
            raise ValueError(
                "trusted-network Sim uses direct ICE only, so TURN cannot be specified"
            )
        if "sim" not in roles and request.turn.mode != "none":
            raise ValueError(
                "TURN is included only with Sim installations. External relays cannot "
                "be specified for a new installation"
            )
        self._require_allowed(request.prefix)
        self._require_allowed(request.bin_dir)
        for child in request.installation_requests():
            self._require_allowed(child.prefix)
            self._require_allowed(child.bin_dir)
        developer_workspace = request.developer_attachment.workspace_path
        if developer_workspace is not None:
            self._require_allowed(developer_workspace)
        keystore = request.dds.keystore_path
        if keystore is not None:
            self._require_allowed(keystore)
        turn_secret = request.turn.secret_path
        if turn_secret is not None:
            self._require_allowed(turn_secret)
        identity = request.ssh.identity_file.strip()
        if identity:
            identity_path = Path(identity).expanduser().resolve()
            self._require_allowed(identity_path)
            if not identity_path.is_file():
                raise FileNotFoundError(identity_path)
        return request.validate(self.capabilities)

    def validate_request(self, payload: Mapping[str, Any]) -> dict[str, object]:
        request = self.build_request(payload)
        return {
            "roles": list(request.roles),
            "prefix": str(request.prefix),
            "bin_dir": str(request.bin_dir),
            "robot_prefix": (str(request.installation_requests()[1].prefix)
                             if len(request.installation_requests()) > 1 else ""),
            "gpu_mode": request.compute.gpu_mode,
            "security_profile": request.dds.security_profile,
            "security_provisioning": request.dds.security_provisioning,
            "turn_mode": request.turn.mode,
            "dds_interface": request.dds.interface,
            "runtime_text_logs": request.runtime_text_logs.enabled,
            "developer_attachment": request.developer_attachment.enabled,
            "developer_workspace": (
                str(request.developer_attachment.workspace_path)
                if request.developer_attachment.workspace_path is not None
                else ""
            ),
            "register_path": request.register_path,
        }

    def start_install(self, payload: Mapping[str, Any]) -> dict[str, object]:
        request = self.build_request(payload)
        with self._job_lock:
            if self.job.status in {"running", "cancelling"}:
                raise RuntimeError("an installation is already running")
            self._cancel_event.clear()
            self.release_command = None
            self.developer_command = None
            self.job = InstallJob(status="running", started_at=time.time())
        thread = threading.Thread(
            target=self._run_install,
            args=(request,),
            name="elesim-setup-install",
            daemon=True,
        )
        thread.start()
        return self.job.snapshot()

    def job_snapshot(self) -> dict[str, object]:
        with self._job_lock:
            return self.job.snapshot()

    def cancel_install(self) -> dict[str, object]:
        with self._job_lock:
            if self.job.status not in {"running", "cancelling"}:
                raise RuntimeError("no installation is running")
            self._cancel_event.set()
            self.job.status = "cancelling"
            return self.job.snapshot()

    def _run_install(self, request: SetupRequest) -> None:
        def log(message: str) -> None:
            with self._job_lock:
                self.job.logs.append(str(message))

        try:
            self.runner(request, InstallProgress(log, self._cancel_event.is_set))
        except InstallCancelled:
            with self._job_lock:
                self.job.status = "cancelled"
                self.job.finished_at = time.time()
            return
        except Exception as exc:  # The UI must report installer failures verbatim.
            with self._job_lock:
                self.job.status = "failed"
                self.job.error = str(exc)
                detail = self.job.error or type(exc).__name__
                if self.token:
                    detail = detail.replace(self.token, "<redacted>")
                self.job.finished_at = time.time()
            print(f"[setup-gui] Installation failed: {detail}", file=sys.stderr, flush=True)
            return
        with self._job_lock:
            if any(role in {"sim", "pilot", "ui"} for role in request.roles):
                self.release_command = request.bin_dir / "elesim-release"
                if request.developer_attachment.enabled:
                    self.developer_command = request.bin_dir / "elesim-dev"
            self.job.status = "completed"
            self.job.finished_at = time.time()

    def _require_allowed(self, path: Path) -> None:
        if not self._is_allowed(path):
            raise PermissionError(f"path is outside installer roots: {path}")

    def _is_allowed(self, path: Path) -> bool:
        resolved = path.resolve()
        for root in self.allowed_roots:
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False


class WizardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], application: WizardApplication):
        self.application = application
        super().__init__(address, WizardRequestHandler)


class WizardRequestHandler(BaseHTTPRequestHandler):
    server: WizardServer

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path.startswith("/api/"):
            if not self._authorized():
                return
            if parsed.path == "/api/context":
                self._json(self.server.application.context())
                return
            if parsed.path == "/api/job":
                self._json(self.server.application.job_snapshot())
                return
            if parsed.path == "/api/directories":
                query = urllib.parse.parse_qs(parsed.query)
                value = query.get("path", [str(self.server.application.invocation_dir)])[0]
                self._call(
                    lambda: self.server.application.list_directories(Path(value))
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._static(parsed.path)

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            return
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/api/validate":
            self._call(lambda: self.server.application.validate_request(self._body()))
            return
        if parsed.path == "/api/install":
            self._call(
                lambda: self.server.application.start_install(self._body()),
                status=HTTPStatus.ACCEPTED,
            )
            return
        if parsed.path == "/api/cancel":
            self._call(self.server.application.cancel_install)
            return
        if parsed.path == "/api/shutdown":
            with self.server.application._job_lock:
                if self.server.application.job.status in {"running", "cancelling"}:
                    self._json({"error": "installation is still running"}, status=HTTPStatus.CONFLICT)
                    return
                self.server.application.close_requested = True
            self._json({"status": "closing"})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: object) -> None:
        return

    def _authorized(self) -> bool:
        supplied = self.headers.get("X-Elesim-Token", "")
        if hmac.compare_digest(supplied, self.server.application.token):
            return True
        self._json({"error": "unauthorized"}, status=HTTPStatus.UNAUTHORIZED)
        return False

    def _body(self) -> Mapping[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if not 0 <= length <= _MAX_BODY_BYTES:
            raise ValueError("request body is too large")
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8")) if raw else {}
        if not isinstance(payload, Mapping):
            raise ValueError("JSON body must be an object")
        return payload

    def _call(
        self,
        function: Callable[[], Mapping[str, object]],
        *,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        try:
            payload = function()
        except (FileNotFoundError, OSError, PermissionError, RuntimeError, ValueError) as exc:
            self._json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        self._json(payload, status=status)

    def _json(
        self,
        payload: Mapping[str, object],
        *,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _static(self, request_path: str) -> None:
        relative = request_path.lstrip("/") or "index.html"
        if relative not in {
            "index.html",
            "app.js",
            "style.css",
            "i18n.json",
            "icon.svg",
            "fonts/NotoSansCJKkr-Regular.otf",
        }:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        path = web_root() / relative
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        content_types = {
            ".html": "text/html; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".svg": "image/svg+xml",
            ".otf": "font/otf",
        }
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_types.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "font-src 'self'; connect-src 'self'; img-src 'self' data:; "
            "base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)


def run_gui(
    *,
    source_root: Path,
    invocation_dir: Path,
    repository: str,
    ref: str,
    runner: InstallRunner,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str = "",
    capabilities: HostCapabilities | None = None,
) -> int:
    session_token = token or secrets.token_urlsafe(32)
    application = WizardApplication(
        source_root=source_root,
        invocation_dir=invocation_dir,
        capabilities=capabilities or detect_host_capabilities(),
        repository=repository,
        ref=ref,
        token=session_token,
        runner=runner,
    )
    server = WizardServer((host, int(port)), application)
    actual_host, actual_port = server.server_address[:2]
    display_host = "127.0.0.1" if actual_host in {"0.0.0.0", "::"} else actual_host
    print(
        f"[setup-gui] http://{display_host}:{actual_port}/?token={session_token}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        return 130
    finally:
        server.server_close()
    if application.close_requested and application.release_command is not None:
        commands = [application.release_command]
        if application.developer_command is not None:
            commands.append(application.developer_command)
        handoff = os.environ.get("ELESIM_GUI_RELEASE_HANDOFF", "")
        if handoff:
            # Only the successfully installed request supplies this path;
            # shutdown accepts no command/path from the browser.
            rendered = [str(command) for command in commands]
            if any("\n" in command or "\r" in command for command in rendered):
                raise ValueError("post-install command paths must be single-line")
            Path(handoff).write_text(
                "".join(command + "\n" for command in rendered),
                encoding="utf-8",
            )
        else:
            for command in commands:
                result = subprocess.run([str(command)], check=False)
                if result.returncode:
                    return result.returncode
    return 0


__all__ = [
    "InstallCancelled",
    "InstallJob",
    "WizardApplication",
    "WizardServer",
    "run_gui",
    "web_root",
]
