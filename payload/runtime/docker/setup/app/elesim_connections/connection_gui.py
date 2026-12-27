"""Loopback-only browser connection manager for an EleSim DDS graph.

The browser edits only the non-secret :class:`ConnectionTopology` document.
Provisioning and rollout work is injected so this HTTP boundary never needs to
know an authority private key, an SSH password, or deployment internals.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
import re
import secrets
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping

from .connection_manager import (
    CONNECTION_SCHEMA_VERSION,
    ConnectionTopology,
    TwoHostPreflight,
)
from elesim_setup._security_storage import SecurityAuthorityError, secure_absolute, validate_system_id
from elesim_setup.host_helper import VERSION_JOB_TIMEOUT_S
from .secure_deployment import RuntimeLaunchOptions, _LocalSession
from elesim_setup.state import ComputeSettings, GPU_MODES


ConnectionRunner = Callable[
    [ConnectionTopology, str, Callable[[str], None]],
    ConnectionTopology | None,
]
StatusProvider = Callable[[ConnectionTopology], Mapping[str, object]]
FingerprintProbe = Callable[[str, int], str]

_MAX_BODY_BYTES = 1_048_576
_MAX_JOB_LOGS = 2_048
_MAX_LOG_LINE = 4_096
_REVIEW_ACTIONS = frozenset({"update", "overwrite", "rollback"})
_VERSION_ACTIONS = _REVIEW_ACTIONS | {"track", "freeze", "create", "discard-update", "recover-update"}
_JOB_ACTIONS = frozenset(
    {
        "prepare",
        "provision",
        "deploy",
        "rotate",
        "recover",
        "start",
        "stop",
        "check",
        *_VERSION_ACTIONS,
    }
)
_SSH_FINGERPRINT = re.compile(r"^SHA256:[A-Za-z0-9+/]{43}$")
_PEM_LOG = re.compile(r"-----BEGIN|-----END", re.IGNORECASE)
_SECRET_ASSIGNMENT = re.compile(
    r"\b(password|passphrase|private[_ -]?key|secret|credential|token)"
    r"\s*([:=])\s*(?:\"[^\"]*\"|'[^']*'|\S+)",
    re.IGNORECASE,
)
_BEARER_VALUE = re.compile(r"\bbearer\s+\S+", re.IGNORECASE)
_TAILSCALE_LOGIN_URL = re.compile(
    r"https://login\.tailscale\.com/a/[A-Za-z0-9_-]+"
)


class ConnectionJobCancelled(RuntimeError):
    """Raised at a cooperative log boundary after cancellation was requested."""


def connection_manager_web_root() -> Path:
    return Path(__file__).resolve().parent / "connection_manager_web"


def setup_web_font_root() -> Path:
    """Return the installer-owned font directory shared by both web UIs.

    The connection manager must not import or read assets from the runtime UI
    package. Keeping the browser font under ``elesim_setup/setup_web`` makes the
    installer the sole owner of its static assets while allowing the setup
    wizard and connection manager to render Korean text identically.
    """

    return Path(__file__).resolve().parent.parent / "elesim_setup" / "setup_web" / "fonts"


@dataclass
class ConnectionJob:
    status: str = "idle"
    action: str = ""
    logs: list[str] = field(default_factory=list)
    error: str = ""
    started_at: float | None = None
    finished_at: float | None = None
    interaction: dict[str, str] | None = None
    topology_updated: bool = False
    runtime_options: dict[str, object] | None = None
    version_plan: dict[str, object] | None = None

    _generation: str = field(default_factory=lambda: secrets.token_hex(8), init=False, repr=False)
    _first_log: int = field(default=0, init=False, repr=False)

    def append_log(self, message: str) -> None:
        self.logs.append(message)
        excess = len(self.logs) - _MAX_JOB_LOGS
        if excess > 0:
            del self.logs[:excess]
            self._first_log += excess

    def snapshot(self, cursor: str | None = None) -> dict[str, object]:
        # A new job and a client that fell behind the ring both need a full window.
        end = self._first_log + len(self.logs)
        start = None
        if cursor and len(cursor) <= 48:
            generation, _, offset = cursor.partition(".")
            if generation == self._generation and offset.isascii() and offset.isdigit():
                index = int(offset)
                if self._first_log <= index <= end:
                    start = index - self._first_log
        return {
            "status": self.status,
            "action": self.action,
            "logs": self.logs[start:],
            "log_cursor": f"{self._generation}.{end}",
            "log_reset": start is None,
            "log_count": len(self.logs),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "interaction": None if self.interaction is None else dict(self.interaction),
            "topology_updated": self.topology_updated,
            "version_plan": self.version_plan,
            "elapsed_s": (max(0, int((self.finished_at or time.time()) - self.started_at))
                          if self.started_at is not None else 0),
            "runtime_options": (
                None if self.runtime_options is None else dict(self.runtime_options)
            ),
        }


class ConnectionManagerApplication:
    """Validate, persist, and deploy one operator-owned connection topology."""

    def installation_choices(self, payload: Mapping[str, Any]) -> dict[str, object]:
        """Read one explicitly addressed installation; never deploy or enroll it."""
        from .connection_manager import SshEndpoint
        from elesim_setup.instance_identity import (
            is_scoped_project,
            named_image_parts,
            parse_native_identity,
            parse_scoped_identity,
        )
        from elesim_setup.ownership import OwnershipManifest
        from elesim_setup.releases import ReleaseManifest, release_key
        from elesim_setup.image_cleanup import recorded_available_releases
        from .secure_deployment import ParamikoConnector

        if not isinstance(payload, dict) or set(payload) != {"local", "install_root", "bin_dir", "ssh"} or type(payload["local"]) is not bool:
            raise ValueError("invalid installation lookup fields")
        root, bin_dir = payload["install_root"], payload["bin_dir"]
        if any(not isinstance(p, str) or not p.startswith("/") or ".." in Path(p).parts or any(ord(c) < 32 for c in p) for p in (root, bin_dir)):
            raise ValueError("installation paths must be absolute")
        if payload["local"]:
            if root != self.local_install_root or bin_dir != self.local_bin_dir:
                raise ValueError("local lookup requires this manager's installed paths")
            owner = OwnershipManifest.load(Path(root) / "install-ownership.json")
            if str(owner.prefix_path) != root or str(owner.bin_path) != bin_dir:
                raise ValueError("installation paths do not match ownership")
            if owner.docker is None:
                # Native Robot installations deliberately have no Compose
                # project or release catalog.  They are still first-class
                # installation choices for a Robot card; returning the
                # native marker lets the browser keep Docker release lookup
                # out of this path instead of treating a valid Jetson install
                # as an invalid/foreign installation.
                if len(owner.systemd_units) != 2:
                    raise ValueError(
                        "installation has no Docker identity or complete native Robot identity"
                    )
                return {
                    "installations": [{
                        "name": f"Robot ({root})",
                        "install_uuid": owner.install_uuid,
                        "install_mode": "native",
                        "project": "",
                        "releases": [],
                    }]
                }
            identity = {"install_uuid": owner.install_uuid, "project": owner.docker.project}
            name = owner.docker.install_name or owner.docker.project
            releases = recorded_available_releases(Path(root))
        else:
            if not isinstance(payload["ssh"], dict):
                raise ValueError("remote lookup requires SSH settings")
            endpoint = SshEndpoint.from_dict(payload["ssh"]).validate()
            with ParamikoConnector(command_timeout_s=30).connect(endpoint) as session:
                raw_identity = json.loads(
                    session.run((str(Path(bin_dir) / "elesim-net"), "identity")).stdout
                )
                if isinstance(raw_identity, dict) and raw_identity.get("install_mode") == "native":
                    native = parse_native_identity(raw_identity)
                    if native["prefix"] != root or native["bin_dir"] != bin_dir:
                        raise ValueError("installation paths do not match ownership")
                    return {"installations": [{
                        "name": f"Robot ({root})",
                        "install_uuid": native["install_uuid"],
                        "install_mode": "native",
                        "project": "",
                        "releases": [],
                    }]}
                raw = json.loads(
                    session.run((str(Path(bin_dir) / "elesim-net"), "releases")).stdout
                )
            try:
                identity = parse_scoped_identity(raw_identity)
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid installation identity") from exc
            if not isinstance(raw, list) or len(raw) > 1024:
                raise ValueError("invalid release list")
            releases = []
            for value in raw:
                if not isinstance(value, dict):
                    raise ValueError("invalid release entry")
                fields = dict(value)
                key = fields.pop("release_key", None)
                try:
                    release = ReleaseManifest(**fields).validate()
                except TypeError as exc:
                    raise ValueError("invalid release fields") from exc
                if (
                    release.install_uuid != identity["install_uuid"]
                    or release_key(release) != key
                ):
                    raise ValueError("release identity mismatch")
                releases.append(release)
            name = identity.get("install_name") or identity["project"]
        if not is_scoped_project(identity["install_uuid"], identity["project"]):
            raise ValueError("installation is not scoped")
        choices = []
        for index, release in enumerate(releases, 1):
            role_labels = {}
            for role, image in sorted(release.role_images.items()):
                parts = named_image_parts(image, role)
                alias = parts[1] if parts else release.source_revision[:16]
                role_labels[role] = f"{role}: {alias}"
            label = ", ".join(role_labels.values()) or release.source_revision[:16]
            choices.append({
                "key": release_key(release),
                "label": f"{index}. {label}",
                "role_labels": role_labels,
                "roles": sorted(release.role_images),
            })
        return {"installations": [{"name": name, "install_uuid": identity["install_uuid"],
                                   "project": identity["project"], "releases": choices}]}

    def __init__(
        self,
        *,
        state_path: Path,
        token: str,
        runner: ConnectionRunner,
        expected_system_id: str | None = None,
        workspace_root: Path | None = None,
        status_provider: StatusProvider | None = None,
        fingerprint_probe: FingerprintProbe | None = None,
        tailscale_fingerprint_probe: FingerprintProbe | None = None,
        local_install_root: Path | None = None,
        local_bin_dir: Path | None = None,
        authority_root: Path | None = None,
        gpu_mode: str = "inherit",
        gpu_device: str = "",
    ) -> None:
        self.state_path = state_path.expanduser()
        self.workspace_root = None if workspace_root is None else secure_absolute(workspace_root)
        if self.workspace_root is not None and expected_system_id is not None:
            raise ValueError("workspace_root and expected_system_id are mutually exclusive")
        self.expected_system_id = (
            None if expected_system_id is None else str(expected_system_id).strip()
        )
        if self.expected_system_id is not None:
            # ConnectionTopology performs the canonical ROS-safe identifier
            # validation; use it here too so a wrapper cannot create a
            # workspace with an ambiguous or path-like name.
            if re.fullmatch(r"[a-z][a-z0-9_]{0,62}", self.expected_system_id) is None:
                raise ValueError("expected_system_id must be a ROS-safe lower-case identifier")
        self.token = str(token)
        if not self.token:
            raise ValueError("a non-empty connection-manager token is required")
        self.runner = runner
        self.status_provider = status_provider
        self.fingerprint_probe = fingerprint_probe or _default_fingerprint_probe
        self.tailscale_fingerprint_probe = (
            tailscale_fingerprint_probe or _default_tailscale_fingerprint_probe
        )
        self.local_install_root = (
            "" if local_install_root is None else str(local_install_root.expanduser().resolve())
        )
        self.local_bin_dir = (
            "" if local_bin_dir is None else str(local_bin_dir.expanduser().resolve())
        )
        if authority_root is None:
            self.authority_root = None
        else:
            try:
                self.authority_root = secure_absolute(authority_root)
            except SecurityAuthorityError as exc:
                raise ValueError(
                    "connection authority root must not contain symlinks: "
                    f"{authority_root}"
                ) from exc
        self.gpu_mode = str(gpu_mode).strip()
        if self.gpu_mode not in GPU_MODES:
            raise ValueError(f"unsupported installed GPU mode: {self.gpu_mode!r}")
        self.gpu_device = str(gpu_device).strip()
        ComputeSettings(
            gpu_mode=self.gpu_mode,
            gpu_device=self.gpu_device,
        ).validate()
        self.job = ConnectionJob()
        self._job_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._stop_requested = False
        self._job_thread: threading.Thread | None = None

    def context(self) -> dict[str, object]:
        topology = self.load_topology(required=False)
        from elesim_setup.network import detect_tailscale

        tailscale = detect_tailscale().to_dict()
        local_policies: dict[str, dict[str, str]] = {}
        if topology is not None:
            local_roles = set(topology.local_host.roles)
            if "pilot" in local_roles:
                local_policies["pilot"] = {
                    "mode": self.gpu_mode,
                    "device": self.gpu_device if self.gpu_mode == "specific" else "",
                }
            if "sim" in local_roles:
                local_policies["sim"] = {
                    "mode": self.gpu_mode,
                    "device": self.gpu_device if self.gpu_mode == "specific" else "",
                }
        if topology is not None and "ui" in set(topology.local_host.roles):
            local_policies["ui"] = {"mode": "inherit", "device": ""}
        return {
            "schema_version": CONNECTION_SCHEMA_VERSION,
            "instance_versions": bool(
                self.local_bin_dir and self.local_install_root
                and (self.expected_system_id or self.workspace_root)
            ),
            "topology_exists": topology is not None,
            "topology": None if topology is None else topology.to_dict(),
            "derived_static_peers": self._derived_peers(topology),
            "security": self._security_context(topology),
            "runtime_options": {
                "gpu_inherit_available": self.gpu_mode == "inherit",
                "gpu_policies": local_policies,
            },
            "local_defaults": {
                "system_id": (
                    self.expected_system_id if self.workspace_root is None else ""
                ),
                "install_root": self.local_install_root,
                "bin_dir": self.local_bin_dir,
            },
            "manager_transport": {
                "containerized": os.environ.get("ELESIM_CONNECTION_PUBLISHED") == "1",
                "tailscale_proxy": os.environ.get("ELESIM_TAILSCALE_PROXY") == "1",
                "container_network_mode": os.environ.get(
                    "ELESIM_CONTAINER_NETWORK_MODE", "direct-host"
                ),
            },
            "tailscale": tailscale,
        }

    def _security_context(
        self, topology: ConnectionTopology | None
    ) -> dict[str, object]:
        """Expose only non-secret managed-generation state to the browser."""

        profile = None if topology is None else topology.security_profile
        generation = ""
        if (
            topology is not None
            and profile == "sros2"
            and self.authority_root is not None
        ):
            active_path = self.authority_root / topology.system_id / "active.json"
            if active_path.is_file() and not active_path.is_symlink():
                try:
                    payload = json.loads(active_path.read_text(encoding="utf-8"))
                except (OSError, UnicodeError, json.JSONDecodeError):
                    payload = None
                if isinstance(payload, Mapping):
                    value = payload.get("generation")
                    if isinstance(value, str) and value:
                        generation = value
        return {
            "profile": profile,
            "managed_generation": generation,
        }

    def load_topology(self, *, required: bool = True) -> ConnectionTopology | None:
        with self._state_lock:
            if not self.state_path.exists() and not self.state_path.is_symlink():
                # A scoped editor invocation without ``--system`` receives a
                # fresh, private ``editor_*`` state path on every launch.
                # The actual save is intentionally system-scoped under
                # ``workspace_root/<system>/topology.json``.  Resume the
                # newest valid saved topology so reopening the GUI restores
                # the form instead of presenting a blank editor.  Explicit
                # ``--system`` invocations do not set ``workspace_root`` and
                # therefore retain their exact-state-path semantics.
                if self.workspace_root is not None:
                    resumed = self._load_latest_workspace_topology()
                    if resumed is not None:
                        return resumed
                if required:
                    raise FileNotFoundError(
                        "save a valid connection topology before starting deployment"
                    )
                return None
            topology = ConnectionTopology.load(self.state_path)
            self._validate_expected_system(topology)
            return topology

    def _load_latest_workspace_topology(self) -> ConnectionTopology | None:
        """Load the most recently saved valid topology in an unbound workspace.

        The workspace can contain several independently named systems.  An
        unbound GUI session has no system selector before its first context
        response, so resuming the most recently written topology gives the
        operator the expected edit-and-save flow while preserving explicit
        ``--system`` selection for multi-system workspaces.
        """

        root = self.workspace_root
        if root is None or root.is_symlink() or not root.is_dir():
            return None
        candidates: list[tuple[int, str, Path, ConnectionTopology]] = []
        try:
            entries = tuple(root.iterdir())
        except OSError:
            return None
        for entry in entries:
            if (
                entry.is_symlink()
                or not entry.is_dir()
                or re.fullmatch(r"[a-z][a-z0-9_]{0,62}", entry.name) is None
            ):
                continue
            candidate = entry / "topology.json"
            if candidate.is_symlink() or not candidate.is_file():
                continue
            try:
                topology = ConnectionTopology.load(candidate)
                modified = candidate.stat().st_mtime_ns
            except (OSError, ValueError):
                # Ignore stale/partial workspace entries and continue looking
                # for a valid saved system.  Explicit paths still surface
                # their validation errors through the normal load path.
                continue
            candidates.append((modified, entry.name, candidate, topology))
        if not candidates:
            return None
        _, _, selected, topology = max(
            candidates, key=lambda value: (value[0], value[1])
        )
        self.state_path = selected
        return topology

    def validate_topology(self, payload: Mapping[str, Any]) -> dict[str, object]:
        topology = ConnectionTopology.from_dict(payload)
        self._validate_expected_system(topology)
        return self._topology_response(topology, saved=False)

    def validate_preflight(self, payload: Mapping[str, Any]) -> dict[str, object]:
        """Validate two mutable host endpoints without touching saved topology.

        ``probe_ssh`` is an explicit, read-only host key reachability check. It
        never stores the returned fingerprint and does not turn this temporary
        endpoint document into a deployable topology.
        """

        raw = dict(payload)
        probe_ssh = raw.pop("probe_ssh", False)
        if not isinstance(probe_ssh, bool):
            raise ValueError("preflight probe_ssh must be boolean")
        preflight = TwoHostPreflight.from_dict(raw)
        ssh_checks: dict[str, dict[str, object]] = {}
        for host in preflight.hosts:
            if host.ssh is None:
                continue
            check: dict[str, object] = {
                "host": host.ssh.host,
                "port": host.ssh.port,
                "user": host.ssh.user,
                "checked": False,
            }
            if probe_ssh:
                result = self.probe_fingerprint(
                    {
                        "host": host.ssh.host,
                        "port": host.ssh.port,
                        "auth_mode": host.ssh.auth_mode,
                    }
                )
                check["checked"] = True
                check["fingerprint"] = result["fingerprint"]
            ssh_checks[host.host_id] = check
        return {
            "valid": True,
            "preflight": preflight.to_dict(),
            "derived_static_peers": {
                host.host_id: list(preflight.discovery_peers(host.host_id))
                for host in preflight.hosts
            },
            "ssh_checks": ssh_checks,
        }

    def save_topology(self, payload: Mapping[str, Any]) -> dict[str, object]:
        topology = ConnectionTopology.from_dict(payload)
        self._validate_expected_system(topology)
        with self._job_lock:
            if self.job.status in {"running", "cancelling"}:
                raise RuntimeError(
                    "the connection topology cannot be changed during deployment"
                )
            with self._state_lock:
                target = self.state_path
                if self.workspace_root is not None:
                    target = self.workspace_root / topology.system_id / "topology.json"
                destination = topology.save(target)
                self.state_path = destination
        response = self._topology_response(topology, saved=True)
        response["mode"] = f"{destination.stat().st_mode & 0o777:04o}"
        # The editor may be opened without --system and therefore saves into
        # a system-specific workspace.  Return the exact destination so the
        # operator can verify which topology was persisted instead of having
        # to guess between the draft path and connections/<system>/.
        response["saved_path"] = str(destination)
        return response

    def _validate_expected_system(self, topology: ConnectionTopology) -> None:
        expected = self.expected_system_id
        if expected is not None and topology.system_id != expected:
            raise ValueError(
                "connection topology system_id does not match this workspace: "
                f"expected {expected!r}, got {topology.system_id!r}"
            )

    def probe_fingerprint(self, payload: Mapping[str, Any]) -> dict[str, object]:
        keys = {str(key) for key in payload}
        if not keys.issubset({"host", "port", "auth_mode"}) or not {
            "host",
            "port",
        }.issubset(keys):
            raise ValueError(
                "SSH probe requires exactly host and port, plus optional auth_mode"
            )
        host = payload["host"]
        port = payload["port"]
        if not isinstance(host, str) or not host.strip():
            raise ValueError("SSH host must be a non-empty hostname or IP")
        if (
            isinstance(port, bool)
            or not isinstance(port, int)
            or not 1 <= port <= 65535
        ):
            raise ValueError("SSH port must be in 1..65535")
        auth_mode = payload.get("auth_mode", "openssh")
        if auth_mode not in {"openssh", "tailscale"}:
            raise ValueError("SSH probe auth_mode must be openssh or tailscale")
        if auth_mode == "tailscale":
            if port != 22:
                raise ValueError("Tailscale SSH probe uses port 22")
            fingerprint = self.tailscale_fingerprint_probe(host.strip(), port)
        else:
            fingerprint = self.fingerprint_probe(host.strip(), port)
        if not isinstance(fingerprint, str) or not _SSH_FINGERPRINT.fullmatch(
            fingerprint
        ):
            raise RuntimeError("SSH probe returned an invalid host key fingerprint")
        return {"fingerprint": fingerprint}

    def _version_command(
        self, topology: ConnectionTopology, action: str, options: Mapping[str, object]
    ) -> tuple[str, ...]:
        from elesim_setup.source_target import validate_branch

        system = topology.system_id
        expected = Path(self.local_install_root) / "connections" / system / "topology.json"
        if not self.local_bin_dir or not self.local_install_root or self.state_path != expected:
            raise ValueError("version operations require a saved installation-scoped topology")
        command = (str(Path(self.local_bin_dir) / "elesim"), action, system)
        if action == "versions":
            return command
        if options.get("system_id") != system:
            raise ValueError("save or reload the selected system before managing versions")
        if action == "track" and set(options) <= {"system_id", "branch", "exclude"}:
            excluded = options.get("exclude", False)
            branch = options.get("branch")
            if isinstance(branch, str) and type(excluded) is bool:
                command = (*command, "--branch", validate_branch(branch))
                return (*command, "--exclude-from-all") if excluded else command
        if action == "create" and set(options) == {"system_id", "new_system", "kind", "ref", "without_robot"}:
            target, kind, ref = options["new_system"], options["kind"], options["ref"]
            omit = options["without_robot"]
            if (not isinstance(target, str) or target == system or not isinstance(ref, str)
                    or type(omit) is not bool or kind not in ("branch", "commit")):
                raise ValueError("invalid instance creation request")
            validate_system_id(target)
            if not omit and any("robot" in host.roles for host in topology.hosts):
                raise ValueError("create a container-only instance by excluding Robot")
            if kind == "branch":
                validate_branch(ref)
            elif not re.fullmatch(r"[0-9a-fA-F]{1,40}", ref):
                raise ValueError("invalid commit prefix")
            command = (command[0], "create", target, "--from", system, "--" + kind, ref)
            return (*command, "--without-robot") if omit else command
        if action in {"freeze", "discard-update", "recover-update"} and set(options) == {"system_id"}:
            return command
        if action in _REVIEW_ACTIONS:
            accepted = {"system_id", "plan"}
            if action == "overwrite":
                accepted.add("sha")
                sha = options.get("sha")
                if not isinstance(sha, str) or not re.fullmatch(r"[a-fA-F0-9]{1,40}", sha):
                    raise ValueError("overwrite requires 1 to 40 hexadecimal digits")
                command = (*command, sha.lower())
            if set(options) == accepted and options["plan"] is True:
                return (*command, "--plan")
            if set(options) == accepted | {"review"} and options["plan"] is False:
                # Match the preview displayed by this manager. The CLI also
                # revalidates the entire review under the deployment lock.
                plan = self.job.version_plan
                if (self.job.status != "completed" or not plan or not plan["review"]
                        or plan["system"] != system or plan["action"] != action
                        or plan["review"] != options["review"]
                        or (action == "overwrite" and plan["prefix"] != command[3])):
                    raise ValueError("preview this exact version again before applying it")
                return (*command, "--review", str(plan["review"]))
        raise ValueError("invalid version request fields")

    def _public_plan(self, command: tuple[str, ...], stdout: str) -> dict[str, object]:
        data = json.loads(stdout)
        if (not isinstance(data, dict) or data.get("status") != "plan"
                or data.get("action") != command[1] or data.get("system") != command[2]
                or not isinstance(data.get("sha"), str) or not re.fullmatch(r"[0-9a-f]{40}", data["sha"])
                or (data.get("branch") is not None and not isinstance(data["branch"], str))):
            raise ValueError("invalid instance update plan")
        result = {key: data[key] for key in ("system", "action", "sha")}
        result["prefix"] = command[3] if command[1] == "overwrite" else ""
        result["branch"] = data.get("branch") or ""
        result["non_fast_forward"] = data.get("non_fast_forward") is True
        for key in ("blocked", "running", "changes"):
            items = data.get(key)
            if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
                raise ValueError("invalid instance update plan entries")
            result[key] = [self._safe_status_text(item) for item in items]
        units = data.get("units", {})
        for index, name in enumerate(data["blocked"]):
            unit = units.get(name) if isinstance(units, dict) else None
            if isinstance(unit, dict) and isinstance(unit.get("blocked"), str) and unit["blocked"]:
                result["blocked"][index] += " · " + self._safe_status_text(unit["blocked"])
        review = data.get("review")
        if result["blocked"] or result["non_fast_forward"]:
            review = None
        elif not isinstance(review, str) or not re.fullmatch(r"[a-f0-9]{64}", review):
            raise ValueError("the installed CLI did not provide an update review")
        result["review"] = review
        return result

    def host_versions(self) -> dict[str, object]:
        """Read only the saved placements, never SSH destinations supplied by a browser."""
        topology = self.load_topology(required=True)
        assert topology is not None
        command = self._version_command(topology, "versions", {})
        with _LocalSession(timeout_s=150) as session:
            data = json.loads(session.run((*command, "--hosts")).stdout)
        if (not isinstance(data, dict) or data.get("system") != topology.system_id
                or not isinstance(data.get("hosts"), dict)):
            raise ValueError("invalid host version response")
        hosts = {}
        for host in topology.hosts:
            for unit in host.units:
                name = f"{host.host_id}/{unit.unit_id}"
                row = data["hosts"].get(name)
                if not isinstance(row, dict) or row.get("state") not in (
                        "running", "partial", "stopped", "blocked", "unknown"):
                    raise ValueError("invalid host version state")
                roles = row.get("running_roles")
                if not isinstance(roles, list) or any(role not in unit.roles for role in roles):
                    raise ValueError("invalid running roles")
                view = dict(state=row["state"], running_roles=roles)
                for field in ("registered", "running"):
                    value = row.get(field)
                    if value is not None and (not isinstance(value, str) or not re.fullmatch(
                            r"(?:git-[a-f0-9]{40}|sha256-[a-f0-9]{64})", value)):
                        raise ValueError("invalid host revision")
                    view[field] = value
                hosts[name] = view
        return {"system_id": topology.system_id, "hosts": hosts}

    def versions(self) -> dict[str, object]:
        topology = self.load_topology(required=True)
        assert topology is not None
        command = self._version_command(topology, "versions", {})
        with _LocalSession(timeout_s=20) as session:
            data = json.loads(session.run(command).stdout)
        if not isinstance(data, dict) or data.get("system") != topology.system_id or (
            data.get("branch") is not None and not isinstance(data["branch"], str)
        ):
            raise ValueError("invalid instance version response")
        # Only the public status fields belong in a browser response.
        result: dict[str, object] = {
            "system_id": topology.system_id, "branch": data.get("branch") or "",
            "enabled": data.get("enabled") is True,
            "frozen": data.get("frozen") is True,
            "rollback_available": data.get("rollback_available") is True,
            "last_success": data.get("last_success") if isinstance(data.get("last_success"), str) else None,
            "last_error": self._safe_status_text(data["last_error"]) if data.get("last_error") else None,
            "recovery_required": data.get("recovery_required") is True,
            "removal_pending": data.get("removal_pending") is True,
        }
        running = data.get("running")
        result["running"] = running if isinstance(running, str) and re.fullmatch(r"[0-9a-f]{40}", running) else None
        frozen_sha = data.get("frozen_sha")
        if result["frozen"] and isinstance(frozen_sha, str) and re.fullmatch(r"[0-9a-f]{40}", frozen_sha):
            result["frozen_sha"] = frozen_sha
            result["frozen_restore_available"] = data.get("frozen_restore_available") is True
        for key in ("selected", "previous", "pending"):
            record = data.get(key)
            if record is None:
                result[key] = None
                continue
            if not isinstance(record, dict):
                raise ValueError("invalid instance revision")
            sha = record.get("sha")
            # Older mixed installations may have no provable previous SHA.
            if not (key == "previous" and sha is None):
                if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
                    raise ValueError("invalid instance revision")
            result[key] = sha
        return result

    def start_job(
        self,
        action: str,
        options: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        if action not in _JOB_ACTIONS:
            raise ValueError(f"unsupported connection-manager action: {action!r}")
        if action == "stop":
            if options:
                raise ValueError("runtime stop does not accept request fields")
            return self.request_runtime_stop()
        if action != "start" and action not in _VERSION_ACTIONS and options:
            raise ValueError("runtime launch options are only valid for start")
        runtime_options = (
            RuntimeLaunchOptions.from_payload(options)
            if action == "start"
            else None
        )
        # Keep the legacy single-role request boundary fail-closed.  New
        # role-specific requests are normalized against the installed unit's
        # Compose policy and may legitimately describe a fixed GPU selector.
        if (
            runtime_options is not None
            and runtime_options.pilot_gpu_inherit is None
            and runtime_options.gpu_inherit
            and self.gpu_mode != "inherit"
        ):
            raise ValueError(
                "CUDA_VISIBLE_DEVICES override requires an inherit-mode installation"
            )
        with self._job_lock:
            if self.job.status in {"running", "cancelling"}:
                raise RuntimeError("a connection-manager job is already running")
            topology = self.load_topology(required=True)
            assert topology is not None
            version_command = (
                self._version_command(topology, action, options or {})
                if action in _VERSION_ACTIONS else None
            )
            if (
                action in {"provision", "rotate"}
                and topology.security_profile != "sros2"
            ):
                raise ValueError(f"{action} requires the sros2 security profile")
            self._cancel_event.clear()
            self._stop_requested = False
            runtime_payload: dict[str, object] | None = None
            if runtime_options is not None:
                runtime_payload = {"viewer": runtime_options.viewer}
                if runtime_options.pilot_gpu_inherit is None:
                    runtime_payload.update(
                        {
                            "gpu_inherit": runtime_options.gpu_inherit,
                            "gpu_device": runtime_options.gpu_device,
                        }
                    )
                else:
                    runtime_payload.update(
                        {
                            "pilot_gpu_inherit": runtime_options.pilot_gpu_inherit,
                            "pilot_gpu_device": runtime_options.pilot_gpu_device,
                            "sim_gpu_inherit": runtime_options.sim_gpu_inherit,
                            "sim_gpu_device": runtime_options.sim_gpu_device,
                            "ui_gpu_inherit": runtime_options.ui_gpu_inherit,
                            "ui_gpu_device": runtime_options.ui_gpu_device,
                        }
                    )
            if runtime_payload is not None and runtime_options.ui_gpu_inherit is None:
                runtime_payload.pop("ui_gpu_inherit", None)
                runtime_payload.pop("ui_gpu_device", None)
            self.job = ConnectionJob(
                status="running",
                action=action,
                started_at=time.time(),
                runtime_options=runtime_payload,
            )
        thread = threading.Thread(
            target=self._run_job,
            args=(topology, action, runtime_options, version_command),
            name=f"elesim-connection-{action}",
            daemon=True,
        )
        self._job_thread = thread
        thread.start()
        return self.job_snapshot()

    def cancel_job(self) -> dict[str, object]:
        with self._job_lock:
            if self.job.status not in {"running", "cancelling"}:
                raise RuntimeError("no connection-manager job is running")
            self._cancel_event.set()
            self.job.status = "cancelling"
            return self.job.snapshot()

    def job_snapshot(self, cursor: str | None = None) -> dict[str, object]:
        with self._job_lock:
            return self.job.snapshot(cursor)

    def runtime_hosts(self) -> dict[str, object]:
        topology = self.load_topology(required=False)
        return {
            "available": topology is not None,
            "hosts": [] if topology is None else [
                {"host_id": host.host_id, "roles": list(host.roles),
                 "state": "checking", "reachable": False, "inventory_ready": False}
                for host in topology.hosts
            ],
        }

    def runtime_status(self, host_id: str | None = None) -> dict[str, object]:
        """Read-only lifecycle status, kept separate from DDS discovery state."""

        topology = self.load_topology(required=False)
        if topology is None:
            return {"available": False, "reason": "topology is not saved", "hosts": []}
        if self.status_provider is None:
            return {
                "available": False,
                "reason": "runtime status provider is not configured",
                "hosts": [],
            }
        if host_id is not None and host_id not in {host.host_id for host in topology.hosts}:
            raise ValueError("runtime status host is not in the saved topology")
        per_host = getattr(getattr(self.status_provider, "__self__", None), "runtime_status_host", None)
        result = dict(per_host(topology, host_id) if host_id is not None and callable(per_host)
                      else self.status_provider(topology))
        if host_id is not None:
            result["hosts"] = [host for host in result.get("hosts", []) if host.get("host_id") == host_id]
        result.setdefault("available", True)
        return result

    def request_runtime_stop(self) -> dict[str, object]:
        """Stop saved-topology runtimes, including during another manager job.

        An active transaction receives a cooperative cancellation request first
        so its rollback can finish. The stop then runs on the same worker after
        that operation releases its deployment resources.
        """

        thread: threading.Thread | None = None
        with self._job_lock:
            if self.job.status in {"running", "cancelling"}:
                if self.job.action == "stop" or self._stop_requested:
                    return self.job.snapshot()
                self._stop_requested = True
                self._cancel_event.set()
                self.job.status = "cancelling"
                self.job.action = "stop"
                self.job.error = ""
                self.job.interaction = None
                self.job.append_log(
                    "Runtime stop requested; waiting for the active operation to roll back."
                )
                return self.job.snapshot()

            topology = self.load_topology(required=True)
            assert topology is not None
            self._cancel_event.clear()
            self._stop_requested = False
            self.job = ConnectionJob(
                status="running",
                action="stop",
                started_at=time.time(),
            )
            thread = threading.Thread(
                target=self._run_job,
                args=(topology, "stop", None),
                name="elesim-connection-stop",
                daemon=True,
            )
            self._job_thread = thread
            snapshot = self.job.snapshot()
        assert thread is not None
        thread.start()
        return snapshot

    def request_shutdown(self) -> None:
        with self._job_lock:
            if self.job.status in {"running", "cancelling"}:
                raise RuntimeError(
                    "deployment is running; cancel it first and wait for rollback to complete"
                )

    def cancel_and_wait(self) -> None:
        with self._job_lock:
            thread = self._job_thread
            if self.job.status in {"running", "cancelling"}:
                self._cancel_event.set()
                self.job.status = "cancelling"
        if thread is not None and thread.is_alive():
            thread.join(timeout=30.0)

    def _run_job(
        self,
        topology: ConnectionTopology,
        action: str,
        runtime_options: RuntimeLaunchOptions | None,
        version_command: tuple[str, ...] | None = None,
    ) -> None:
        def log(message: str) -> None:
            if self._cancel_event.is_set():
                raise ConnectionJobCancelled("connection-manager job cancelled")
            login = _TAILSCALE_LOGIN_URL.search(str(message))
            if login is not None:
                # A device-login URL is a short-lived browser interaction, not
                # durable job output.  Keep it out of the mirrored terminal and
                # persisted topology while exposing it to the token-protected
                # loopback UI for the lifetime of this job.
                prefix = str(message)[: login.start()].strip()
                with self._job_lock:
                    self.job.interaction = {
                        "kind": "tailscale-login",
                        "url": login.group(0),
                        "host": prefix[:256],
                    }
                return
            safe = self._safe_status_text(message)
            with self._job_lock:
                self.job.append_log(safe)
            # Mirror bounded, redacted job lines in the terminal that launched
            # the manager, so a long remote build never looks idle.
            print(f"[connection-manager] {safe}", flush=True)
            if self._cancel_event.is_set():
                raise ConnectionJobCancelled("connection-manager job cancelled")

        outcome = "completed"
        error = ""
        topology_updated = False
        try:
            set_options = getattr(self.runner, "set_runtime_launch_options", None)
            if callable(set_options):
                set_options(runtime_options)
            elif runtime_options is not None:
                raise RuntimeError(
                    "the connection runner does not support runtime launch options"
                )
            if version_command:
                # The installed CLI commits the new topology itself. Never
                # write the potentially obsolete in-memory role pins back.
                preview = version_command[-1] == "--plan"
                long_job = not preview and action in _REVIEW_ACTIONS | {"create"}

                def progress(stream: str, text: str) -> None:
                    # The full plan includes installation and transaction
                    # metadata. Only expose the checked public fields below.
                    if not preview or stream == "stderr":
                        log(text.rstrip())

                with _LocalSession(timeout_s=VERSION_JOB_TIMEOUT_S if long_job else 1800) as session:
                    result = session.run_streaming(version_command, output=progress)
                if preview:
                    plan = self._public_plan(version_command, result.stdout)
                    with self._job_lock:
                        self.job.version_plan = plan
                updated = None
            else:
                updated = self.runner(topology, action, log)
            if isinstance(updated, ConnectionTopology) and updated != topology:
                with self._state_lock:
                    current = ConnectionTopology.load(self.state_path)
                    self._validate_expected_system(current)
                    if current != updated:
                        self._validate_expected_system(updated)
                        updated.save(self.state_path)
                with self._job_lock:
                    self.job.topology_updated = True
        except ConnectionJobCancelled:
            outcome = "cancelled"
            topology_updated = self._persisted_topology_changed(topology)
        except Exception as exc:  # The browser reports a bounded, redacted failure.
            outcome = "failed"
            error = self._safe_status_text(exc)
            topology_updated = self._persisted_topology_changed(topology)

        # A partial deployment can create a pending/recovery record even
        # when no host's selected release changed. Refresh on failure too.
        if version_command and version_command[-1] != "--plan" and action != "create":
            topology_updated = True
        run_pending_stop = False
        with self._job_lock:
            self.job.topology_updated = self.job.topology_updated or topology_updated
            if self._stop_requested and action != "stop":
                self._stop_requested = False
                self._cancel_event.clear()
                self.job.status = "running"
                self.job.action = "stop"
                self.job.error = ""
                self.job.interaction = None
                self.job.runtime_options = None
                self.job.started_at = time.time()
                self.job.finished_at = None
                if error:
                    self.job.append_log(
                        f"{action} ended before runtime stop: {error}"
                    )
                run_pending_stop = True
            else:
                self.job.status = outcome
                self.job.error = error
                self.job.interaction = None
                self.job.finished_at = time.time()

        if run_pending_stop:
            try:
                stop_topology = self.load_topology(required=True)
                assert stop_topology is not None
            except Exception as exc:
                with self._job_lock:
                    self.job.status = "failed"
                    self.job.error = self._safe_status_text(exc)
                    self.job.finished_at = time.time()
            else:
                self._run_job(stop_topology, "stop", None)

    def _persisted_topology_changed(self, original: ConnectionTopology) -> bool:
        try:
            current = self.load_topology(required=True)
        except (FileNotFoundError, OSError, ValueError):
            return False
        return current is not None and current != original

    def _safe_status_text(self, value: object) -> str:
        text = str(value).replace("\x00", "").replace("\r", " ")
        text = text[:_MAX_LOG_LINE]
        text = _TAILSCALE_LOGIN_URL.sub("[Tailscale login URL redacted]", text)
        if self.token:
            text = text.replace(self.token, "[redacted]")
        if _PEM_LOG.search(text):
            return "[redacted sensitive job output]"
        text = _SECRET_ASSIGNMENT.sub(r"\1\2[redacted]", text)
        text = _BEARER_VALUE.sub("Bearer [redacted]", text)
        return text

    @staticmethod
    def _derived_peers(
        topology: ConnectionTopology | None,
    ) -> dict[str, list[str]]:
        if topology is None:
            return {}
        return {
            host.host_id: list(topology.discovery_peers(host.host_id))
            for host in topology.hosts
        }

    def _topology_response(
        self,
        topology: ConnectionTopology,
        *,
        saved: bool,
    ) -> dict[str, object]:
        return {
            "valid": True,
            "saved": saved,
            "topology": topology.to_dict(),
            "derived_static_peers": self._derived_peers(topology),
        }


class ConnectionManagerServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        application: ConnectionManagerApplication,
        *,
        allow_container_wildcard: bool = False,
    ) -> None:
        _require_loopback(
            address[0], allow_container_wildcard=allow_container_wildcard
        )
        self.application = application
        super().__init__(address, ConnectionManagerRequestHandler)


class ConnectionManagerRequestHandler(BaseHTTPRequestHandler):
    server: ConnectionManagerServer

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path.startswith("/api/"):
            if not self._authorized():
                return
            routes: dict[str, Callable[[], Mapping[str, object]]] = {
                "/api/context": self.server.application.context,
                "/api/topology": self.server.application.context,
                "/api/versions": self.server.application.versions,
                "/api/versions/hosts": self.server.application.host_versions,
                "/api/job": self.server.application.job_snapshot,
                "/api/runtime": self.server.application.runtime_status,
                "/api/status": self.server.application.runtime_status,
                "/api/runtime/hosts": self.server.application.runtime_hosts,
            }
            function = routes.get(parsed.path)
            if parsed.path == "/api/job":
                cursor = urllib.parse.parse_qs(parsed.query).get("cursor", [None])[0]
                if cursor is not None:
                    function = lambda: self.server.application.job_snapshot(cursor)
            if parsed.path in {"/api/runtime", "/api/status"}:
                host = urllib.parse.parse_qs(parsed.query).get("host", [None])[0]
                if host is not None:
                    function = lambda: self.server.application.runtime_status(host_id=host)
            if function is None:
                self._json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._call(function)
            return
        self._static(parsed.path)

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            return
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/installations":
            self._call(lambda: self.server.application.installation_choices(self._body()))
            return
        if path == "/api/validate":
            self._call(
                lambda: self.server.application.validate_topology(self._body())
            )
            return
        if path == "/api/preflight":
            self._call(
                lambda: self.server.application.validate_preflight(self._body())
            )
            return
        if path == "/api/save":
            self._call(lambda: self.server.application.save_topology(self._body()))
            return
        if path == "/api/ssh/fingerprint":
            self._call(
                lambda: self.server.application.probe_fingerprint(self._body())
            )
            return
        if path.startswith("/api/job/"):
            action = path.removeprefix("/api/job/")

            def start() -> Mapping[str, object]:
                payload = self._body()
                if action != "start" and action not in _VERSION_ACTIONS and payload:
                    raise ValueError("this action does not accept request fields")
                return self.server.application.start_job(action, payload or None)

            self._call(start, status=HTTPStatus.ACCEPTED)
            return
        if path == "/api/cancel":
            self._call(self._cancel_with_empty_body)
            return
        if path == "/api/shutdown":
            def shutdown() -> Mapping[str, object]:
                self._require_empty_body()
                self.server.application.request_shutdown()
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return {"status": "closing"}

            self._call(shutdown)
            return
        self._json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: object) -> None:
        return

    def _authorized(self) -> bool:
        supplied = self.headers.get("X-Elesim-Token", "")
        if hmac.compare_digest(supplied, self.server.application.token):
            return True
        self._json({"error": "unauthorized"}, status=HTTPStatus.UNAUTHORIZED)
        return False

    def _body(self) -> Mapping[str, Any]:
        if self.headers.get("Transfer-Encoding"):
            raise ValueError("streaming request bodies are not accepted")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("invalid Content-Length") from exc
        if not 0 <= length <= _MAX_BODY_BYTES:
            raise ValueError("request body is too large")
        if length and self.headers.get_content_type() != "application/json":
            raise ValueError("request body must use application/json")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("request body is not valid UTF-8 JSON") from exc
        if not isinstance(payload, Mapping):
            raise ValueError("JSON body must be an object")
        return payload

    def _require_empty_body(self) -> None:
        if self._body():
            raise ValueError("this action does not accept request fields")

    def _cancel_with_empty_body(self) -> Mapping[str, object]:
        self._require_empty_body()
        return self.server.application.cancel_job()

    def _call(
        self,
        function: Callable[[], Mapping[str, object]],
        *,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        try:
            payload = function()
        except (
            FileNotFoundError,
            OSError,
            PermissionError,
            RuntimeError,
            ValueError,
        ) as exc:
            message = self.server.application._safe_status_text(exc)
            self._json({"error": message}, status=HTTPStatus.BAD_REQUEST)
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
        self._security_headers(api=True)
        self.end_headers()
        self.wfile.write(body)

    def _static(self, request_path: str) -> None:
        relative = request_path.lstrip("/") or "index.html"
        allowed = {
            "index.html": (
                connection_manager_web_root() / "index.html",
                "text/html; charset=utf-8",
            ),
            "app.js": (
                connection_manager_web_root() / "app.js",
                "text/javascript; charset=utf-8",
            ),
            "style.css": (
                connection_manager_web_root() / "style.css",
                "text/css; charset=utf-8",
            ),
            "i18n.json": (
                connection_manager_web_root() / "i18n.json",
                "application/json; charset=utf-8",
            ),
            "icon.svg": (
                connection_manager_web_root() / "icon.svg",
                "image/svg+xml",
            ),
            "private-key-warning.svg": (
                connection_manager_web_root() / "private-key-warning.svg",
                "image/svg+xml",
            ),
            "pencil.svg": (
                connection_manager_web_root() / "pencil.svg",
                "image/svg+xml",
            ),
            "fonts/NotoSansCJKkr-Regular.otf": (
                setup_web_font_root() / "NotoSansCJKkr-Regular.otf",
                "font/otf",
            ),
        }
        asset = allowed.get(relative)
        if asset is None:
            self._json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
            return
        path, content_type = asset
        if not path.is_file():
            self._json({"error": "not found"}, status=HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._security_headers(api=False)
        self.end_headers()
        self.wfile.write(body)

    def _security_headers(self, *, api: bool) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=()",
        )
        policy = "default-src 'none'"
        if not api:
            policy = (
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "connect-src 'self'; font-src 'self'; img-src 'self' data:; "
                "base-uri 'none'; "
                "form-action 'none'; frame-ancestors 'none'"
            )
        self.send_header("Content-Security-Policy", policy)


def _require_loopback(host: str, *, allow_container_wildcard: bool = False) -> None:
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(
            "connection manager must bind to a literal loopback address"
        ) from exc
    if not address.is_loopback and not (
        allow_container_wildcard and address.is_unspecified
    ):
        raise ValueError("connection manager must bind to loopback only")


def _default_fingerprint_probe(host: str, port: int) -> str:
    # Keep the non-network topology editor importable with the standard library;
    # Paramiko/protocol credential helpers are needed only when a probe is run.
    from elesim_setup.credentials import probe_ssh_fingerprint

    return probe_ssh_fingerprint(host, port)


def _default_tailscale_fingerprint_probe(host: str, port: int) -> str:
    from elesim_setup.credentials import probe_ssh_fingerprint

    return probe_ssh_fingerprint(host, port, force_tailscale_proxy=True)


def run_connection_gui(
    *,
    state_path: Path,
    runner: ConnectionRunner,
    expected_system_id: str | None = None,
    workspace_root: Path | None = None,
    status_provider: StatusProvider | None = None,
    host: str = "127.0.0.1",
    port: int = 8766,
    token: str = "",
    fingerprint_probe: FingerprintProbe | None = None,
    local_install_root: Path | None = None,
    local_bin_dir: Path | None = None,
    authority_root: Path | None = None,
    gpu_mode: str = "inherit",
    gpu_device: str = "",
) -> int:
    session_token = token or secrets.token_urlsafe(32)
    application = ConnectionManagerApplication(
        state_path=state_path,
        token=session_token,
        runner=runner,
        expected_system_id=expected_system_id,
        workspace_root=workspace_root,
        status_provider=status_provider,
        fingerprint_probe=fingerprint_probe,
        local_install_root=local_install_root,
        local_bin_dir=local_bin_dir,
        authority_root=authority_root,
        gpu_mode=gpu_mode,
        gpu_device=gpu_device,
    )
    server = ConnectionManagerServer(
        (host, int(port)),
        application,
        allow_container_wildcard=os.environ.get("ELESIM_CONNECTION_PUBLISHED") == "1",
    )
    actual_host, actual_port = server.server_address[:2]
    display_host = "127.0.0.1" if actual_host in {"0.0.0.0", "::"} else actual_host
    url = f"http://{display_host}:{actual_port}/?token={session_token}"
    print(
        f"[connection-manager] {url}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        return 130
    finally:
        application.cancel_and_wait()
        server.server_close()
    return 0


__all__ = [
    "ConnectionJob",
    "ConnectionJobCancelled",
    "ConnectionManagerApplication",
    "ConnectionManagerServer",
    "ConnectionRunner",
    "StatusProvider",
    "run_connection_gui",
    "connection_manager_web_root",
    "setup_web_font_root",
]
