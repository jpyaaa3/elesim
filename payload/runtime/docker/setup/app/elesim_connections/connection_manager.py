"""Persistent, non-secret topology for the EleSim connection manager.

Each host has an advertised DDS address and, for remote management, an
independent SSH destination.  They are often the same on a direct host network,
but must remain separate when the runtime has its own network namespace (for
example a Docker Desktop Tailscale sidecar).
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import ipaddress
import json
import os
import re
import stat
import tempfile
import uuid
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from elesim_setup.network import is_tailscale_interface
from elesim_setup.instance_identity import is_scoped_project


@contextmanager
def workspace_write_lock(folder: Path):
    """Serialize a topology write with the version journal's compare-and-set."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


CONNECTION_SCHEMA_VERSION = 6
LEGACY_CONNECTION_SCHEMA_VERSION = 1
INTERMEDIATE_CONNECTION_SCHEMA_VERSION = 2
PREVIOUS_CONNECTION_SCHEMA_VERSION = 3
MODE_CONNECTION_SCHEMA_VERSION = 4
MODE_FREE_CONNECTION_SCHEMA_VERSION = 5
PREFLIGHT_SCHEMA_VERSION = 2
LEGACY_PREFLIGHT_SCHEMA_VERSION = 1
ROLES = ("pilot", "sim", "ui", "robot")
LEGACY_TOPOLOGY_MODES = frozenset({"full", "simulation-only"})
SECURITY_PROFILES = frozenset({"trusted-network", "sros2"})
SSH_AUTH_MODES = frozenset({"openssh", "tailscale"})
INSTALL_MODES = frozenset({"container", "native"})
LIFECYCLES = frozenset({"compose", "systemd"})
DDS_DISCOVERY_MODES = frozenset({"multicast", "static"})
DDS_RMW_IMPLEMENTATIONS = frozenset({"rmw_cyclonedds_cpp"})
MAX_CONNECTION_FILE_BYTES = 1024 * 1024

_SYSTEM_ID = re.compile(r"^[a-z][a-z0-9_]{0,62}$")
_STABLE_ID = re.compile(r"^[a-z][a-z0-9_-]{0,62}$")
_ENDPOINT_ID = re.compile(r"^[a-z][a-z0-9_-]{0,127}$")
_FINGERPRINT = re.compile(r"^SHA256:[A-Za-z0-9+/]{43}$")
_RELEASE_KEY = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_SECRET_KEYS = (
    "password",
    "passphrase",
    "private_key",
    "privatekey",
    "secret",
    "credential",
    "token",
)


@dataclass(frozen=True)
class DdsEndpoint:
    address: str
    interface: str
    # Non-secret provenance hint.  It is advisory only: addresses are always
    # entered from the host's current state and never hard-coded by setup.
    address_source: str = "manual"

    def validate(self) -> "DdsEndpoint":
        _validate_network_host(
            self.address,
            name="DDS address",
            reject_loopback=True,
            reject_multicast=True,
        )
        interface = _plain_text(self.interface, name="DDS interface", maximum=128)
        if any(character.isspace() for character in interface) or "/" in interface:
            raise ValueError("DDS interface must be an interface name, not a path")
        if self.address_source not in {"manual", "tailscale"}:
            raise ValueError("DDS address_source must be manual or tailscale")
        if self.address_source == "tailscale" and not is_tailscale_interface(interface):
            raise ValueError("a tailscale DDS address must bind a tailscale* interface")
        return self

    def to_dict(self) -> dict[str, str]:
        self.validate()
        result = {"address": self.address, "interface": self.interface}
        if self.address_source != "manual":
            result["address_source"] = self.address_source
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DdsEndpoint":
        if not isinstance(raw, Mapping):
            raise ValueError("dds must be an object")
        values = _strict_object(
            raw,
            required={"address", "interface"},
            optional={"address_source"},
            name="dds",
        )
        return cls(
            address=_required_string(values["address"], name="dds.address"),
            interface=_required_string(values["interface"], name="dds.interface"),
            address_source=_optional_string(
                values.get("address_source", "manual"), name="dds.address_source"
            ) or "manual",
        ).validate()


@dataclass(frozen=True)
class DdsGraphSettings:
    domain_id: int = 1
    rmw_implementation: str = "rmw_cyclonedds_cpp"
    discovery_mode: str = "multicast"

    def validate(self) -> "DdsGraphSettings":
        if isinstance(self.domain_id, bool) or not 0 <= int(self.domain_id) <= 232:
            raise ValueError("DDS domain_id must be in 0..232")
        if self.rmw_implementation not in DDS_RMW_IMPLEMENTATIONS:
            raise ValueError(
                f"unsupported DDS RMW implementation: {self.rmw_implementation!r}"
            )
        if self.discovery_mode not in DDS_DISCOVERY_MODES:
            raise ValueError(
                f"unsupported DDS discovery mode: {self.discovery_mode!r}"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "domain_id": int(self.domain_id),
            "rmw_implementation": self.rmw_implementation,
            "discovery_mode": self.discovery_mode,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DdsGraphSettings":
        values = _strict_object(
            raw,
            required={"domain_id", "rmw_implementation", "discovery_mode"},
            name="dds_graph",
        )
        return cls(
            domain_id=_required_integer(values["domain_id"], name="dds_graph.domain_id"),
            rmw_implementation=_required_string(
                values["rmw_implementation"], name="dds_graph.rmw_implementation"
            ),
            discovery_mode=_required_string(
                values["discovery_mode"], name="dds_graph.discovery_mode"
            ),
        ).validate()


@dataclass(frozen=True)
class SshEndpoint:
    host: str
    port: int
    user: str
    identity_file: str
    pinned_fingerprint: str
    # ``openssh`` uses the local agent or an explicitly selected key.  The
    # ``tailscale`` mode speaks Tailscale SSH directly: it has no private key
    # file and is restricted to Tailscale's port 22 endpoint.
    auth_mode: str = "openssh"

    def validate(self) -> "SshEndpoint":
        _validate_network_host(self.host, name="SSH host")
        if isinstance(self.port, bool) or not 1 <= int(self.port) <= 65535:
            raise ValueError("SSH port must be in 1..65535")
        user = _plain_text(self.user, name="SSH user", maximum=128)
        if any(character.isspace() for character in user):
            raise ValueError("SSH user must not contain whitespace")
        identity = str(self.identity_file)
        if len(identity) > 4096 or "\x00" in identity or "\n" in identity or "\r" in identity:
            raise ValueError("SSH identity_file must be a path, not key contents")
        if (
            not isinstance(self.auth_mode, str)
            or self.auth_mode not in SSH_AUTH_MODES
        ):
            raise ValueError(f"unsupported SSH auth_mode: {self.auth_mode!r}")
        if self.auth_mode == "tailscale":
            if int(self.port) != 22:
                raise ValueError("Tailscale SSH uses port 22")
            if identity.strip():
                raise ValueError("Tailscale SSH must not use a private key file")
        fingerprint = str(self.pinned_fingerprint).strip()
        if not _FINGERPRINT.fullmatch(fingerprint):
            raise ValueError("SSH pinned_fingerprint must be a SHA256 host key fingerprint")
        return self

    @property
    def uses_agent(self) -> bool:
        return self.auth_mode == "openssh" and not self.identity_file.strip()

    @property
    def uses_tailscale_ssh(self) -> bool:
        return self.auth_mode == "tailscale"

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "host": self.host,
            "port": int(self.port),
            "user": self.user,
            "identity_file": self.identity_file,
            "pinned_fingerprint": self.pinned_fingerprint,
            "auth_mode": self.auth_mode,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SshEndpoint":
        values = _strict_object(
            raw,
            required={"host", "port", "user", "identity_file", "pinned_fingerprint"},
            optional={"auth_mode"},
            name="ssh",
        )
        return cls(
            host=_required_string(values["host"], name="ssh.host"),
            port=_required_integer(values["port"], name="ssh.port"),
            user=_required_string(values["user"], name="ssh.user"),
            identity_file=_optional_string(
                values["identity_file"], name="ssh.identity_file"
            ),
            pinned_fingerprint=_required_string(
                values["pinned_fingerprint"], name="ssh.pinned_fingerprint"
            ),
            auth_mode=_optional_string(
                values.get("auth_mode", "openssh"), name="ssh.auth_mode"
            ) or "openssh",
        ).validate()


@dataclass(frozen=True)
class PreflightSshEndpoint:
    """Non-secret SSH target used by the Jetson-less endpoint preflight.

    The preflight deliberately carries no identity path or pinned fingerprint:
    it only checks that the management target derived from the advertised DDS
    IP is reachable and, when requested, asks the existing host key probe to
    reach it.  The
    full :class:`SshEndpoint` remains mandatory for a saved/deployable
    topology, so this type cannot accidentally weaken rollout pinning.
    """

    host: str
    port: int
    user: str
    auth_mode: str = "openssh"

    def validate(self) -> "PreflightSshEndpoint":
        _validate_network_host(self.host, name="preflight SSH host")
        if isinstance(self.port, bool) or not 1 <= int(self.port) <= 65535:
            raise ValueError("preflight SSH port must be in 1..65535")
        user = _plain_text(self.user, name="preflight SSH user", maximum=128)
        if any(character.isspace() for character in user):
            raise ValueError("preflight SSH user must not contain whitespace")
        if self.auth_mode not in SSH_AUTH_MODES:
            raise ValueError(f"unsupported preflight SSH auth_mode: {self.auth_mode!r}")
        if self.auth_mode == "tailscale" and int(self.port) != 22:
            raise ValueError("Tailscale SSH preflight uses port 22")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        result = {"host": self.host, "port": int(self.port), "user": self.user}
        if self.auth_mode != "openssh":
            result["auth_mode"] = self.auth_mode
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PreflightSshEndpoint":
        values = _strict_object(
            raw,
            required={"host", "port", "user"},
            optional={"auth_mode"},
            name="preflight ssh",
        )
        return cls(
            host=_required_string(values["host"], name="preflight.ssh.host"),
            port=_required_integer(values["port"], name="preflight.ssh.port"),
            user=_required_string(values["user"], name="preflight.ssh.user"),
            auth_mode=_optional_string(
                values.get("auth_mode", "openssh"), name="preflight.ssh.auth_mode"
            )
            or "openssh",
        ).validate()


@dataclass(frozen=True)
class PreflightHost:
    """A role-neutral host endpoint for a two-computer connectivity check."""

    host_id: str
    local: bool
    dds: DdsEndpoint
    ssh: PreflightSshEndpoint | None

    def validate(self) -> "PreflightHost":
        if not _STABLE_ID.fullmatch(str(self.host_id)):
            raise ValueError("preflight host_id must be a stable lower-case identifier")
        if not isinstance(self.local, bool):
            raise ValueError("preflight host.local must be boolean")
        self.dds.validate()
        if self.local:
            if self.ssh is not None:
                raise ValueError("the local preflight host must not use SSH")
        elif self.ssh is None:
            raise ValueError("every remote preflight host requires SSH host and port")
        else:
            self.ssh.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "id": self.host_id,
            "local": self.local,
            "dds": self.dds.to_dict(),
            "ssh": None if self.ssh is None else self.ssh.to_dict(),
        }

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        derive_ssh_host_from_dds: bool = False,
    ) -> "PreflightHost":
        values = _strict_object(
            raw,
            required={"id", "local", "dds", "ssh"},
            # Older ephemeral probe payloads carried a user-editable label.
            # Read and discard it so an existing browser payload remains
            # loadable, but never retain or emit it.
            optional={"display_name"},
            name="preflight host",
        )
        if not isinstance(values["local"], bool):
            raise ValueError("preflight host.local must be boolean")
        if not isinstance(values["dds"], Mapping):
            raise ValueError("preflight host.dds must be an object")
        ssh_raw = values["ssh"]
        if ssh_raw is not None and not isinstance(ssh_raw, Mapping):
            raise ValueError("preflight host.ssh must be an object or null")
        dds = DdsEndpoint.from_dict(values["dds"])
        ssh = (
            None
            if ssh_raw is None
            else PreflightSshEndpoint.from_dict(ssh_raw)
        )
        if derive_ssh_host_from_dds and ssh is not None:
            # Schema v1 documented one shared address.  Its serialized SSH
            # host was a mirror, not an independent authority, so preserve
            # that meaning even if a stale v1 file contains a different value.
            ssh = replace(ssh, host=dds.address)
        return cls(
            host_id=_required_string(values["id"], name="preflight host.id"),
            local=values["local"],
            dds=dds,
            ssh=ssh,
        ).validate()


@dataclass(frozen=True)
class TwoHostPreflight:
    """Ephemeral, role-neutral endpoint contract for M2-A.

    This is intentionally not a :class:`ConnectionTopology`: it permits the
    current laptop/computer check while the physical Robot is unavailable, but
    it cannot be saved or passed to a deployment runner.
    """

    hosts: tuple[PreflightHost, ...]
    discovery_mode: str = "static"
    schema_version: int = PREFLIGHT_SCHEMA_VERSION

    def validate(self) -> "TwoHostPreflight":
        if self.schema_version != PREFLIGHT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported preflight schema {self.schema_version!r}; "
                f"expected {PREFLIGHT_SCHEMA_VERSION}"
            )
        if self.discovery_mode not in DDS_DISCOVERY_MODES:
            raise ValueError(
                f"unsupported preflight discovery mode: {self.discovery_mode!r}"
            )
        if len(self.hosts) != 2:
            raise ValueError("the endpoint preflight requires exactly two hosts")
        for host in self.hosts:
            host.validate()
        ids = [host.host_id for host in self.hosts]
        if len(set(ids)) != len(ids):
            raise ValueError("preflight host IDs must be unique")
        addresses = [host.dds.address.casefold() for host in self.hosts]
        if len(set(addresses)) != len(addresses):
            raise ValueError("preflight DDS addresses must be unique")
        if sum(host.local for host in self.hosts) != 1:
            raise ValueError("the endpoint preflight requires exactly one local host")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "discovery_mode": self.discovery_mode,
            "hosts": [host.to_dict() for host in self.hosts],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TwoHostPreflight":
        _reject_secret_fields(raw)
        values = _strict_object(
            raw,
            required={"schema_version", "discovery_mode", "hosts"},
            name="two-host preflight",
        )
        incoming_version = _required_integer(
            values["schema_version"], name="preflight schema_version"
        )
        if incoming_version not in {
            LEGACY_PREFLIGHT_SCHEMA_VERSION,
            PREFLIGHT_SCHEMA_VERSION,
        }:
            raise ValueError(
                f"unsupported preflight schema {incoming_version!r}; expected "
                f"{LEGACY_PREFLIGHT_SCHEMA_VERSION} or {PREFLIGHT_SCHEMA_VERSION}"
            )
        hosts_raw = _object_sequence(values["hosts"], name="preflight hosts")
        return cls(
            schema_version=PREFLIGHT_SCHEMA_VERSION,
            discovery_mode=_required_string(
                values["discovery_mode"], name="preflight discovery_mode"
            ),
            hosts=tuple(
                PreflightHost.from_dict(
                    item,
                    derive_ssh_host_from_dds=(
                        incoming_version == LEGACY_PREFLIGHT_SCHEMA_VERSION
                    ),
                )
                for item in hosts_raw
            ),
        ).validate()

    def discovery_peers(self, host_id: str) -> tuple[str, ...]:
        self.validate()
        if not any(host.host_id == host_id for host in self.hosts):
            raise KeyError(host_id)
        if self.discovery_mode == "multicast":
            return ()
        return tuple(host.dds.address for host in self.hosts if host.host_id != host_id)


@dataclass(frozen=True)
class RoleAssignment:
    role: str
    endpoint_id: str
    # Optional role-card release selection.  The unit-level ``release_key``
    # remains as a compatibility fallback for schema-v1..v6 topologies, while
    # new GUI saves persist the selected key next to the role it belongs to.
    release_key: str = ""

    def validate(self) -> "RoleAssignment":
        if self.role not in ROLES:
            raise ValueError(f"unknown role: {self.role!r}")
        if not _ENDPOINT_ID.fullmatch(str(self.endpoint_id)):
            raise ValueError(
                "endpoint_id must start with lower-case a-z and contain only "
                "lower-case letters, digits, '_' or '-'"
            )
        if not isinstance(self.release_key, str):
            raise ValueError("role.release_key must be a string")
        if self.release_key and _RELEASE_KEY.fullmatch(self.release_key) is None:
            raise ValueError("role.release_key must be a lowercase SHA-256 key")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        result: dict[str, Any] = {
            "role": self.role,
            "endpoint_id": self.endpoint_id,
        }
        if self.release_key:
            result["release_key"] = self.release_key
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RoleAssignment":
        values = _strict_object(
            raw,
            required={"role", "endpoint_id"},
            optional={"release_key"},
            name="role",
        )
        legacy_roles = {"controller": "pilot", "simulator": "sim"}
        role = _required_string(values["role"], name="role.role").lower()
        role = legacy_roles.get(role, role)
        endpoint_id = _required_string(values["endpoint_id"], name="role.endpoint_id")
        endpoint_id = endpoint_id.replace("controller-", "pilot-", 1).replace(
            "simulator-", "sim-", 1
        )
        return cls(
            role=role,
            endpoint_id=endpoint_id,
            release_key=_optional_string(
                values.get("release_key", ""), name="role.release_key"
            ) or "",
        ).validate()


@dataclass(frozen=True)
class DeploymentUnit:
    """One independently installed/lifecycle-managed unit on a host.

    A physical computer is not an installation boundary.  In particular, a
    Jetson may carry the mandatory native Robot unit and a separate Compose
    unit for Pilot/UI.  Each unit keeps its own installation and command paths;
    only the host's network/SSH identity and hardware capability are shared.
    """

    unit_id: str
    assignments: tuple[RoleAssignment, ...]
    install_mode: str = "container"
    install_root: str = "/opt/elesim"
    bin_dir: str = "/usr/local/bin"
    lifecycle: str = "compose"
    # Optional for schema-v1..v5 compatibility.  Schema v6 persists this
    # install/release enrollment; older files normalize to empty values and a
    # remote scoped lifecycle consequently fails closed until enrolled.
    # requires this identity to be explicitly enrolled by the operator.
    install_uuid: str = ""
    project: str = ""
    # Optional content-addressed release selected for this unit.  It is
    # intentionally per-unit: independently built hosts need not share image
    # IDs and therefore cannot share one release key.
    release_key: str = ""

    def validate(self, *, jetson: bool) -> "DeploymentUnit":
        if not _STABLE_ID.fullmatch(str(self.unit_id)):
            raise ValueError("unit_id must be a stable lower-case identifier")
        if self.install_mode not in INSTALL_MODES:
            raise ValueError(f"unsupported unit install_mode: {self.install_mode!r}")
        if self.lifecycle not in LIFECYCLES:
            raise ValueError(f"unsupported unit lifecycle: {self.lifecycle!r}")
        _validate_absolute_posix_path(self.install_root, name="unit.install_root")
        _validate_absolute_posix_path(self.bin_dir, name="unit.bin_dir")
        install_uuid = str(self.install_uuid).strip()
        project = str(self.project).strip()
        if install_uuid != self.install_uuid or project != self.project:
            raise ValueError("unit install identity fields must not contain surrounding whitespace")
        if install_uuid:
            try:
                parsed = uuid.UUID(install_uuid)
            except (ValueError, AttributeError, TypeError) as exc:
                raise ValueError("unit.install_uuid must be a canonical UUID string") from exc
            if str(parsed) != install_uuid:
                raise ValueError("unit.install_uuid must be a canonical UUID string")
            if project and not is_scoped_project(install_uuid, project):
                raise ValueError(
                    "unit.project must be a valid scoped EleSim project"
                )
        elif project:
            raise ValueError("unit.project requires a scoped install_uuid")
        if not isinstance(self.release_key, str):
            raise ValueError("unit.release_key must be a string")
        if self.release_key and _RELEASE_KEY.fullmatch(self.release_key) is None:
            raise ValueError("unit.release_key must be a lowercase SHA-256 key")
        if self.release_key and self.install_mode != "container":
            raise ValueError(
                "native units must not bind a container release"
            )
        if self.release_key and not install_uuid:
            raise ValueError(
                "unit.release_key requires an enrolled install_uuid"
            )
        if self.release_key and not project:
            raise ValueError(
                "unit.release_key requires the enrolled install project"
            )
        if not self.assignments:
            raise ValueError("every deployment unit must own at least one role")
        validated_assignments = tuple(assignment.validate() for assignment in self.assignments)
        roles = [assignment.role for assignment in validated_assignments]
        assignment_release_keys = {
            assignment.release_key
            for assignment in validated_assignments
            if assignment.release_key
        }
        if len(assignment_release_keys) > 1:
            raise ValueError(
                "all roles in one container unit must use the same release key"
            )
        if self.install_mode != "container" and assignment_release_keys:
            raise ValueError("native units must not bind a container release")
        if self.release_key and assignment_release_keys and self.release_key not in assignment_release_keys:
            raise ValueError(
                "unit.release_key must match its role assignment release key"
            )
        if assignment_release_keys and not install_uuid:
            raise ValueError(
                "role.release_key requires an enrolled install_uuid"
            )
        if assignment_release_keys and not project:
            raise ValueError(
                "role.release_key requires the enrolled install project"
            )
        if "robot" in roles:
            if roles != ["robot"]:
                raise ValueError("the native Robot unit must contain only Robot")
            if self.install_mode != "native" or not jetson:
                raise ValueError("Robot requires native installation on a Jetson host")
            if self.lifecycle != "systemd":
                raise ValueError("Robot requires the native systemd lifecycle")
        elif self.install_mode != "container" or self.lifecycle != "compose":
            raise ValueError("Pilot, Sim and UI units require container/Compose")
        elif jetson and "sim" in roles:
            raise ValueError(
                "Sim is currently amd64-only and cannot be assigned to a Jetson "
                "until an ARM64 image is validated"
            )
        return self

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(assignment.role for assignment in self.assignments)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "id": self.unit_id,
            "assignments": [assignment.to_dict() for assignment in self.assignments],
            "install_mode": self.install_mode,
            "install_root": self.install_root,
            "bin_dir": self.bin_dir,
            "lifecycle": self.lifecycle,
        }
        if self.install_uuid:
            result["install_uuid"] = self.install_uuid
            if self.project:
                result["project"] = self.project
        if self.release_key:
            result["release_key"] = self.release_key
        return result

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DeploymentUnit":
        values = _strict_object(
            raw,
            required={"id", "assignments", "install_mode", "install_root", "bin_dir", "lifecycle"},
            optional={"install_uuid", "project", "release_key"},
            name="deployment unit",
        )
        assignments_raw = _object_sequence(values["assignments"], name="unit.assignments")
        return cls(
            unit_id=_required_string(values["id"], name="unit.id"),
            assignments=tuple(RoleAssignment.from_dict(item) for item in assignments_raw),
            install_mode=_required_string(values["install_mode"], name="unit.install_mode"),
            install_root=_required_string(values["install_root"], name="unit.install_root"),
            bin_dir=_required_string(values["bin_dir"], name="unit.bin_dir"),
            lifecycle=_required_string(values["lifecycle"], name="unit.lifecycle"),
            install_uuid=_optional_string(
                values.get("install_uuid", ""), name="unit.install_uuid"
            ) or "",
            project=_optional_string(values.get("project", ""), name="unit.project") or "",
            release_key=_optional_string(values.get("release_key", ""), name="unit.release_key") or "",
        )


@dataclass(frozen=True, init=False)
class ManagedHost:
    host_id: str
    local: bool
    dds: DdsEndpoint
    ssh: SshEndpoint | None
    units: tuple[DeploymentUnit, ...]
    jetson: bool = False

    def __init__(
        self,
        host_id: str,
        local: bool,
        dds: DdsEndpoint,
        ssh: SshEndpoint | None,
        assignments: Sequence[RoleAssignment] | None = None,
        install_mode: str = "container",
        jetson: bool = False,
        install_root: str = "/opt/elesim",
        bin_dir: str = "/usr/local/bin",
        lifecycle: str = "compose",
        units: Sequence[DeploymentUnit] | None = None,
    ) -> None:
        if units is None:
            legacy_assignments = tuple(assignments or ())
            unit_id = "robot-native" if install_mode == "native" else "runtime"
            units = (
                DeploymentUnit(
                    unit_id=unit_id,
                    assignments=legacy_assignments,
                    install_mode=install_mode,
                    install_root=install_root,
                    bin_dir=bin_dir,
                    lifecycle=lifecycle,
                ),
            )
        else:
            units = tuple(units)
            if assignments:
                flattened = tuple(
                    assignment
                    for unit in units
                    for assignment in unit.assignments
                )
                if tuple(assignments) != flattened:
                    raise ValueError("assignments and units disagree")
        object.__setattr__(self, "host_id", host_id)
        object.__setattr__(self, "local", local)
        object.__setattr__(self, "dds", dds)
        object.__setattr__(self, "ssh", ssh)
        object.__setattr__(self, "units", tuple(units))
        object.__setattr__(self, "jetson", jetson)

    @property
    def assignments(self) -> tuple[RoleAssignment, ...]:
        return tuple(
            assignment
            for unit in self.units
            for assignment in unit.assignments
        )

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(assignment.role for assignment in self.assignments)

    @property
    def runtime_units(self) -> tuple[DeploymentUnit, ...]:
        return tuple(unit for unit in self.units if unit.install_mode == "container")

    @property
    def robot_units(self) -> tuple[DeploymentUnit, ...]:
        return tuple(unit for unit in self.units if "robot" in unit.roles)

    @property
    def primary_unit(self) -> DeploymentUnit:
        if not self.units:
            raise ValueError("managed host has no deployment units")
        return self.runtime_units[0] if self.runtime_units else self.units[0]

    # These compatibility properties keep older lifecycle/status code and
    # schema-v3 callers readable while all new serialization is unit-based.
    @property
    def install_mode(self) -> str:
        return self.primary_unit.install_mode

    @property
    def install_root(self) -> str:
        return self.primary_unit.install_root

    @property
    def bin_dir(self) -> str:
        return self.primary_unit.bin_dir

    @property
    def lifecycle(self) -> str:
        return self.primary_unit.lifecycle

    def validate(self) -> "ManagedHost":
        if not _STABLE_ID.fullmatch(str(self.host_id)):
            raise ValueError("host_id must be a stable lower-case identifier")
        if not isinstance(self.local, bool):
            raise ValueError("host.local must be boolean")
        self.dds.validate()
        if self.local:
            if self.ssh is not None:
                raise ValueError("the local host must not use its SSH endpoint")
        elif self.ssh is None:
            raise ValueError("every remote host requires an explicit SSH endpoint")
        else:
            self.ssh.validate()
        if not isinstance(self.jetson, bool):
            raise ValueError("host.jetson must be boolean")
        if not self.units:
            raise ValueError("every managed host must own at least one deployment unit")
        unit_ids = [unit.unit_id for unit in self.units]
        if len(set(unit_ids)) != len(unit_ids):
            raise ValueError(f"host {self.host_id!r} has duplicate deployment unit IDs")
        roles = self.roles
        if self.jetson and "robot" not in roles:
            raise ValueError(
                "a Jetson host must include the mandatory native Robot unit; "
                "place Pilot/UI in a separate container unit if needed"
            )
        for unit in self.units:
            unit.validate(jetson=self.jetson)
        if len(self.robot_units) > 1:
            raise ValueError(
                "a host may have only one native Robot unit because the physical "
                "device, Unitree IPC socket, and systemd lifecycle are exclusive"
            )
        if len(self.runtime_units) > 1:
            raise ValueError(
                "a host may have only one container/Compose unit because the "
                "install-scoped aggregate owns all container roles on that host"
            )
        # Deployment units are independent installation boundaries.  In
        # particular, a Jetson's native Robot and optional Compose unit must
        # not share a prefix/bin pair: each owns its own install state,
        # wrappers, ownership manifest and security root.  A shared path would
        # make one unit's ``elesim-net`` wrapper address the other unit.
        if len(self.units) > 1:
            managed_paths = tuple(
                (PurePosixPath(unit.install_root), PurePosixPath(unit.bin_dir))
                for unit in self.units
            )
            for index, (install_root, bin_dir) in enumerate(managed_paths):
                for other_install_root, other_bin_dir in managed_paths[index + 1 :]:
                    if any(
                        _posix_paths_overlap(left, right)
                        for left, right in (
                            (install_root, other_install_root),
                            (install_root, other_bin_dir),
                            (bin_dir, other_install_root),
                            (bin_dir, other_bin_dir),
                        )
                    ):
                        raise ValueError(
                            "mixed deployment units must use independent install_root/bin_dir paths"
                        )
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        result: dict[str, Any] = {
            "id": self.host_id,
            "local": self.local,
            "dds": self.dds.to_dict(),
            "ssh": None if self.ssh is None else self.ssh.to_dict(),
            "jetson": self.jetson,
            "units": [unit.to_dict() for unit in self.units],
        }
        # Keep a read-compatible mirror for homogeneous schema-v3 files.  It
        # is intentionally derived, never consumed by new code, and can be
        # removed when the persistent topology schema is next bumped.
        if len(self.units) == 1:
            unit = self.units[0]
            result.update(
                {
                    "assignments": [assignment.to_dict() for assignment in self.assignments],
                    "install_mode": unit.install_mode,
                    "install_root": unit.install_root,
                    "bin_dir": unit.bin_dir,
                    "lifecycle": unit.lifecycle,
                }
            )
        return result

    @classmethod
    def from_dict(
        cls,
        raw: Mapping[str, Any],
        *,
        derive_ssh_host_from_dds: bool = False,
    ) -> "ManagedHost":
        values = _strict_object(
            raw,
            required={"id", "local", "dds", "ssh", "jetson"},
            optional={
                # Schema-v1..v3 files may still contain the retired label.
                # It is deliberately ignored during migration and is never
                # represented by ManagedHost or written back out.
                "display_name",
                "units",
                "assignments",
                "install_mode",
                "install_root",
                "bin_dir",
                "lifecycle",
                # Older schema-v3 files exposed Coturn on the Sim host card.
                # Coturn is now derived from the Sim installation and this
                # legacy value is intentionally discarded on the next save.
                "coturn",
            },
            name="host",
        )
        if not isinstance(values["local"], bool) or not isinstance(values["jetson"], bool):
            raise ValueError("host.local and host.jetson must be boolean")
        ssh_raw = values["ssh"]
        if ssh_raw is not None and not isinstance(ssh_raw, Mapping):
            raise ValueError("host.ssh must be an object or null")
        if not isinstance(values["dds"], Mapping):
            raise ValueError("host.dds must be an object")
        units_raw = values.get("units")
        if units_raw is not None:
            units = tuple(
                DeploymentUnit.from_dict(item)
                for item in _object_sequence(units_raw, name="units")
            )
            # Old callers sometimes edit the mirrored fields in a loaded
            # object.  Honour that explicit legacy edit only when it differs
            # from the canonical unit representation.
            if "assignments" in values:
                legacy_assignments = tuple(
                    RoleAssignment.from_dict(item)
                    for item in _object_sequence(values["assignments"], name="assignments")
                )
                canonical = tuple(
                    assignment for unit in units for assignment in unit.assignments
                )
                legacy_fields = {
                    "install_mode": values.get("install_mode"),
                    "install_root": values.get("install_root"),
                    "bin_dir": values.get("bin_dir"),
                    "lifecycle": values.get("lifecycle"),
                }
                unit = units[0] if len(units) == 1 else None
                differs = legacy_assignments != canonical or (
                    unit is not None
                    and any(legacy_fields[key] != getattr(unit, key) for key in legacy_fields)
                )
                if differs:
                    # The host-level assignment list is only a compatibility
                    # mirror.  A pre-v6 editor may change an endpoint there
                    # without carrying the newer role-card release field;
                    # preserve the canonical enrollment/release binding while
                    # honoring that explicit endpoint edit.
                    if unit is not None:
                        merged_assignments = []
                        for index, assignment in enumerate(legacy_assignments):
                            release = assignment.release_key
                            if not release and index < len(unit.assignments):
                                candidate = unit.assignments[index]
                                if candidate.role == assignment.role:
                                    release = candidate.release_key or unit.release_key
                            if not release:
                                matches = [
                                    candidate
                                    for candidate in unit.assignments
                                    if candidate.role == assignment.role
                                    and candidate.release_key
                                ]
                                if len(matches) == 1:
                                    release = matches[0].release_key
                            merged_assignments.append(
                                replace(assignment, release_key=release)
                                if release != assignment.release_key
                                else assignment
                            )
                        legacy_assignments = tuple(merged_assignments)
                    units = (
                        DeploymentUnit(
                            unit_id=(unit.unit_id if unit is not None else "runtime"),
                            assignments=legacy_assignments,
                            install_mode=_required_string(
                                values["install_mode"], name="install_mode"
                            ),
                            install_root=_required_string(
                                values["install_root"], name="install_root"
                            ),
                            bin_dir=_required_string(
                                values["bin_dir"], name="bin_dir"
                            ),
                            lifecycle=_required_string(
                                values["lifecycle"], name="lifecycle"
                            ),
                            # ``units`` is canonical in schema-v6.  A
                            # one-unit legacy mirror edit may still rebuild
                            # that unit, but must not discard its enrollment
                            # or selected immutable release.
                            install_uuid=(unit.install_uuid if unit is not None else ""),
                            project=(unit.project if unit is not None else ""),
                            release_key=(unit.release_key if unit is not None else ""),
                        ),
                    )
        else:
            required_legacy = {
                "assignments",
                "install_mode",
                "install_root",
                "bin_dir",
                "lifecycle",
            }
            missing = sorted(key for key in required_legacy if key not in values)
            if missing:
                raise ValueError(
                    "host is missing deployment units and legacy fields: "
                    + ", ".join(missing)
                )
            assignments_raw = _object_sequence(values["assignments"], name="assignments")
            units = (
                DeploymentUnit(
                    unit_id="robot-native" if values["install_mode"] == "native" else "runtime",
                    assignments=tuple(RoleAssignment.from_dict(item) for item in assignments_raw),
                    install_mode=_required_string(values["install_mode"], name="install_mode"),
                    install_root=_required_string(values["install_root"], name="install_root"),
                    bin_dir=_required_string(values["bin_dir"], name="bin_dir"),
                    lifecycle=_required_string(values["lifecycle"], name="lifecycle"),
                ),
            )
        dds = DdsEndpoint.from_dict(values["dds"])
        ssh = None if ssh_raw is None else SshEndpoint.from_dict(ssh_raw)
        if derive_ssh_host_from_dds and ssh is not None:
            # Connection schemas v1-v3 exposed one shared address.  Keep that
            # historical contract during migration; only v4 gives ssh.host
            # independent authority.
            ssh = replace(ssh, host=dds.address)
        return cls(
            host_id=_required_string(values["id"], name="host.id"),
            local=values["local"],
            dds=dds,
            ssh=ssh,
            jetson=values["jetson"],
            units=units,
        ).validate()


@dataclass(frozen=True)
class ConnectionTopology:
    system_id: str
    security_profile: str
    hosts: tuple[ManagedHost, ...]
    dds_graph: DdsGraphSettings = DdsGraphSettings()
    schema_version: int = CONNECTION_SCHEMA_VERSION

    def validate(self) -> "ConnectionTopology":
        if self.schema_version != CONNECTION_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported connection schema {self.schema_version!r}; "
                f"expected {CONNECTION_SCHEMA_VERSION}"
            )
        if not _SYSTEM_ID.fullmatch(str(self.system_id)):
            raise ValueError("system_id must be a ROS-safe lower-case identifier")
        if self.security_profile not in SECURITY_PROFILES:
            raise ValueError(f"unsupported security_profile: {self.security_profile!r}")
        self.dds_graph.validate()
        if not 1 <= len(self.hosts) <= len(ROLES):
            raise ValueError("a managed topology requires 1..4 active hosts")
        for host in self.hosts:
            host.validate()
        host_ids = [host.host_id for host in self.hosts]
        if len(set(host_ids)) != len(host_ids):
            raise ValueError("host IDs must be unique")
        dds_addresses = [host.dds.address.casefold() for host in self.hosts]
        if len(set(dds_addresses)) != len(dds_addresses):
            raise ValueError("active host DDS addresses must be unique")
        routed_addresses = any(
            host.dds.address_source == "tailscale"
            or _is_tailscale_ipv4(host.dds.address)
            or is_tailscale_interface(host.dds.interface)
            for host in self.hosts
        )
        if (
            len(self.hosts) > 1
            and self.dds_graph.discovery_mode == "multicast"
            and routed_addresses
        ):
            raise ValueError(
                "multicast DDS discovery cannot cross Tailscale/routed VPN hosts; "
                "select static discovery so every host uses active-host DDS "
                "addresses, including its own address, as direct peers"
            )
        if sum(host.local for host in self.hosts) != 1:
            raise ValueError("exactly one managed host must be local")
        if "robot" in next(host for host in self.hosts if host.local).roles:
            raise ValueError(
                "the operator-owned authority host cannot be the Robot host"
            )

        endpoint_ids: list[str] = []
        for host in self.hosts:
            for assignment in host.assignments:
                assignment.validate()
                endpoint_ids.append(assignment.endpoint_id)
        if len(set(endpoint_ids)) != len(endpoint_ids):
            raise ValueError("endpoint IDs must be unique across the topology")
        endpoint_keys = [canonical_endpoint_key(value) for value in endpoint_ids]
        if len(set(endpoint_keys)) != len(endpoint_keys):
            raise ValueError(
                "endpoint IDs must remain unique after '-' to '_' canonicalization"
            )
        return self

    @property
    def local_host(self) -> ManagedHost:
        self.validate()
        return next(host for host in self.hosts if host.local)

    def host(self, host_id: str) -> ManagedHost:
        for host in self.hosts:
            if host.host_id == host_id:
                return host
        raise KeyError(host_id)

    def discovery_peers(self, host_id: str) -> tuple[str, ...]:
        """Return validated static discovery seeds for one active host."""

        self.validate()
        host = self.host(host_id)
        if self.dds_graph.discovery_mode == "multicast":
            return ()
        # Every participant on a static-discovery host must be able to seed
        # the host-local graph as well as the remote graph.  Omitting the
        # local locator for a distributed topology with co-located roles leaves a
        # co-located Pilot/Sim pair dependent on a remote UI participant to
        # exchange discovery data.  CycloneDDS does not use an application
        # peer as a discovery router, so that pair can see the UI while never
        # becoming mutually live.  A participant ignores its own locator;
        # retaining it is therefore safe and is required for co-located roles.
        peers: list[str] = [host.dds.address]
        peers.extend(
            other.dds.address
            for other in self.hosts
            if other.host_id != host_id
        )
        return tuple(dict.fromkeys(peers))

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "system_id": self.system_id,
            "security_profile": self.security_profile,
            "dds_graph": self.dds_graph.to_dict(),
            "hosts": [host.to_dict() for host in self.hosts],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ConnectionTopology":
        _reject_secret_fields(raw)
        if not isinstance(raw, Mapping):
            raise ValueError("connection topology must be an object")
        if "schema_version" not in raw:
            _strict_object(
                raw,
                required={
                    "schema_version",
                    "system_id",
                    "security_profile",
                    "dds_graph",
                    "hosts",
                },
                name="connection topology",
            )
        incoming_version = _required_integer(
            raw.get("schema_version"), name="schema_version"
        )
        common_fields = {
            "schema_version",
            "system_id",
            "security_profile",
            "dds_graph",
            "hosts",
        }
        if incoming_version == LEGACY_CONNECTION_SCHEMA_VERSION:
            values = _strict_object(
                raw, required=common_fields, name="connection topology"
            )
        elif incoming_version in (
            INTERMEDIATE_CONNECTION_SCHEMA_VERSION,
            PREVIOUS_CONNECTION_SCHEMA_VERSION,
            MODE_CONNECTION_SCHEMA_VERSION,
        ):
            values = _strict_object(
                raw,
                required=common_fields | {"topology_mode"},
                name="connection topology",
            )
            legacy_topology_mode = _required_string(
                values["topology_mode"], name="topology_mode"
            )
            if legacy_topology_mode not in LEGACY_TOPOLOGY_MODES:
                raise ValueError(
                    f"unsupported legacy topology_mode: {legacy_topology_mode!r}"
                )
        elif incoming_version in {
            MODE_FREE_CONNECTION_SCHEMA_VERSION,
            CONNECTION_SCHEMA_VERSION,
        }:
            values = _strict_object(
                raw, required=common_fields, name="connection topology"
            )
        else:
            raise ValueError(
                f"unsupported connection schema {incoming_version!r}; "
                f"expected {LEGACY_CONNECTION_SCHEMA_VERSION}, "
                f"{INTERMEDIATE_CONNECTION_SCHEMA_VERSION}, "
                f"{PREVIOUS_CONNECTION_SCHEMA_VERSION}, "
                f"{MODE_CONNECTION_SCHEMA_VERSION}, "
                f"{MODE_FREE_CONNECTION_SCHEMA_VERSION} or {CONNECTION_SCHEMA_VERSION}"
            )
        hosts_raw = _object_sequence(values["hosts"], name="hosts")
        if not isinstance(values["dds_graph"], Mapping):
            raise ValueError("dds_graph must be an object")
        return cls(
            schema_version=CONNECTION_SCHEMA_VERSION,
            system_id=_required_string(values["system_id"], name="system_id"),
            security_profile=_required_string(
                values["security_profile"], name="security_profile"
            ),
            hosts=tuple(
                ManagedHost.from_dict(
                    item,
                    derive_ssh_host_from_dds=(
                        incoming_version
                        in {
                            LEGACY_CONNECTION_SCHEMA_VERSION,
                            INTERMEDIATE_CONNECTION_SCHEMA_VERSION,
                            PREVIOUS_CONNECTION_SCHEMA_VERSION,
                        }
                    ),
                )
                for item in hosts_raw
            ),
            dds_graph=DdsGraphSettings.from_dict(values["dds_graph"]),
        ).validate()

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "ConnectionTopology":
        candidate = Path(path).expanduser()
        _ensure_no_symlink_ancestors(candidate, name="connection topology")
        if candidate.is_symlink():
            raise ValueError(f"connection topology must not be a symlink: {candidate}")
        source = candidate.resolve()
        if not source.is_file():
            raise ValueError(f"connection topology is not a regular file: {source}")
        if source.stat().st_size > MAX_CONNECTION_FILE_BYTES:
            raise ValueError(f"connection topology is unexpectedly large: {source}")
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid connection topology JSON: {source}") from exc
        if not isinstance(raw, Mapping):
            raise ValueError("connection topology JSON must be an object")
        return cls.from_dict(raw)

    def save(self, path: str | os.PathLike[str], *, version_transaction: bool = False) -> Path:
        self.validate()
        candidate = Path(path).expanduser()
        _ensure_no_symlink_ancestors(candidate, name="connection topology")
        if candidate.is_symlink():
            raise ValueError(f"refusing to replace symlink: {candidate}")
        destination = candidate.parent.resolve() / candidate.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with workspace_write_lock(destination.parent):
            if not version_transaction and destination.name == "topology.json":
                from .instance_update import guard_topology
                guard_topology(destination, self)
            return self._write_topology(destination)

    def _write_topology(self, destination: Path) -> Path:
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n"
        temporary: Path | None = None
        try:
            descriptor, name = tempfile.mkstemp(
                dir=destination.parent, prefix=f".{destination.name}.", text=True
            )
            temporary = Path(name)
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            os.chmod(destination, 0o600)
            directory = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        mode = stat.S_IMODE(destination.stat().st_mode)
        if mode != 0o600:
            raise OSError(f"connection topology mode is {mode:o}, expected 600")
        return destination


def _strict_object(
    raw: Mapping[str, Any], *, required: set[str], name: str,
    optional: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be an object")
    keys = {str(key) for key in raw}
    missing = sorted(required - keys)
    allowed = required | set(optional or ())
    unknown = sorted(keys - allowed)
    if missing:
        raise ValueError(f"{name} is missing fields: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{name} has unknown fields: {', '.join(unknown)}")
    return dict(raw)


def _object_sequence(value: Any, *, name: str) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be an array")
    if any(not isinstance(item, Mapping) for item in value):
        raise ValueError(f"every {name} item must be an object")
    return tuple(value)


def _required_string(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _optional_string(value: Any, *, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _required_integer(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _plain_text(value: Any, *, name: str, maximum: int) -> str:
    text = str(value).strip()
    if not text or len(text) > maximum or any(ord(character) < 32 for character in text):
        raise ValueError(f"{name} must be plain text of at most {maximum} characters")
    return text


def _validate_network_host(
    host: Any,
    *,
    name: str,
    reject_loopback: bool = False,
    reject_multicast: bool = False,
) -> None:
    value = _plain_text(host, name=name, maximum=255)
    unbracketed = value.removeprefix("[").removesuffix("]")
    if "://" in value or "/" in value or any(character.isspace() for character in value):
        raise ValueError(f"{name} must be a hostname or IP without a port")
    try:
        address = ipaddress.ip_address(unbracketed)
    except ValueError:
        if ":" in unbracketed:
            raise ValueError(f"{name} must not include a port")
        return
    if address.is_unspecified:
        raise ValueError(f"{name} must not be an unspecified bind address")
    if reject_loopback and address.is_loopback:
        raise ValueError(f"{name} must not be a loopback address")
    if reject_multicast and address.is_multicast:
        raise ValueError(f"{name} must not be a multicast address")


def _is_tailscale_ipv4(value: str) -> bool:
    """Return whether an address is in Tailscale's CGNAT IPv4 pool."""

    try:
        address = ipaddress.ip_address(str(value).strip())
    except ValueError:
        return False
    return address.version == 4 and address in ipaddress.ip_network("100.64.0.0/10")


def _validate_absolute_posix_path(value: Any, *, name: str) -> None:
    text = _plain_text(value, name=name, maximum=4096)
    path = PurePosixPath(text)
    if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
        raise ValueError(f"{name} must be a contained absolute POSIX path")


def _posix_paths_overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    """Return whether either absolute path contains the other."""

    return left == right or left in right.parents or right in left.parents


def _ensure_no_symlink_ancestors(path: Path, *, name: str) -> None:
    """Keep topology reads/writes inside the lexical path selected by setup.

    ``Path.resolve()`` alone follows a replaced parent directory.  The
    connection manager persists deployment authority, so a symlinked parent
    would let a local attacker redirect the topology file outside the manager
    state directory between validation and the atomic replace.
    """

    lexical = Path(os.path.abspath(os.fspath(path.expanduser())))
    current = lexical
    while True:
        if current.is_symlink():
            raise ValueError(f"{name} path contains a symlink: {current}")
        parent = current.parent
        if parent == current:
            break
        current = parent


def canonical_endpoint_key(endpoint_id: str) -> str:
    if not _ENDPOINT_ID.fullmatch(str(endpoint_id)):
        raise ValueError(f"invalid endpoint_id: {endpoint_id!r}")
    return str(endpoint_id).replace("-", "_")[:63]


def operator_home_path() -> Path:
    """Return the host HOME mounted into the connection-manager container."""

    configured = os.environ.get("ELESIM_OPERATOR_HOME", "").strip()
    candidate = Path(configured) if configured else Path.home()
    if not candidate.is_absolute():
        raise ValueError("ELESIM_OPERATOR_HOME must be an absolute path")
    return candidate.resolve()


def resolve_ssh_identity_path(identity_file: str) -> Path:
    """Resolve an identity path against the operator HOME, not container HOME."""

    raw = str(identity_file).strip()
    if not raw:
        raise ValueError("SSH identity_file is empty; use SSH agent mode")
    operator_home = operator_home_path()
    if raw == "~":
        candidate = operator_home
    elif raw.startswith("~/"):
        candidate = operator_home / raw[2:]
    else:
        candidate = Path(raw)
        if not candidate.is_absolute():
            raise ValueError("SSH identity_file must be an absolute or '~/...' path")
    normalized = Path(os.path.abspath(candidate))
    if raw == "~" or raw.startswith("~/"):
        if operator_home != normalized and operator_home not in normalized.parents:
            raise ValueError("SSH identity_file '~/...' path escapes operator HOME")
    return normalized


def _reject_secret_fields(value: Any, *, path: str = "root") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = str(key).casefold().replace("-", "_")
            if any(marker in name for marker in _FORBIDDEN_SECRET_KEYS):
                raise ValueError(f"secret material is forbidden in connection state: {path}.{key}")
            _reject_secret_fields(child, path=f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            _reject_secret_fields(child, path=f"{path}[{index}]")


__all__ = [
    "CONNECTION_SCHEMA_VERSION",
    "LEGACY_CONNECTION_SCHEMA_VERSION",
    "INTERMEDIATE_CONNECTION_SCHEMA_VERSION",
    "PREVIOUS_CONNECTION_SCHEMA_VERSION",
    "MODE_CONNECTION_SCHEMA_VERSION",
    "MODE_FREE_CONNECTION_SCHEMA_VERSION",
    "PREFLIGHT_SCHEMA_VERSION",
    "LEGACY_PREFLIGHT_SCHEMA_VERSION",
    "INSTALL_MODES",
    "LIFECYCLES",
    "ROLES",
    "SECURITY_PROFILES",
    "SSH_AUTH_MODES",
    "ConnectionTopology",
    "DdsEndpoint",
    "DdsGraphSettings",
    "DeploymentUnit",
    "ManagedHost",
    "PreflightHost",
    "PreflightSshEndpoint",
    "RoleAssignment",
    "SshEndpoint",
    "TwoHostPreflight",
    "canonical_endpoint_key",
    "operator_home_path",
    "resolve_ssh_identity_path",
]
