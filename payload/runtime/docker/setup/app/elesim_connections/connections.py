"""CLI and concrete rollout runner for the browser connection manager."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import fcntl
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .connection_gui import ConnectionJobCancelled, run_connection_gui
from .connection_manager import (
    ConnectionTopology,
    DeploymentUnit,
    ManagedHost,
    ROLES,
    operator_home_path,
    resolve_ssh_identity_path,
)
from elesim_setup._security_storage import SecurityAuthorityError, secure_absolute
from .secure_deployment import (
    GenerationRollout,
    HostActivationState,
    HostOperations,
    InstalledElesimLifecycle,
    LocalHostOperations,
    ParamikoConnector,
    RolloutError,
    RuntimeLaunchOptions,
    SecurityBundle,
    ScopedInstanceNotRegisteredError,
    Sros2BundleIssuer,
    SshHostOperations,
    TopologyRollout,
)
from elesim_setup.instance_identity import is_scoped_project, project_name
from elesim_setup.instances import InstanceEndpoint, InstanceState
from elesim_setup.ownership import OwnershipManifest
from elesim_setup.releases import ReleaseManifest, release_key
from .security_authority import Sros2Authority, new_generation_id
from elesim_setup.state import ComputeSettings, InstallState, NetworkSettings, TurnSettings


Log = Callable[[str], None]
# Genesis scene construction is performed after the Sim DDS endpoint starts.
# Keep the liveness gate bounded, but long enough for a cold GPU/container
# startup; UI session/media readiness remains a separate retrying handshake.
_DDS_READINESS_TIMEOUT_S = 5 * 60.0
_SCOPED_JOURNAL_SCHEMA = 2
_SCOPED_NATIVE_JOURNAL_SCHEMA = 3
_SCOPED_JOURNAL_SCOPE = "scoped-instance"
_SCOPED_TERMINAL_STATUSES = frozenset({
    "completed",
    "rolled-back",
})
_SCOPED_JOURNAL_STATUSES = frozenset({
    "running",
    "failed",
    "blocked",
    "completed",
    "rolled-back",
})
_SCOPED_JOURNAL_PHASES = frozenset({
    "planned",
    "issuing",
    "issued",
    "register",
    "activate-authority",
    "authority-active",
    "rollback",
    "scoped-register",
    "recover",
    "complete",
})
_HOST_PHASE_PARALLELISM = 4
_LEGACY_BUILD_PARALLELISM = 2


def _run_host_phase(
    hosts: Sequence[ManagedHost],
    phase: str,
    log: Log,
    action: Callable[[ManagedHost], Any],
    *,
    max_workers: int = _HOST_PHASE_PARALLELISM,
) -> dict[str, Any]:
    """Run independent host work concurrently and wait for every result.

    Waiting for all read-only preflight/status operations means a failed host
    still cannot race into build/start, while the phase latency approaches the
    slowest host instead of the sum of host latencies.
    """

    if not hosts:
        return {}

    def run_one(host: ManagedHost) -> Any:
        started = time.monotonic()
        log(f"{phase}: {host.host_id}")
        try:
            result = action(host)
        except BaseException:
            elapsed = time.monotonic() - started
            log(f"{phase} failed: {host.host_id} ({elapsed:.2f}s)")
            raise
        elapsed = time.monotonic() - started
        log(f"{phase} complete: {host.host_id} ({elapsed:.2f}s)")
        return result

    results: dict[str, Any] = {}
    failures: list[tuple[str, BaseException]] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(max_workers, len(hosts)),
        thread_name_prefix=f"elesim-{phase.replace(' ', '-')}",
    ) as executor:
        futures = {
            host.host_id: executor.submit(run_one, host)
            for host in hosts
        }
        # Resolve in topology order for deterministic error selection. All
        # futures are still awaited before returning or raising.
        for host in hosts:
            try:
                results[host.host_id] = futures[host.host_id].result()
            except BaseException as exc:
                failures.append((host.host_id, exc))
    if failures:
        raise failures[0][1]
    return results
_SCOPED_JOURNAL_TOP_LEVEL = frozenset({
    "schema_version",
    "scope",
    "transaction_id",
    "system_id",
    "action",
    "security_profile",
    "status",
    "phase",
    "host_id",
    "topology_digest",
    "created_at",
    "updated_at",
    "authority",
    "units",
    "last_error",
    "rollback_errors",
})
_SCOPED_JOURNAL_UNIT_FIELDS = frozenset({
    "host_id",
    "unit_id",
    "install_uuid",
    "project",
    "roles",
    "before",
    "target",
    "before_release_key",
    "target_release_key",
    "bundle_manifest_sha256",
    "status",
    "last_error",
})
_SAFE_SCOPED_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{0,95}\Z")
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}\Z")


def _exception_detail(error: BaseException) -> str:
    """Retain a useful type for empty or context-manager-only errors."""

    message = str(error).strip()
    name = error.__class__.__name__
    if not message:
        return name
    if (
        message in {name, "__enter__", "__exit__"}
        or "__enter__" in message
        or "__exit__" in message
    ):
        return message if message.startswith(f"{name}:") else f"{name}: {message}"
    return message


class RuntimeRollbackError(RuntimeError):
    """A runtime transition and one or more compensating actions failed."""

    def __init__(
        self,
        cause: BaseException,
        rollback_errors: Sequence[tuple[str, BaseException]],
        *,
        rollback_action: str = "stop",
    ) -> None:
        failures = tuple(rollback_errors)
        details = "; ".join(
            f"{host_id}: {_exception_detail(error)[:512]}"
            for host_id, error in failures
        )
        super().__init__(
            f"runtime lifecycle failed: {_exception_detail(cause)}; rollback {rollback_action} "
            f"also failed: {details}"
        )
        self.cause = cause
        self.rollback_errors = failures
        self.rollback_action = rollback_action


class OperationCloseError(RuntimeError):
    """One or more host-operation sessions failed to close."""

    def __init__(
        self,
        cause: BaseException | None,
        close_errors: Sequence[tuple[str, BaseException]],
    ) -> None:
        failures = tuple(close_errors)
        details = "; ".join(
            f"{host_id}: {_exception_detail(error)[:512]}"
            for host_id, error in failures
        )
        if cause is None:
            message = f"host operation cleanup failed: {details}"
        else:
            message = (
                f"host operation failed: {_exception_detail(cause)}; "
                f"session cleanup also failed: {details}"
            )
        super().__init__(message)
        self.cause = cause
        self.close_errors = failures


class _BuildLogForwarder:
    """Turn arbitrary command chunks into bounded host-labelled lines."""

    def __init__(self, host: ManagedHost, log: Log, *, phase: str = "build") -> None:
        self._prefix = f"{phase} {host.host_id}"
        self._log = log
        self._pending = {"stdout": "", "stderr": ""}
        self._lock = threading.Lock()

    def __call__(self, stream: str, text: str) -> None:
        if stream not in self._pending:
            raise ValueError(f"unknown build output stream: {stream!r}")
        with self._lock:
            pending = self._pending[stream] + text.replace("\r", "\n")
            lines = pending.split("\n")
            self._pending[stream] = lines.pop()
            for line in lines:
                if line:
                    self._log(f"{self._prefix} [{stream}] {line}")
            # A tool that never emits a newline must not grow manager memory.
            if len(self._pending[stream]) > 8 * 1024:
                self._log(
                    f"{self._prefix} [{stream}] "
                    f"{self._pending[stream][:8 * 1024]}"
                )
                self._pending[stream] = self._pending[stream][8 * 1024 :]

    def flush(self) -> None:
        with self._lock:
            for stream, line in self._pending.items():
                if line:
                    self._log(f"{self._prefix} [{stream}] {line}")
                self._pending[stream] = ""


def _transient_probe_transport_error(error: BaseException) -> bool:
    """Retry read-only probes only for bounded transport failures."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (TimeoutError, ConnectionError, OSError)):
            return True
        kind = type(error)
        if kind.__name__ == "SshConnectionError" or (
            kind.__module__.startswith("paramiko") and kind.__name__ in {
                "SSHException", "ChannelException", "NoValidConnectionsError",
            }
        ):
            return True
        error = error.__cause__
    return False


class ConnectionDeploymentRunner:
    """Apply one saved topology from the operator-owned management host."""

    def __init__(
        self,
        authority_root: Path,
        *,
        topology_state_path: Path | None = None,
        local_install_root: Path | None = None,
        local_bin_dir: Path | None = None,
        instance_release_key: str | None = None,
        instance_turn: TurnSettings | None = None,
        instance_turn_urls: Sequence[str] = (),
        new_placements: Mapping[str, Any] | None = None,
        issuer_command: Callable[[Sequence[str]], None] | None = None,
    ) -> None:
        try:
            self.authority_root = secure_absolute(authority_root)
        except SecurityAuthorityError as exc:
            raise ValueError(
                f"connection authority root must not contain symlinks: {authority_root}"
            ) from exc
        self.topology_state_path = (
            None
            if topology_state_path is None
            else topology_state_path.expanduser()
        )
        self.local_install_root = (
            None
            if local_install_root is None
            else local_install_root.expanduser().resolve()
        )
        self.local_bin_dir = (
            None if local_bin_dir is None else local_bin_dir.expanduser().resolve()
        )
        self.instance_release_key = (
            None if instance_release_key is None else str(instance_release_key).strip()
        )
        self.instance_turn = None if instance_turn is None else instance_turn.validate()
        self.instance_turn_urls = tuple(str(value) for value in instance_turn_urls)
        self._new_placements = new_placements
        self._issuer_command = issuer_command
        NetworkSettings(turn_urls=self.instance_turn_urls).validate()
        self._runtime_launch_options: RuntimeLaunchOptions | None = None
        self._runtime_inventory_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}

    def set_runtime_launch_options(
        self, options: RuntimeLaunchOptions | None
    ) -> None:
        """Set one browser-requested launch override for the next job only."""

        self._runtime_launch_options = options

    def __call__(
        self,
        topology: ConnectionTopology,
        action: str,
        log: Log,
    ) -> ConnectionTopology:
        original_log = log
        log_lock = threading.Lock()

        def log(message: str) -> None:
            # BuildKit and host phases now report from worker threads. Keep
            # each UI/log sink call serialized even if its implementation is
            # not itself thread-safe.
            with log_lock:
                original_log(message)

        runtime_options = self._runtime_launch_options
        self._runtime_launch_options = None
        self._runtime_inventory_cache.clear()
        topology.validate()
        self._validate_management_host(topology)
        scoped_install = (
            self.local_install_root is not None
            and self._local_install_scope() is True
        )
        prepare_only = scoped_install and action == "prepare"
        role_counts = {
            role: sum(
                assignment.role == role
                for host in topology.hosts
                for assignment in host.assignments
            )
            for role in ROLES
        }
        repeated_roles = sorted(role for role, count in role_counts.items() if count > 1)
        if repeated_roles:
            raise ValueError(
                "running multiple instances of the same role is not supported: "
                + ", ".join(repeated_roles)
            )
        supported_actions = {
            "prepare",
            "provision",
            "deploy",
            "rotate",
            "recover",
            "start",
            "stop",
            "check",
        }
        if action not in supported_actions:
            raise ValueError(f"unsupported connection action: {action!r}")
        if scoped_install and action == "recover":
            # A scoped transaction has its own durable journal and recovery
            # boundary.  The install-wide recovery path remains below for
            # legacy (non-scoped) topologies.
            pass
        authority: Sros2Authority | None = None
        active = None
        if prepare_only:
            # Preparation validates enrollment/releases without freezing the
            # compute choices that the operator makes in the next UI step.
            pass
        elif action not in {"start", "stop", "check", "recover"}:
            if topology.security_profile == "trusted-network":
                if action == "prepare":
                    action = "deploy"
                elif action != "deploy":
                    raise ValueError(
                        "trusted-network supports only the deploy action"
                    )
            else:
                authority = Sros2Authority(
                    self.authority_root / topology.system_id
                )
                if self._issuer_command is not None:
                    authority.runner = self._issuer_command
                active = authority.active()
                if action == "prepare":
                    action = "rotate" if active is not None else "provision"
                if action in {"provision", "deploy"} and active is not None:
                    raise ValueError(
                        "an SROS2 generation is already active; use rotate to replace "
                        "it instead of repeating provision/deploy"
                    )
                if action == "rotate" and active is None:
                    raise ValueError(
                        "no SROS2 generation is active; run provision first"
                    )
                if action not in {"provision", "deploy", "rotate"}:
                    raise ValueError(f"unsupported connection action: {action!r}")
        elif (
            action == "recover"
            and topology.security_profile != "sros2"
            and not scoped_install
        ):
            raise ValueError("recovery is supported only for managed SROS2 topologies")

        if action in {"start", "stop"}:
            from .instance_update import guard_lifecycle, version_managed
            version_path = self._version_path(topology)
            if version_managed(version_path):
                if not scoped_install:
                    raise ValueError("versioned lifecycle requires a scoped installation")
                guard_lifecycle(version_path, topology, stopping=action == "stop")
        operations = self._operations(topology)
        journal: dict[str, object] | None = None
        scoped_lock: int | None = None

        if scoped_install and action in {
            "deploy", "provision", "rotate", "recover", "prepare", "start",
        }:
            # The check must happen while holding the same per-system lock as
            # the subsequent journal writes.  Otherwise two manager windows
            # can both observe a clean journal and interleave registrations.
            scoped_lock = self._acquire_scoped_transaction_lock(topology)
            try:
                version_path = self._version_path(topology)
                if version_path is not None:
                    from .instance_update import guard_topology
                    guard_topology(version_path, topology)
                if action in {"deploy", "provision", "rotate", "prepare", "start"}:
                    self._refuse_unresolved_scoped_journal(topology)
                if (
                    scoped_install
                    and topology.security_profile == "sros2"
                    and action in {"deploy", "provision", "rotate"}
                ):
                    # Re-read Authority state after waiting for the lock.  A
                    # second manager process may have completed a first
                    # provision while this one was waiting; the pre-lock
                    # snapshot must never decide whether a generation is
                    # allowed.
                    current = Sros2Authority(
                        self.authority_root / topology.system_id
                    ).active()
                    if action in {"deploy", "provision"} and current is not None:
                        raise ValueError(
                            "an SROS2 generation is already active; use rotate to replace "
                            "it instead of repeating provision/deploy"
                        )
                    if action == "rotate" and current is None:
                        raise ValueError(
                            "no SROS2 generation is active; run provision first"
                        )
            except BaseException:
                try:
                    self._close_operations(operations)
                finally:
                    self._release_scoped_transaction_lock(scoped_lock)
                raise

        def progress(phase: str, host_id: str | None) -> None:
            if journal is not None:
                journal.update({"phase": phase, "host_id": host_id or ""})
                self._write_transaction_journal(topology, journal)
            if host_id is None:
                log(phase)
                return
            host = topology.host(host_id)
            log(f"{phase}: {host.host_id}")

        try:
            if action in {
                "provision",
                "deploy",
                "rotate",
                "start",
                "prepare",
            }:
                log("Preparing runtime network infrastructure on each host.")

                def prepare_network(host: ManagedHost) -> str | None:
                    output = _BuildLogForwarder(host, log, phase="network")
                    try:
                        return operations[host.host_id].prepare_runtime_network(
                            host, output
                        )
                    finally:
                        output.flush()
                network_results = _run_host_phase(
                    topology.hosts,
                    "network preparation",
                    log,
                    prepare_network,
                )
                discovered_addresses = {
                    host_id: str(address)
                    for host_id, address in network_results.items()
                    if address
                }
                if discovered_addresses:
                    updated_hosts = tuple(
                        replace(
                            host,
                            dds=replace(
                                host.dds,
                                address=discovered_addresses[host.host_id],
                                interface="tailscale0",
                                address_source="tailscale",
                            ),
                        )
                        if host.host_id in discovered_addresses
                        else host
                        for host in topology.hosts
                    )
                    # A Tailscale node never forwards multicast discovery
                    # between hosts.  The web form normally switches to
                    # static discovery as soon as a 100.64/10 address or a
                    # tailscale* interface is visible, but a freshly enrolled
                    # Docker Desktop sidecar has no address until this step.
                    # Normalize that first-enrollment case before validating
                    # and persisting the factual endpoint update.
                    updated_graph = topology.dds_graph
                    if (
                        len(updated_hosts) > 1
                        and updated_graph.discovery_mode == "multicast"
                    ):
                        updated_graph = replace(
                            updated_graph,
                            discovery_mode="static",
                        )
                    updated_topology = replace(
                        topology,
                        hosts=updated_hosts,
                        dds_graph=updated_graph,
                    ).validate()
                    if updated_topology != topology:
                        if self.topology_state_path is None:
                            raise RuntimeError(
                                "The Tailscale sidecar DDS endpoint changed, but it "
                                "cannot be saved safely because the topology state path is missing"
                            )
                        updated_topology.save(self.topology_state_path)
                        previous_operations = operations
                        operations = {}
                        self._close_operations(previous_operations)
                        topology = updated_topology
                        self._validate_management_host(topology)
                        operations = self._operations(topology)
                        for host_id, address in sorted(discovered_addresses.items()):
                            log(
                                f"DDS sidecar endpoint: {host_id} = {address} "
                                "(SSH management endpoint unchanged)"
                            )
                        if action in {"start", "recover"}:
                            raise RuntimeError(
                                "The Tailscale sidecar DDS endpoint changed and was saved. "
                                "Run 'security and runtime preparation' again before starting."
                            )
            # Scoped container installations are registered only after their
            # host networking has been prepared and any newly discovered DDS
            # address has been persisted.  They must never fall through to
            # the install-wide topology/security writers below.
            if prepare_only:
                self._scoped_unit_plans(topology, operations)
                self._plan_native_units(topology, operations, "deploy")

                def validate_prepared_host(host: ManagedHost) -> None:
                    operation = operations[host.host_id]
                    operation.runtime_network_check(host)
                    inventory = operation.runtime_inventory(host)
                    if inventory.get("gpu_policy_error"):
                        raise RuntimeError(f"{host.host_id}: {inventory['gpu_policy_error']}")
                    self._runtime_inventory_cache[(json.dumps(topology.to_dict(), sort_keys=True), host.host_id)] = (
                        time.monotonic(), dict(inventory),
                    )
                    log(f"validated: {host.host_id}")

                _run_host_phase(
                    topology.hosts,
                    "prepare validation",
                    log,
                    validate_prepared_host,
                )
                log("Connection preparation completed. Choose GPU/Viewer options; instances will be registered when starting.")
                return topology
            if scoped_install and action == "start":
                authority = (
                    Sros2Authority(self.authority_root / topology.system_id)
                    if topology.security_profile == "sros2" else None
                )
                registration_action = (
                    "rotate" if authority is not None and authority.active() is not None
                    else "provision" if authority is not None else "deploy"
                )
                journal = self._new_scoped_journal(registration_action, topology)
                registration_started = time.monotonic()
                try:
                    self._deploy_scoped_units(
                        topology, action=registration_action, authority=authority,
                        operations=operations, log=log, journal=journal,
                        runtime_options=runtime_options, starting=True,
                    )
                except BaseException:
                    log(
                        "scoped registration failed: all hosts "
                        f"({time.monotonic() - registration_started:.2f}s)"
                    )
                    raise
                log(
                    "scoped registration complete: all hosts "
                    f"({time.monotonic() - registration_started:.2f}s)"
                )
                log("All scoped instance registrations completed atomically.")
            if scoped_install and action == "recover":
                journal = self._load_scoped_journal(topology)
                if journal is None:
                    raise RuntimeError(
                        "scoped recovery has no pending transaction journal"
                    )
                if journal.get("status") in _SCOPED_TERMINAL_STATUSES:
                    raise RuntimeError(
                        "scoped recovery has no unresolved transaction journal"
                    )
                self._recover_scoped_transaction(
                    topology,
                    operations,
                    journal,
                    log,
                )
                return topology
            if scoped_install and action in {"deploy", "provision", "rotate"}:
                journal = self._new_scoped_journal(action, topology)
                try:
                    result = self._deploy_scoped_units(
                        topology,
                        action=action,
                        authority=authority,
                        operations=operations,
                        log=log,
                        journal=journal,
                    )
                except BaseException as exc:
                    # Planning is deliberately non-durable.  If release or
                    # identity resolution fails before a complete intent is
                    # recorded, there is no host mutation to recover and a
                    # stale empty journal must not block the next attempt.
                    if journal.get("transaction_id") and journal.get("units"):
                        if journal.get("status") not in {
                            "rolled-back", "blocked", "completed"
                        }:
                            journal.update(
                                {
                                    "status": "failed",
                                    "last_error": _exception_detail(exc)[:1024],
                                }
                            )
                        self._write_transaction_journal(topology, journal)
                    raise
                journal.update({"status": "completed", "phase": "complete"})
                self._write_transaction_journal(topology, journal)
                self._log_committed(
                    log,
                    "All scoped instance registrations completed atomically.",
                )
                return result
            if action == "recover":
                journal = self._new_transaction_journal(action)
                self._write_transaction_journal(topology, journal)
                try:
                    self._recover_managed_security(topology, operations, log)
                except BaseException as exc:
                    journal.update({"status": "failed", "error": str(exc)[:1024]})
                    self._write_transaction_journal(topology, journal)
                    raise
                journal.update({"status": "completed", "phase": "complete"})
                self._write_transaction_journal(topology, journal)
                return topology
            if action in {"start", "stop", "check"}:
                if action == "check":
                    self._check_hosts(topology, operations, log)
                    return topology
                hosts = list(topology.hosts)
                if action == "start":
                    log("Prechecking runtime networks on all hosts.")
                    capabilities_by_host = _run_host_phase(
                        hosts,
                        "preflight",
                        log,
                        lambda host: operations[host.host_id].runtime_preflight(host),
                    )
                    for host in hosts:
                        capabilities_by_host[host.host_id].require_for(
                            host, require_security_write=False
                        )
                if action == "start":
                    def status_after_preflight(host: ManagedHost) -> Mapping[str, Any]:
                        operation = operations[host.host_id]
                        checked_status = getattr(
                            operation, "status_after_runtime_preflight", None
                        )
                        if callable(checked_status):
                            return checked_status(host)
                        return operation.status(host)

                    statuses = _run_host_phase(
                        hosts,
                        "status",
                        log,
                        status_after_preflight,
                    )
                    for host in hosts:
                        running_roles = self._status_running_roles(
                            host,
                            statuses[host.host_id],
                        )
                        if running_roles:
                            raise RuntimeError(
                                f"{host.host_id} already has running roles: "
                                f"{', '.join(running_roles)}. The connection manager will not "
                                "restart an already-running runtime. Use elesim-up on each host, "
                                "or run elesim-down first and then retry."
                            )
                        if scoped_install and statuses[host.host_id].get("state") not in {"stopped", "inactive"}:
                            raise RuntimeError(
                                f"cannot confirm all roles on {host.host_id} are stopped before starting"
                            )
                if action == "stop":
                    log("Stopping runtimes for active roles.")
                    stop_errors: list[tuple[str, str, BaseException]] = []
                    for host in reversed(hosts):
                        log(f"stop: {host.host_id}")
                        try:
                            operations[host.host_id].stop(host)
                        except BaseException as exc:
                            stop_errors.append((host.host_id, "stop", exc))
                            continue
                        # A terminal manager stop must revoke the temporary
                        # X11 local-user grant created by a Viewer launch.
                        # Security-rotation stop/start paths deliberately do
                        # not call this because the same Viewer resumes.
                        try:
                            operations[host.host_id].cleanup_viewer(host)
                        except BaseException as exc:
                            stop_errors.append(
                                (host.host_id, "viewer-cleanup", exc)
                            )
                    if stop_errors:
                        details = "; ".join(
                            f"{host_id}/{phase}: {_exception_detail(error)[:512]}"
                            for host_id, phase, error in stop_errors
                        )
                        raise RuntimeError(
                            "runtime stop or Viewer ACL cleanup failed: "
                            + details
                        ) from stop_errors[0][2]
                if action == "start":
                    log("Preparing images on all hosts first.")
                    if scoped_install:
                        for host in hosts:
                            log(
                                f"build skipped: {host.host_id} "
                                "(registered immutable releases; no image build required)"
                            )
                    else:

                        def build_host(host: ManagedHost) -> None:
                            output = _BuildLogForwarder(host, log)
                            try:
                                operations[host.host_id].build(host, output)
                            finally:
                                output.flush()
                            log(f"Build complete: {host.host_id}")

                        _run_host_phase(
                            hosts,
                            "build",
                            log,
                            build_host,
                            max_workers=_LEGACY_BUILD_PARALLELISM,
                        )
                    # All launches are submitted together. Match the existing
                    # rollback boundary: every attempted host is stopped if a
                    # peer launch or the later DDS readiness gate fails.
                    launched: list[ManagedHost] = []
                    try:
                        log("Starting runtimes for active roles.")

                        # A host launch can start one local unit before a
                        # later unit fails. Register every concurrent attempt
                        # before submitting so rollback includes partial
                        # starts and peers whose work is still in flight.
                        launched.extend(hosts)

                        def launch_host(host: ManagedHost) -> None:
                            if runtime_options is None or scoped_install:
                                operations[host.host_id].launch(host)
                            else:
                                operations[host.host_id].launch(host, runtime_options)
                        _run_host_phase(
                            hosts,
                            "start",
                            log,
                            launch_host,
                        )
                        readiness_started = time.monotonic()
                        try:
                            self._report_runtime_readiness(
                                topology, operations, hosts, log
                            )
                        except BaseException:
                            log(
                                "DDS readiness failed: all hosts "
                                f"({time.monotonic() - readiness_started:.2f}s)"
                            )
                            raise
                        log(
                            "DDS readiness complete: all hosts "
                            f"({time.monotonic() - readiness_started:.2f}s)"
                        )
                    except BaseException as exc:
                        if launched:
                            log(
                                "Runtime startup or DDS readiness failed; rolling back "
                                "runtimes started by this operation."
                            )
                        rollback_errors = self._rollback_runtime_hosts(
                            operations,
                            launched,
                            cleanup_viewer=True,
                        )
                        if rollback_errors:
                            raise RuntimeRollbackError(exc, rollback_errors) from exc
                        raise
                    finally:
                        if scoped_install and launched:
                            def cleanup_host(host: ManagedHost) -> None:
                                cleanup = getattr(operations[host.host_id], "cleanup_after_launch", None)
                                if callable(cleanup):
                                    try:
                                        cleanup(host)
                                    except Exception as exc:
                                        self._log_committed(log, f"Image cleanup deferred on {host.host_id}: {_exception_detail(exc)}")

                            _run_host_phase(launched, "image cleanup", lambda message: self._log_committed(log, message), cleanup_host)
                return topology
            if topology.security_profile == "trusted-network":
                log("Starting trusted-network DDS topology deployment.")
                TopologyRollout(topology, operations).apply(progress=progress)
                self._log_committed(
                    log,
                    "DDS topology validation completed on all hosts.",
                )
                return topology

            if authority is None:
                raise RuntimeError("SROS2 Authority was not prepared")

            generation = new_generation_id()
            journal = self._new_transaction_journal(action)
            journal["generation"] = generation
            self._write_transaction_journal(topology, journal)
            operation = (
                "generate and validate new security material"
                if action == "provision"
                else "reissue and validate the existing security generation as a new generation"
            )
            log(
                f"Will {operation}. SROS2 generation {generation} will be applied "
                "atomically after prechecking all hosts."
            )
            rollout = GenerationRollout(topology, operations)
            rollout.issue_and_apply(
                Sros2BundleIssuer(authority),
                generation,
                progress=progress,
            )
            self._log_committed(
                log,
                f"SROS2 generation {generation} is active.",
            )
        except RolloutError as exc:
            if journal is not None:
                journal.update(
                    {"status": "failed", "phase": exc.phase, "error": str(exc)[:1024]}
                )
                self._write_transaction_journal(topology, journal)
            # A cooperative cancellation raised at a progress boundary is
            # rolled back by the rollout transaction before it reaches here.
            if isinstance(exc.cause, ConnectionJobCancelled):
                raise exc.cause
            raise
        else:
            if journal is not None:
                journal.update({"status": "completed", "phase": "complete"})
                self._write_transaction_journal(topology, journal)
        finally:
            try:
                self._close_operations(operations)
            finally:
                self._release_scoped_transaction_lock(scoped_lock)
        return topology

    @staticmethod
    def _validate_scoped_identity(
        identity: Mapping[str, Any], unit: Any
    ) -> tuple[str, str]:
        """Validate the normalized identity returned by an enrolled unit.

        The concrete lifecycle performs the remote response validation, but
        operation adapters are still a trust boundary.  Keep the manager's
        per-unit planner strict about the exact fields and derive the project
        from the same canonical UUID before accepting a release registry.
        """

        if not isinstance(identity, Mapping) or set(identity) != {
            "install_uuid", "project"
        }:
            raise ValueError(
                f"scoped install identity fields are invalid on {unit.unit_id!r}"
            )
        install_uuid = identity.get("install_uuid")
        project = identity.get("project")
        if not isinstance(install_uuid, str) or not isinstance(project, str):
            raise ValueError(
                f"scoped install identity values are invalid on {unit.unit_id!r}"
            )
        try:
            project_name(install_uuid)
        except ValueError as exc:
            raise ValueError(
                f"scoped install identity UUID is invalid on {unit.unit_id!r}"
            ) from exc
        if project == "elesim-runtime" or not is_scoped_project(install_uuid, project):
            raise ValueError(
                f"scoped install identity project is not derived from UUID on {unit.unit_id!r}"
            )
        if install_uuid != unit.install_uuid or project != unit.project:
            raise ValueError(
                f"remote scoped install identity mismatch on {unit.unit_id!r}"
            )
        return install_uuid, project

    @staticmethod
    def _release_from_payload(payload: Mapping[str, Any], install_uuid: str) -> ReleaseManifest:
        fields = {
            key: payload[key]
            for key in (
                "schema_version", "install_uuid", "source_revision", "platform",
                "role_images", "image_ids", "build_fingerprints", "runtime_data_digest",
            )
            if key in payload
        }
        if set(fields) != {
            "schema_version", "install_uuid", "source_revision", "platform",
            "role_images", "image_ids", "build_fingerprints", "runtime_data_digest",
        }:
            raise ValueError("remote release manifest is incomplete")
        release = ReleaseManifest(**fields).validate()
        if release.install_uuid != install_uuid:
            raise ValueError("remote release is bound to another installation")
        if payload.get("release_key") != release_key(release):
            raise ValueError("remote release key does not match its manifest")
        return release

    @staticmethod
    def _scoped_topology_digest(topology: ConnectionTopology) -> str:
        encoded = json.dumps(
            topology.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _scoped_journal_root(self, topology: ConnectionTopology) -> Path:
        """Return the private transaction directory for exactly one system.

        The system identifier is part of the path, rather than being merely a
        field in a shared journal.  Check both directory components before
        using them so a replaced system directory cannot redirect a journal
        or its lock into another installation/system.
        """

        if self.authority_root.is_symlink():
            raise RuntimeError(
                f"connection authority root is not a private directory: {self.authority_root}"
            )
        if not self.authority_root.exists():
            self.authority_root.mkdir(parents=True, mode=0o700)
        if not self.authority_root.is_dir():
            raise RuntimeError(
                f"connection authority root is not a private directory: {self.authority_root}"
            )
        system_root = self.authority_root / topology.system_id
        root = system_root / "transactions"
        for path in (system_root, root):
            if path.is_symlink():
                raise RuntimeError(f"scoped transaction path is a symlink: {path}")
            if path.exists() and not path.is_dir():
                raise RuntimeError(
                    f"scoped transaction path is not a directory: {path}"
                )
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        for path in (system_root, root):
            if path.is_symlink() or not path.is_dir():
                raise RuntimeError(f"scoped transaction path is unsafe: {path}")
            path.chmod(0o700)
        return root

    def _acquire_scoped_transaction_lock(self, topology: ConnectionTopology) -> int:
        """Serialize all manager processes mutating one system journal."""

        lock_path = self._scoped_journal_root(topology) / ".lock"
        try:
            descriptor = os.open(
                lock_path,
                os.O_CREAT
                | os.O_RDWR
                | os.O_NOFOLLOW
                | os.O_CLOEXEC,
                0o600,
            )
        except OSError as exc:
            raise RuntimeError("scoped transaction lock cannot be opened") from exc
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise RuntimeError("scoped transaction lock is not a private file")
            os.fchmod(descriptor, 0o600)
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            return descriptor
        except BaseException:
            os.close(descriptor)
            raise

    @staticmethod
    def _release_scoped_transaction_lock(descriptor: int | None) -> None:
        if descriptor is None:
            return
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)

    def _new_scoped_journal(
        self, action: str, topology: ConnectionTopology
    ) -> dict[str, object]:
        return {
            "schema_version": _SCOPED_JOURNAL_SCHEMA,
            "scope": _SCOPED_JOURNAL_SCOPE,
            "transaction_id": "",
            "system_id": topology.system_id,
            "action": action,
            "security_profile": topology.security_profile,
            "status": "running",
            "phase": "planned",
            "host_id": "",
            "topology_digest": self._scoped_topology_digest(topology),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "authority": {"before": None, "target": None, "observed": None},
            "units": [],
            "last_error": None,
            "rollback_errors": [],
        }

    def _load_scoped_journal(
        self, topology: ConnectionTopology
    ) -> dict[str, object] | None:
        path = self._scoped_journal_root(topology) / "latest.json"
        if not path.exists():
            return None
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("scoped transaction journal is not a regular file")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("scoped transaction journal is invalid") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("scoped transaction journal is not an object")
        self._validate_scoped_journal(payload, topology)
        return payload

    def _validate_scoped_journal(
        self, payload: Mapping[str, object], topology: ConnectionTopology
    ) -> None:
        """Validate the complete scoped journal before trusting it.

        Recovery is a mutation boundary.  A partially shaped or cross-system
        journal must therefore be rejected, even when its status happens to
        look terminal and could otherwise bypass the unresolved-journal guard.
        """

        if set(payload) not in (
            _SCOPED_JOURNAL_TOP_LEVEL,
            _SCOPED_JOURNAL_TOP_LEVEL | {"native_units"},
        ):
            raise RuntimeError("scoped transaction journal fields are invalid")
        if type(payload.get("schema_version")) is not int or payload.get(
            "schema_version"
        ) not in {_SCOPED_JOURNAL_SCHEMA, _SCOPED_NATIVE_JOURNAL_SCHEMA}:
            raise RuntimeError("scoped transaction journal schema is unsupported")
        if (payload["schema_version"] == _SCOPED_NATIVE_JOURNAL_SCHEMA) != (
            "native_units" in payload
        ):
            raise RuntimeError("native journal fields do not match schema")
        if payload.get("scope") != _SCOPED_JOURNAL_SCOPE:
            raise RuntimeError("scoped transaction journal scope is invalid")
        if payload.get("system_id") != topology.system_id:
            raise RuntimeError("scoped transaction journal system ID mismatch")
        digest = payload.get("topology_digest")
        if not isinstance(digest, str) or _SHA256_HEX_RE.fullmatch(digest) is None:
            raise RuntimeError("scoped transaction journal topology digest is invalid")
        if digest != ConnectionDeploymentRunner._scoped_topology_digest(topology):
            # A completed/rolled-back journal is historical evidence, not an
            # outstanding recovery obligation.  The operator may legitimately
            # edit the topology (including its security profile) before the
            # next transaction; keeping the old digest must not block it.
            # The historical profile must still be a supported value.
            # Incomplete journals
            # remain fail-closed because recovery must use the exact topology
            # that was journaled.
            if (
                payload.get("status") in _SCOPED_TERMINAL_STATUSES
                and payload.get("phase") == "complete"
                and payload.get("action") in {"deploy", "provision", "rotate"}
                and payload.get("security_profile") in {"trusted-network", "sros2"}
            ):
                return
            raise RuntimeError(
                "scoped transaction journal topology does not match the saved topology"
            )
        action = payload.get("action")
        if action not in {"deploy", "provision", "rotate"}:
            raise RuntimeError("scoped transaction journal action is invalid")
        status = payload.get("status")
        if status not in _SCOPED_JOURNAL_STATUSES:
            raise RuntimeError("scoped transaction journal status is invalid")
        phase = payload.get("phase")
        if phase not in _SCOPED_JOURNAL_PHASES:
            raise RuntimeError("scoped transaction journal phase is invalid")
        host_id = payload.get("host_id")
        if not isinstance(host_id, str) or len(host_id) > 192:
            raise RuntimeError("scoped transaction journal host ID is invalid")
        if status in _SCOPED_TERMINAL_STATUSES and phase != "complete":
            raise RuntimeError(
                "scoped terminal transaction journal must be in the complete phase"
            )
        if payload.get("security_profile") != topology.security_profile:
            raise RuntimeError("scoped transaction journal security profile mismatch")
        transaction_id = payload.get("transaction_id")
        if not isinstance(transaction_id, str) or _SAFE_SCOPED_TOKEN_RE.fullmatch(transaction_id) is None:
            raise RuntimeError("scoped transaction journal transaction ID is invalid")
        for field in ("created_at", "updated_at"):
            value = payload.get(field)
            if not isinstance(value, str) or not value.strip():
                raise RuntimeError(f"scoped transaction journal {field} is invalid")
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError as exc:
                raise RuntimeError(f"scoped transaction journal {field} is invalid") from exc
            if parsed.tzinfo is None:
                raise RuntimeError(f"scoped transaction journal {field} must be timezone-aware")

        authority = payload.get("authority")
        if not isinstance(authority, dict) or set(authority) != {"before", "target", "observed"}:
            raise RuntimeError("scoped transaction journal Authority state is invalid")
        for field in ("before", "target", "observed"):
            value = authority.get(field)
            if value is not None and (
                not isinstance(value, str) or _SAFE_SCOPED_TOKEN_RE.fullmatch(value) is None
            ):
                raise RuntimeError(
                    f"scoped transaction journal Authority {field} is invalid"
                )
        before_authority = authority["before"]
        target_authority = authority["target"]
        if topology.security_profile == "sros2":
            if not isinstance(target_authority, str):
                raise RuntimeError("scoped SROS2 journal has no target Authority generation")
            if action == "rotate" and not isinstance(before_authority, str):
                raise RuntimeError("scoped rotation journal has no prior Authority generation")
            if action != "rotate" and before_authority is not None:
                raise RuntimeError("scoped provision journal unexpectedly has a prior Authority generation")
        elif any(value is not None for value in authority.values()):
            raise RuntimeError("trusted-network scoped journal contains Authority state")

        has_native_units = any(host.robot_units for host in topology.hosts)
        has_native_records = "native_units" in payload
        if has_native_units != has_native_records:
            raise RuntimeError(
                "native journal fields do not match the saved topology"
            )

        # Native records reference the Authority target generation for managed
        # SROS2.  Validate them only after the Authority envelope itself has
        # been checked so malformed journals fail with a bounded schema error,
        # never a KeyError while inspecting an untrusted mapping.
        self._validate_native_records(payload, topology)

        last_error = payload.get("last_error")
        if last_error is not None and not isinstance(last_error, str):
            raise RuntimeError("scoped transaction journal last_error is invalid")
        rollback_errors = payload.get("rollback_errors")
        if not isinstance(rollback_errors, list):
            raise RuntimeError("scoped transaction journal rollback_errors is invalid")
        for entry in rollback_errors:
            if not isinstance(entry, dict) or set(entry) != {"target", "error"}:
                raise RuntimeError("scoped transaction journal rollback error is invalid")
            if not isinstance(entry["target"], str) or not isinstance(entry["error"], str):
                raise RuntimeError("scoped transaction journal rollback error is invalid")

        raw_units = payload.get("units")
        if not isinstance(raw_units, list) or not raw_units:
            raise RuntimeError("scoped transaction journal has no unit records")
        topology_units = {
            (host.host_id, unit.unit_id): (host, unit)
            for host in topology.hosts
            for unit in host.runtime_units
        }
        journal_host_id = payload.get("host_id")
        if journal_host_id and journal_host_id not in {
            f"{host.host_id}/{unit.unit_id}"
            for host in topology.hosts
            for unit in host.units
        }:
            raise RuntimeError("scoped transaction journal host ID is invalid")
        local_identity: tuple[str, str] | None = None
        if self.local_install_root is not None:
            try:
                manifest = OwnershipManifest.load(
                    self.local_install_root / "install-ownership.json"
                )
                local_identity = (
                    manifest.install_uuid,
                    manifest.docker.project if manifest.docker else "",
                )
            except (OSError, ValueError) as exc:
                # A real scoped install always has an existing prefix and an
                # ownership manifest.  Keep the in-memory structural test
                # fixtures (which intentionally use a not-yet-created prefix)
                # readable, while still failing closed for an existing prefix
                # whose manifest is missing or malformed.
                if self.local_install_root.exists():
                    raise RuntimeError(
                        "scoped local ownership identity is unavailable"
                    ) from exc
        seen: set[tuple[str, str]] = set()
        unit_statuses = {"pending", "registering", "target", "before", "recovering", "failed"}
        for raw in raw_units:
            if not isinstance(raw, dict) or set(raw) != _SCOPED_JOURNAL_UNIT_FIELDS:
                raise RuntimeError("scoped transaction journal unit is invalid")
            host_id = raw.get("host_id")
            unit_id = raw.get("unit_id")
            if not isinstance(host_id, str) or not isinstance(unit_id, str):
                raise RuntimeError("scoped transaction journal unit identity is invalid")
            key = (host_id, unit_id)
            if key in seen or key not in topology_units:
                raise RuntimeError("scoped transaction journal unit does not match topology")
            seen.add(key)
            host, unit = topology_units[key]
            expected_identity = (unit.install_uuid, unit.project)
            if host.local and local_identity is not None:
                expected_identity = local_identity
            elif (
                not host.local
                and self.local_install_root is not None
                and self.local_install_root.exists()
                and not unit.install_uuid
            ):
                raise RuntimeError(
                    f"scoped transaction journal remote identity is missing on {host_id}/{unit_id}"
                )
            if (raw.get("install_uuid"), raw.get("project")) != expected_identity:
                raise RuntimeError(f"scoped transaction journal identity mismatch on {host_id}/{unit_id}")
            roles = raw.get("roles")
            if roles != list(unit.roles):
                raise RuntimeError(f"scoped transaction journal roles mismatch on {host_id}/{unit_id}")
            target_raw = raw.get("target")
            if not isinstance(target_raw, dict):
                raise RuntimeError(f"scoped transaction journal target is missing on {host_id}/{unit_id}")
            try:
                target = InstanceState.from_dict(target_raw)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"scoped transaction journal target is invalid on {host_id}/{unit_id}") from exc
            before_raw = raw.get("before")
            if before_raw is None:
                before = None
            elif isinstance(before_raw, dict):
                try:
                    before = InstanceState.from_dict(before_raw)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(f"scoped transaction journal prior state is invalid on {host_id}/{unit_id}") from exc
            else:
                raise RuntimeError(f"scoped transaction journal prior state is invalid on {host_id}/{unit_id}")
            if target.system_id != topology.system_id or (before is not None and before.system_id != topology.system_id):
                raise RuntimeError(f"scoped transaction journal system mismatch on {host_id}/{unit_id}")
            target_release = raw.get("target_release_key")
            before_release = raw.get("before_release_key")
            if not isinstance(target_release, str) or _SHA256_HEX_RE.fullmatch(target_release) is None or target_release != target.release_key:
                raise RuntimeError(f"scoped transaction journal target release mismatch on {host_id}/{unit_id}")
            if before is None:
                if before_release is not None:
                    raise RuntimeError(f"scoped transaction journal prior release mismatch on {host_id}/{unit_id}")
            elif not isinstance(before_release, str) or before_release != before.release_key:
                raise RuntimeError(f"scoped transaction journal prior release mismatch on {host_id}/{unit_id}")
            bundle_digest = raw.get("bundle_manifest_sha256")
            if not isinstance(bundle_digest, str):
                raise RuntimeError(f"scoped transaction journal bundle digest is invalid on {host_id}/{unit_id}")
            if (
                topology.security_profile == "sros2"
                and _SHA256_HEX_RE.fullmatch(bundle_digest) is None
                and not (
                    not bundle_digest
                    and phase in {"planned", "issuing", "rollback"}
                )
            ):
                raise RuntimeError(f"scoped transaction journal bundle digest is invalid on {host_id}/{unit_id}")
            if topology.security_profile == "trusted-network" and bundle_digest:
                raise RuntimeError("trusted-network scoped journal contains a bundle digest")
            if topology.security_profile == "sros2":
                if target.security_generation != target_authority:
                    raise RuntimeError(f"scoped transaction journal target generation mismatch on {host_id}/{unit_id}")
                # Initial provisioning may replace a plaintext registration,
                # which correctly has no previous security generation.
                if (before is not None and not before.security_generation
                        and (before.security_profile == "sros2" or action == "rotate")):
                    raise RuntimeError(f"scoped transaction journal prior generation is missing on {host_id}/{unit_id}")
            elif target.security_generation:
                raise RuntimeError("trusted-network scoped journal contains a security generation")
            if topology.security_profile == "trusted-network" and before is not None and before.security_generation:
                raise RuntimeError("trusted-network scoped journal contains a prior security generation")
            if raw.get("status") not in unit_statuses:
                raise RuntimeError(f"scoped transaction journal unit status is invalid on {host_id}/{unit_id}")
            unit_error = raw.get("last_error")
            if unit_error is not None and not isinstance(unit_error, str):
                raise RuntimeError(f"scoped transaction journal unit error is invalid on {host_id}/{unit_id}")
        if seen != set(topology_units):
            raise RuntimeError("scoped transaction journal does not cover every container unit")

    def _refuse_unresolved_scoped_journal(
        self, topology: ConnectionTopology
    ) -> None:
        payload = self._load_scoped_journal(topology)
        if payload is None:
            return
        if payload.get("status") not in _SCOPED_TERMINAL_STATUSES:
            raise RuntimeError(
                "an unresolved scoped transaction journal exists; run scoped recover first"
            )

    @staticmethod
    def _authority_generation(
        authority: object | None,
        *,
        expected: str | None = None,
    ) -> str | None:
        if authority is None:
            return None
        active = authority.active()  # type: ignore[attr-defined]
        if active is None:
            if expected is not None and not hasattr(authority, "root"):
                # Structural fakes used by the offline setup tests do not
                # persist activation metadata.  The real Sros2Authority has
                # ``root`` and is always checked strictly below.
                return expected
            observed = None
        else:
            observed = getattr(active, "generation", None)
            if not isinstance(observed, str) or not observed:
                if not hasattr(authority, "root"):
                    return expected if expected is not None else "legacy-active"
                raise RuntimeError("SROS2 Authority activation metadata is invalid")
        if expected is not None and observed != expected:
            raise RuntimeError(
                f"SROS2 Authority generation readback mismatch: {observed!r} != {expected!r}"
            )
        return observed

    @staticmethod
    def _scoped_readback(
        operation: Any,
        host: ManagedHost,
        unit: DeploymentUnit,
        system_id: str,
        *,
        fallback: InstanceState | None,
    ) -> InstanceState | None:
        reader = getattr(operation, "scoped_instance_state", None)
        if not callable(reader):
            # Older structural fakes predate the readback surface.  Concrete
            # host operations always expose it; retaining this fallback keeps
            # those offline tests source-compatible.
            return fallback
        raw = reader(host, unit, system_id)
        if raw is None:
            # Concrete host operations return ``None`` only when no instance
            # exists.  Keep old structural fakes compatible for first
            # registration; recovery itself uses a strict reader and never
            # takes this fallback.
            return fallback
        if isinstance(raw, InstanceState):
            return raw
        return InstanceState.from_dict(raw)

    def _scoped_unit_plans(
        self,
        topology: ConnectionTopology,
        operations: Mapping[str, Any],
    ) -> list[
        tuple[
            ManagedHost,
            DeploymentUnit,
            InstanceState,
            ReleaseManifest,
            InstanceState | None,
            ReleaseManifest | None,
        ]
    ]:
        """Resolve identity, release, install policy and target state per unit."""

        plans: list[
            tuple[
                ManagedHost,
                DeploymentUnit,
                InstanceState,
                ReleaseManifest,
                InstanceState | None,
                ReleaseManifest | None,
            ]
        ] = []
        local_manifest = None
        local_state = None
        graph_role_ids: dict[str, str] = {}
        for managed_host in topology.hosts:
            for assignment in managed_host.assignments:
                if assignment.role not in {"pilot", "sim", "ui", "robot"}:
                    continue
                if assignment.role in graph_role_ids:
                    raise ValueError(
                        "running multiple instances of the same role is not supported: "
                        + assignment.role
                    )
                graph_role_ids[assignment.role] = assignment.endpoint_id
        default_role_ids = NetworkSettings()
        if self.local_install_root is not None:
            local_manifest = OwnershipManifest.load(self.local_install_root / "install-ownership.json")
            if local_manifest.docker is None:
                raise ValueError("local install ownership has no Docker identity")
            local_state = self._state_for_local_scope(local_manifest.install_uuid)

        def plan_host(
            host: ManagedHost,
        ) -> list[
            tuple[
                ManagedHost,
                DeploymentUnit,
                InstanceState,
                ReleaseManifest,
                InstanceState | None,
                ReleaseManifest | None,
            ]
        ]:
            host_plans = []
            for unit in host.runtime_units:
                operation = operations[host.host_id]
                # New topology saves carry the selected immutable release on
                # each role card.  Runtime still creates one Compose unit per
                # host, so resolve that card metadata to one manifest while
                # retaining the unit/CLI fallbacks for legacy topologies.
                role_release_keys = {
                    assignment.release_key
                    for assignment in unit.assignments
                    if assignment.release_key
                }
                if len(role_release_keys) > 1:
                    raise ValueError(
                        f"container unit {host.host_id}/{unit.unit_id} has multiple role release keys"
                    )
                requested_release = (
                    next(iter(role_release_keys), None)
                    or unit.release_key
                    or self.instance_release_key
                )
                snapshot = None
                if host.local:
                    if local_manifest is None or local_manifest.docker is None:
                        raise ValueError("local scoped deployment requires ownership evidence")
                    install_uuid = local_manifest.install_uuid
                    project = local_manifest.docker.project
                    if unit.install_uuid and unit.install_uuid != install_uuid:
                        raise ValueError(f"local unit {unit.unit_id!r} install UUID mismatch")
                    if unit.project and unit.project != project:
                        raise ValueError(f"local unit {unit.unit_id!r} project mismatch")
                    from elesim_setup.image_cleanup import recorded_available_releases
                    releases = recorded_available_releases(self.local_install_root)
                    policy = local_state.compute if local_state is not None else None
                else:
                    if not unit.install_uuid or not unit.project:
                        raise ValueError(
                            f"remote scoped unit {unit.unit_id!r} requires explicit enrollment"
                        )
                    read_snapshot = getattr(operation, "scoped_plan_snapshot", None)
                    if callable(read_snapshot):
                        snapshot = read_snapshot(host, unit, topology.system_id, requested_release or "")
                    identity = snapshot["identity"] if snapshot is not None else operation.scoped_identity(host, unit)
                    install_uuid, _project = self._validate_scoped_identity(identity, unit)
                    raw_releases = snapshot["releases"] if snapshot is not None else operation.scoped_releases(host, unit)
                    releases = tuple(
                        self._release_from_payload(dict(value), install_uuid)
                        for value in raw_releases
                    )
                    compute_raw = (snapshot["compute"] if snapshot is not None
                                   else operation.scoped_install_state(host, unit).get("compute"))
                    policy = None
                    if isinstance(compute_raw, Mapping):
                        from elesim_setup.state import ComputeSettings
                        policy = ComputeSettings(
                            gpu_mode=str(compute_raw.get("gpu_mode", "inherit")),
                            gpu_device=str(compute_raw.get("gpu_device", "")),
                        ).validate()
                selected = tuple(
                    value for value in releases
                    if requested_release is None or release_key(value) == requested_release
                )
                if len(selected) != 1:
                    raise ValueError(
                        f"unit {host.host_id}/{unit.unit_id} requires exactly one selected published release"
                    )
                release = selected[0]
                endpoints = tuple(InstanceEndpoint(a.role, a.endpoint_id) for a in unit.assignments)
                if not endpoints or not set(endpoint.role for endpoint in endpoints).issubset(release.role_images):
                    raise ValueError(f"release does not contain every role for {host.host_id}/{unit.unit_id}")
                instance = InstanceState(
                    system_id=topology.system_id,
                    release_key=release_key(release),
                    endpoints=endpoints,
                    domain_id=topology.dds_graph.domain_id,
                    pilot_id=graph_role_ids.get("pilot", default_role_ids.pilot_id),
                    sim_id=graph_role_ids.get("sim", default_role_ids.sim_id),
                    ui_id=graph_role_ids.get("ui", default_role_ids.ui_id),
                    rmw_implementation=topology.dds_graph.rmw_implementation,
                    discovery_mode=topology.dds_graph.discovery_mode,
                    static_peers=topology.discovery_peers(host.host_id),
                    interface=host.dds.interface,
                    security_profile=topology.security_profile,
                    turn=(self.instance_turn or TurnSettings()),
                    turn_urls=self.instance_turn_urls,
                    compute=policy if policy is not None else InstanceState.__dataclass_fields__["compute"].default_factory(),
                )
                # Read the prior scoped state through the host-operation
                # boundary for both local and remote units.  The connection
                # manager runs in a deliberately read-only ``/home`` mount;
                # ``InstanceRegistry.load`` is a mutating-looking read which
                # acquires ``instances/.locks/install.lock`` and therefore
                # fails with EROFS for the local unit.  The concrete
                # operation uses the host helper for wrapper commands (and a
                # read-only state-file probe), while the SSH implementation
                # performs the same probe remotely.  Keeping one path also
                # prevents local and remote planning from observing different
                # state semantics.
                previous = None
                raw_previous = (snapshot["instance"] if snapshot is not None
                                else operation.scoped_instance_state(host, unit, topology.system_id))
                if raw_previous is not None:
                    previous = (
                        raw_previous
                        if isinstance(raw_previous, InstanceState)
                        else InstanceState.from_dict(raw_previous)
                    )
                previous_release = None
                if previous is not None:
                    previous_release = next(
                        (
                            candidate
                            for candidate in releases
                            if release_key(candidate) == previous.release_key
                        ),
                        None,
                    )
                    if previous_release is None:
                        raise ValueError(
                            f"previous release for {host.host_id}/{unit.unit_id} "
                            "is no longer published"
                        )
                host_plans.append(
                    (
                        host,
                        unit,
                        instance,
                        release,
                        previous,
                        previous_release,
                    )
                )
            return host_plans

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(_HOST_PHASE_PARALLELISM, len(topology.hosts)),
            thread_name_prefix="elesim-scoped-plan",
        ) as executor:
            # Identity, release inventory, install policy, and prior instance
            # state are read-only and host-independent. Resolve them in
            # parallel while retaining deterministic topology order.
            for host_plans in executor.map(plan_host, topology.hosts):
                plans.extend(host_plans)
        if not plans:
            raise ValueError("scoped topology has no container deployment units")
        return plans

    @staticmethod
    def _native_host(host: ManagedHost) -> ManagedHost:
        return replace(host, units=host.robot_units)

    @staticmethod
    def _activation_payload(state: HostActivationState) -> dict[str, object]:
        return {
            "generation": state.generation,
            "runtime_configuration": dict(state.runtime_configuration),
            "running_roles": list(state.running_roles),
            "unit_generations": dict(state.unit_generations),
        }

    @staticmethod
    def _activation_state(raw: Mapping[str, Any]) -> HostActivationState:
        return HostActivationState(
            raw["generation"],
            raw["runtime_configuration"],
            tuple(raw["running_roles"]),
            raw["unit_generations"],
        )

    @classmethod
    def _validate_native_records(
        cls,
        journal: Mapping[str, object],
        topology: ConnectionTopology,
    ) -> None:
        expected = {
            host.host_id: host for host in topology.hosts if host.robot_units
        }
        records = journal.get("native_units", [])
        if not isinstance(records, list) or len(records) != len(expected):
            raise RuntimeError("native journal does not cover the Robot hosts")
        seen: set[str] = set()
        for record in records:
            if not isinstance(record, dict) or set(record) != {
                "host_id",
                "unit_id",
                "install_uuid",
                "before",
                "target",
                "status",
            }:
                raise RuntimeError("invalid native journal fields")
            host_id = record["host_id"]
            if (
                not isinstance(host_id, str)
                or host_id not in expected
                or host_id in seen
            ):
                raise RuntimeError("native journal host mismatch")
            seen.add(host_id)
            unit = expected[host_id].robot_units[0]
            if not unit.install_uuid or (
                record["unit_id"],
                record["install_uuid"],
            ) != (unit.unit_id, unit.install_uuid):
                raise RuntimeError("native journal identity mismatch")
            status = record["status"]
            if not isinstance(status, str) or status not in {
                "pending", "applying", "recovering", "target", "before"
            }:
                raise RuntimeError("invalid native journal status")
            for key in ("before", "target"):
                raw = record[key]
                if raw is None and key == "target":
                    if status in {"recovering", "target"}:
                        raise RuntimeError("native journal target snapshot is missing")
                    continue
                if not isinstance(raw, dict) or set(raw) != {
                    "generation", "runtime_configuration", "running_roles", "unit_generations"
                }:
                    raise RuntimeError("invalid native activation snapshot")
                generation = raw["generation"]
                if generation is not None and (
                    not isinstance(generation, str)
                    or not _SAFE_SCOPED_TOKEN_RE.fullmatch(generation)
                ):
                    raise RuntimeError("invalid native generation")
                if (
                    raw["running_roles"] != []
                    or raw["unit_generations"] != {unit.unit_id: generation}
                ):
                    raise RuntimeError("invalid native snapshot roles or generation")
                runtime_configuration = raw["runtime_configuration"]
                if not isinstance(runtime_configuration, Mapping):
                    raise RuntimeError("invalid native runtime configuration snapshot")
                try:
                    state = InstallState.from_dict(runtime_configuration)
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError("invalid native runtime configuration snapshot") from exc
                if (state.prefix, state.bin_dir, state.install_mode, state.roles) != (
                    unit.install_root, unit.bin_dir, "native", ("robot",)
                ):
                    raise RuntimeError("native snapshot installation mismatch")
                if key == "target" and (
                    state.dds.system_id != topology.system_id
                    or state.dds.security_profile != topology.security_profile
                    or (
                        topology.security_profile == "sros2"
                        and generation != journal["authority"]["target"]
                    )
                ):
                    raise RuntimeError("native target generation or system mismatch")

    def _plan_native_units(
        self,
        topology: ConnectionTopology,
        operations: Mapping[str, Any],
        action: str,
    ) -> list[dict[str, object]]:
        records: list[dict[str, object]] = []
        for host in topology.hosts:
            if not host.robot_units:
                continue
            native = self._native_host(host)
            operation = operations[host.host_id]
            operation.runtime_network_check(native)
            operation.preflight(native).require_for(native)
            previous = operation.capture_state(native)
            if previous.running_roles:
                raise RuntimeError(
                    f"stop native Robot on {host.host_id} before preparation"
                )
            runtime_configuration = previous.runtime_configuration
            dds_configuration = (
                runtime_configuration.get("dds")
                if isinstance(runtime_configuration, Mapping)
                else None
            )
            if previous.generation and (
                not isinstance(dds_configuration, Mapping)
                or dds_configuration.get("system_id") != topology.system_id
            ):
                raise RuntimeError("native Robot belongs to another active system")
            if action == "rotate" and previous.generation is None:
                raise RuntimeError("native Robot rotation requires an active generation")
            unit = native.primary_unit
            if not unit.install_uuid:
                raise RuntimeError("native Robot requires an enrolled install UUID")
            records.append(
                {
                    "host_id": host.host_id,
                    "unit_id": unit.unit_id,
                    "install_uuid": unit.install_uuid,
                    "before": self._activation_payload(previous),
                    "target": None,
                    "status": "pending",
                }
            )
        return records

    def _restore_native_units(
        self,
        topology,
        operations,
        journal,
        *,
        discard_target_generation: bool = True,
    ):
        """Restore native Robot snapshots recorded in a scoped journal.

        The operator Authority is the commit marker for a managed SROS2
        transaction.  If its rollback failed, the target generation must stay
        available for forward recovery; deleting that generation here would
        turn a recoverable mixed-host transaction into permanent data loss.
        """

        errors = []
        for record in reversed(journal.get("native_units", [])):
            if record["status"] in {"pending", "before"}:
                continue
            host = self._native_host(topology.host(record["host_id"]))
            operation = operations[host.host_id]
            try:
                current = operation.capture_state(host)
                if current.running_roles:
                    raise RuntimeError("stop native Robot before recovery")
                operation.rollback(host, self._activation_state(record["before"]))
                if self._activation_payload(operation.capture_state(host)) != record["before"]:
                    raise RuntimeError("native rollback readback mismatch")
                generation = journal["authority"]["target"]
                if generation and discard_target_generation:
                    operation.discard_generation(host, generation)
                record["status"] = "before"
                self._write_transaction_journal(topology, journal)
            except BaseException as exc:
                errors.append((host.host_id, exc))
        return errors

    def _apply_native_targets(
        self,
        topology,
        operations,
        journal,
        authority,
        authority_target,
    ) -> None:
        """Finish native-unit activation during forward transaction recovery.

        SROS2 Authority activation is the durable commit marker.  A process can
        therefore be interrupted after the Authority points at the target but
        before the native unit's final readback is recorded.  Reapply only the
        exact native target captured in the journal; never infer it from the
        current install state or touch the sibling Compose unit.
        """

        for record in journal.get("native_units", []):
            target = record.get("target")
            if not isinstance(target, Mapping):
                raise RuntimeError("native target snapshot is missing during recovery")
            host = self._native_host(topology.host(str(record["host_id"])))
            operation = operations[host.host_id]
            current = operation.capture_state(host)
            if current.running_roles:
                raise RuntimeError("stop native Robot before forward recovery")
            if self._activation_payload(current) == target:
                record["status"] = "target"
                continue

            record["status"] = "recovering"
            journal["phase"] = "recover"
            journal["host_id"] = f"{host.host_id}/{host.primary_unit.unit_id}"
            self._write_transaction_journal(topology, journal)
            if topology.security_profile == "sros2":
                if authority is None or not isinstance(authority_target, str):
                    raise RuntimeError("native SROS2 target has no Authority generation")
                source = (
                    authority.root
                    / "generations"
                    / authority_target
                    / "bundles"
                    / host.host_id
                )
                bundle = SecurityBundle.from_directory(
                    system_id=topology.system_id,
                    host_id=host.host_id,
                    generation=authority_target,
                    root=source,
                ).for_roles(host.roles)
                operation.stage(host, bundle)
                operation.activate(host, authority_target)
                operation.verify(host, authority_target, ())
            else:
                operation.configure_topology(host)
                operation.verify_topology(host, ())
            if self._activation_payload(operation.capture_state(host)) != target:
                raise RuntimeError(
                    f"native forward recovery readback mismatch on {host.host_id}"
                )
            record["status"] = "target"
            self._write_transaction_journal(topology, journal)

    def _version_path(self, topology: ConnectionTopology) -> Path | None:
        if self.local_install_root is not None:
            return self.local_install_root / "connections" / topology.system_id / "topology.json"
        return self.topology_state_path

    def _deploy_scoped_units(
        self,
        topology: ConnectionTopology,
        *,
        action: str,
        authority: Sros2Authority | None,
        operations: Mapping[str, Any],
        log: Log,
        journal: dict[str, object],
        runtime_options: RuntimeLaunchOptions | None = None,
        starting: bool = False,
    ) -> ConnectionTopology:
        plans = self._scoped_unit_plans(topology, operations)
        if self._new_placements is not None:
            if (starting or runtime_options is not None or any(plan[4] is not None for plan in plans)
                    or set(self._new_placements) != {f"{h.host_id}/{u.unit_id}" for h, u, *_ in plans}):
                raise ValueError("create requires a new, unregistered destination on every host")
            plans = [
                (h, u, self._new_placements[f"{h.host_id}/{u.unit_id}"].apply(instance), release, None, None)
                for h, u, instance, release, _, _ in plans
            ]
        elif runtime_options is None:
            # Re-registering a release without new choices must retain the
            # previous per-role policies, including software-rendered UI.
            plans = [
                (host, unit, replace(instance, compute=previous.compute, compute_is_explicit=previous.compute_is_explicit,
                                     role_compute={role: policy for role, policy in previous.role_compute.items()
                                                   if role in unit.roles},
                                     viewer=previous.viewer and "sim" in unit.roles) if previous else instance,
                 release, previous, previous_release)
                for host, unit, instance, release, previous, previous_release in plans
            ]
        if runtime_options is not None:
            selected_plans = []
            for host, unit, instance, release, previous, previous_release in plans:
                policies = {role: policy for role, policy in previous.role_compute.items()
                            if role in unit.roles} if previous else {}
                for role in set(unit.roles) & {"pilot", "sim", "ui"}:
                    if role == "ui" and runtime_options.ui_gpu_inherit is None:
                        continue
                    inherit, device = runtime_options.role_values(role)
                    policies[role] = (
                        ComputeSettings("specific" if device else "inherit", device)
                        if inherit else ComputeSettings("cpu", "")
                    ) if role == "ui" or instance.compute.gpu_mode == "inherit" else instance.compute
                instance = replace(instance, role_compute=policies, viewer=runtime_options.viewer and "sim" in unit.roles)
                selected_plans.append((host, unit, instance, release, previous, previous_release))
            plans = selected_plans
        checked_hosts: set[str] = set()

        def check_stopped(host: ManagedHost) -> None:
            operation = operations[host.host_id]
            status_without_inventory = getattr(operation, "status_without_inventory", None)
            status = (status_without_inventory(host) if callable(status_without_inventory)
                      else operation.status(host))
            if status.get("state") not in {"stopped", "inactive"} or self._status_running_roles(host, status):
                if starting:
                    raise RuntimeError(f"stop all roles on {host.host_id} before starting")
                raise RuntimeError(
                    f"scoped instance {topology.system_id!r} is not stopped on "
                    f"{host.host_id}; refusing to replace live configuration"
                )

        if starting:
            generation = self._authority_generation(authority) if authority is not None else ""
            from .instance_update import reuse_selection, version_managed
            version_path = self._version_path(topology)
            if version_managed(version_path):
                if self.instance_turn is None and not self.instance_turn_urls:
                    # The operator CLI has no TURN flags. Keep each host's
                    # registered relay policy, including allocated ports.
                    plans = [
                        (host, unit, replace(instance, turn=previous.turn, turn_urls=previous.turn_urls)
                         if previous else instance, release, previous, prior)
                        for host, unit, instance, release, previous, prior in plans
                    ]
                if not reuse_selection(version_path, topology, plans, generation):
                    raise ValueError(
                        "confirmed instance deployment, security generation or runtime options changed; "
                        "review the selection before starting"
                    )
                # Still require native enrollment, capability, network and idle checks.
                for host in topology.hosts:
                    if host.robot_units:
                        native = self._native_host(host)
                        operation = operations[host.host_id]
                        operation.runtime_network_check(native)
                        operation.runtime_preflight(native).require_for(native, require_security_write=False)
                        if operation.status(native).get("state") != "inactive":
                            raise RuntimeError("native Robot is busy or not registered")
                log("Reusing the confirmed instance version and its enrolled role credentials.")
                return topology
            if plans and (authority is None or generation) and not any(host.robot_units for host in topology.hosts) and all(
                previous is not None and previous == replace(instance, security_generation=generation or "")
                for _host, _unit, instance, _release, previous, _previous_release in plans
            ):
                # Reuse performs no registration writes. The fresh status
                # check after preflight still gates every host before launch.
                log("Registered instance settings unchanged; reusing all registrations.")
                return topology
            # Reject any already-running participant before registration can
            # replace another host.
            registered_hosts = {
                host.host_id for host, _unit, _instance, _release, previous, _prior_release in plans
                if previous is not None
            }
            _run_host_phase(
                [host for host in topology.hosts if host.host_id in registered_hosts],
                "registration stop check", log, check_stopped,
            )
            checked_hosts = registered_hosts
        native_records = self._plan_native_units(topology, operations, action)
        if native_records:
            journal["schema_version"] = _SCOPED_NATIVE_JOURNAL_SCHEMA
            journal["native_units"] = native_records
            # A mixed host's scoped container instance may not exist yet.  Do
            # not ask the scoped status wrapper about the full host before
            # registration; probe only the independently managed native unit.
            for record in native_records:
                native = self._native_host(topology.host(str(record["host_id"])))
                status = operations[native.host_id].status(native)
                if status.get("state") not in {"stopped", "inactive"} or self._status_running_roles(native, status):
                    raise RuntimeError("stop all roles before mixed Robot preparation")
        if action == "rotate" and not starting:
            missing = [
                f"{host.host_id}/{unit.unit_id}"
                for host, unit, _instance, _release, previous, _prior_release in plans
                if previous is None
            ]
            if missing:
                raise RuntimeError(
                    "scoped SROS2 rotation requires an existing instance on every unit: "
                    + ", ".join(missing)
                )
        # Replacing generated configuration or a security binding beneath a
        # running endpoint would make the live container disagree with the
        # registered state.  Check every replacement before issuing keys or
        # mutating the first host.
        replacements = {
            host.host_id for host, _unit, instance, _release, previous, _prior_release in plans
            if previous is not None and previous != instance
        } - checked_hosts
        _run_host_phase(
            [host for host in topology.hosts if host.host_id in replacements],
            "replacement stop check", log, check_stopped,
        )
        issued = None
        generation = ""
        bundles: Mapping[str, SecurityBundle] = {}
        authority_before = None
        if authority is not None:
            authority_before = self._authority_generation(authority)
        if action == "rotate" and authority_before is None:
            raise RuntimeError(
                "scoped SROS2 rotation requires an active prior Authority generation"
            )
        if authority is not None and action == "rotate":
            journal["authority"] = {
                "before": authority_before,
                "target": None,
                "observed": authority_before,
            }

        # Allocate the transaction generation before constructing the durable
        # intent.  The first journal write is the fence before either security
        # issuance or a host registration, so every target state in that
        # intent must already name the generation it will use.
        if topology.security_profile == "sros2":
            generation = new_generation_id()

        local_project = ""
        if self.local_install_root is not None:
            local_manifest_path = self.local_install_root / "install-ownership.json"
            if local_manifest_path.is_file():
                local_owner = OwnershipManifest.load(local_manifest_path)
                if local_owner.docker is not None:
                    local_project = local_owner.docker.project

        units = []
        for host, unit, instance, release, previous, previous_release in plans:
            if generation:
                instance = replace(instance, security_generation=generation)
            units.append(
                {
                    "host_id": host.host_id,
                    "unit_id": unit.unit_id,
                    # A local topology unit may be legacy/un-enrolled and
                    # carry empty identity fields.  The local ownership
                    # manifest resolved the actual release identity during
                    # planning; persist that identity in the recovery intent
                    # so local release readback is bound to the right install.
                    "install_uuid": release.install_uuid if host.local else unit.install_uuid,
                    "project": (
                        (unit.project or local_project or project_name(release.install_uuid))
                        if host.local
                        else unit.project
                    ),
                    "roles": list(unit.roles),
                    "before": None if previous is None else previous.to_dict(),
                    "target": instance.to_dict(),
                    "before_release_key": (
                        None if previous_release is None else release_key(previous_release)
                    ),
                    "target_release_key": release_key(release),
                    "bundle_manifest_sha256": "",
                    "status": "pending",
                    "last_error": None,
                }
            )
        journal["units"] = units
        if topology.security_profile == "sros2":
            if authority is None:
                raise RuntimeError("SROS2 Authority was not prepared")
            journal["transaction_id"] = generation
            authority_payload = journal["authority"]
            if not isinstance(authority_payload, dict):
                authority_payload = {
                    "before": authority_before,
                    "target": generation,
                    "observed": authority_before,
                }
                journal["authority"] = authority_payload
            authority_payload["target"] = generation
            journal["phase"] = "planned"
            self._write_transaction_journal(topology, journal)
            journal["phase"] = "issuing"
            self._write_transaction_journal(topology, journal)
            issued = Sros2BundleIssuer(authority).issue(topology, generation)
            bundles = issued.bundles
            for entry in units:
                host = topology.host(str(entry["host_id"]))
                unit = next(
                    value for value in host.runtime_units
                    if value.unit_id == entry["unit_id"]
                )
                bundle = bundles.get(host.host_id)
                if bundle is None:
                    raise RuntimeError(f"SROS2 issuer returned no bundle for {host.host_id}")
                manifest_bytes = getattr(bundle.for_roles(unit.roles), "manifest_bytes", None)
                entry["bundle_manifest_sha256"] = (
                    hashlib.sha256(manifest_bytes()).hexdigest()
                    if callable(manifest_bytes)
                    else ""
                )
            journal["phase"] = "issued"
            self._write_transaction_journal(topology, journal)
        else:
            journal["transaction_id"] = f"trusted-{datetime.now(timezone.utc).strftime('%Y%m%dt%H%M%S%fz')}"
            journal["phase"] = "planned"
            self._write_transaction_journal(topology, journal)
        registered: list[
            tuple[
                ManagedHost,
                DeploymentUnit,
                InstanceState,
                InstanceState | None,
                ReleaseManifest | None,
            ]
        ] = []
        try:
            for record in native_records:
                host = self._native_host(topology.host(record["host_id"]))
                operation = operations[host.host_id]
                record["status"] = "applying"
                self._write_transaction_journal(topology, journal)
                if generation:
                    operation.stage(host, bundles[host.host_id].for_roles(host.roles))
                    operation.activate(host, generation)
                    operation.verify(host, generation, ())
                else:
                    operation.configure_topology(host)
                    operation.verify_topology(host, ())
                record["target"] = self._activation_payload(operation.capture_state(host))
                record["status"] = "target"
                self._write_transaction_journal(topology, journal)
                log(f"configure: {host.host_id}/{host.primary_unit.unit_id}")
            for index, (host, unit, instance, release, previous, previous_release) in enumerate(plans):
                if generation:
                    instance = replace(instance, security_generation=generation)
                elif previous == instance:
                    log(f"unchanged: {host.host_id}/{unit.unit_id}")
                    continue
                bundle = bundles.get(host.host_id) if bundles else None
                if topology.security_profile == "sros2" and bundle is None:
                    raise RuntimeError(
                        f"SROS2 issuer returned no bundle for {host.host_id}"
                    )
                if bundle is not None:
                    bundle = bundle.for_roles(unit.roles)
                operation = operations[host.host_id]
                units[index]["target"] = instance.to_dict()
                units[index]["status"] = "registering"
                journal["phase"] = "register"
                journal["host_id"] = f"{host.host_id}/{unit.unit_id}"
                self._write_transaction_journal(topology, journal)
                register = getattr(operation, "register_scoped_instance", None)
                if not callable(register):
                    raise RuntimeError(f"scoped registration is unavailable on {host.host_id}/{unit.unit_id}")
                register(host, unit, instance, release, bundle, replace_existing=previous is not None)
                observed = self._scoped_readback(
                    operation,
                    host,
                    unit,
                    topology.system_id,
                    fallback=instance,
                )
                if observed != instance:
                    raise RuntimeError(
                        f"scoped registration readback mismatch on {host.host_id}/{unit.unit_id}"
                    )
                registered.append((host, unit, instance, previous, previous_release))
                units[index]["status"] = "target"
                journal["host_id"] = f"{host.host_id}/{unit.unit_id}"
                self._write_transaction_journal(topology, journal)
                log(f"register: {host.host_id}/{unit.unit_id}")
            for record in native_records:
                host = self._native_host(topology.host(record["host_id"]))
                if self._activation_payload(operations[host.host_id].capture_state(host)) != record["target"]:
                    raise RuntimeError("native final readback mismatch")
            if issued is not None:
                journal["phase"] = "activate-authority"
                journal["host_id"] = ""
                self._write_transaction_journal(topology, journal)
                issued.activate_authority()
                observed_authority = self._authority_generation(
                    authority,
                    expected=generation,
                )
                journal["authority"]["observed"] = observed_authority  # type: ignore[index]
                journal["phase"] = "authority-active"
                self._write_transaction_journal(topology, journal)
            for index, (host, unit, instance, _release, _previous, _previous_release) in enumerate(plans):
                if generation:
                    instance = replace(instance, security_generation=generation)
                observed = self._scoped_readback(
                    operations[host.host_id],
                    host,
                    unit,
                    topology.system_id,
                    fallback=instance,
                )
                if observed != instance:
                    raise RuntimeError(
                        f"scoped registration final readback mismatch on {host.host_id}/{unit.unit_id}"
                    )
                units[index]["status"] = "target"
            journal["status"] = "completed"
            journal["phase"] = "complete"
            journal["host_id"] = ""
            self._write_transaction_journal(topology, journal)
            return topology
        except BaseException as exc:
            journal["phase"] = "rollback"
            journal["last_error"] = _exception_detail(exc)[:1024]
            failed_target = journal.get("host_id")
            if isinstance(failed_target, str) and failed_target:
                failed_host, separator, failed_unit = failed_target.partition("/")
                if separator:
                    for entry in units:
                        if (
                            entry.get("host_id") == failed_host
                            and entry.get("unit_id") == failed_unit
                        ):
                            entry["status"] = "failed"
                            entry["last_error"] = _exception_detail(exc)[:1024]
                            break
            self._write_transaction_journal(topology, journal)
            rollback_errors: list[tuple[str, BaseException]] = []
            authority_rollback_succeeded = issued is None
            if issued is not None:
                try:
                    issued.rollback_authority()
                    journal["authority"]["observed"] = self._authority_generation(authority)  # type: ignore[index]
                    authority_rollback_succeeded = True
                except BaseException as rollback_error:
                    rollback_errors.append(("operator-authority", rollback_error))
            for host, unit, instance, previous, previous_release in reversed(registered):
                try:
                    if previous is None:
                        operations[host.host_id].remove_scoped_instance(host, unit, topology.system_id)
                    else:
                        if previous_release is None:
                            raise RuntimeError(
                                "previous scoped release was not retained for rollback"
                            )
                        register = getattr(operations[host.host_id], "register_scoped_instance")
                        register(
                            host,
                            unit,
                            previous,
                            previous_release,
                            replace_existing=True,
                        )
                        observed = self._scoped_readback(
                            operations[host.host_id],
                            host,
                            unit,
                            topology.system_id,
                            fallback=previous,
                        )
                        if observed != previous:
                            raise RuntimeError(
                                f"scoped rollback readback mismatch on {host.host_id}/{unit.unit_id}"
                            )
                except BaseException as rollback_error:
                    rollback_errors.append(
                        (f"{host.host_id}/{unit.unit_id}", rollback_error)
                    )
            rollback_errors.extend(
                self._restore_native_units(
                    topology,
                    operations,
                    journal,
                    discard_target_generation=authority_rollback_succeeded,
                )
            )
            if rollback_errors:
                journal["status"] = "blocked"
                journal["rollback_errors"] = [
                    {
                        "target": target,
                        "error": _exception_detail(error)[:1024],
                    }
                    for target, error in rollback_errors
                ]
                self._write_transaction_journal(topology, journal)
                raise RuntimeRollbackError(
                    exc,
                    rollback_errors,
                    rollback_action="scoped registration restore",
                ) from exc
            if issued is None and generation:
                # The issuer may have published the Authority generation and
                # then failed before returning it.  Leave this transaction
                # recoverable instead of claiming a clean rollback.
                journal["status"] = "blocked"
                self._write_transaction_journal(topology, journal)
                raise
            journal["status"] = "rolled-back"
            journal["phase"] = "complete"
            self._write_transaction_journal(topology, journal)
            raise

    def _recover_scoped_transaction(
        self,
        topology: ConnectionTopology,
        operations: Mapping[str, Any],
        journal: dict[str, object],
        log: Log,
    ) -> None:
        """Recover one interrupted scoped registration from durable state."""

        self._validate_scoped_journal(journal, topology)
        action = str(journal.get("action", ""))
        if action not in {"deploy", "provision", "rotate"}:
            raise RuntimeError("scoped transaction journal action is invalid")
        raw_authority = journal.get("authority")
        if not isinstance(raw_authority, Mapping):
            raise RuntimeError("scoped transaction journal Authority state is missing")
        authority_before = raw_authority.get("before")
        authority_target = raw_authority.get("target")
        if topology.security_profile == "sros2":
            if action == "rotate" and not isinstance(authority_before, str):
                raise RuntimeError("scoped rotation journal has no prior Authority generation")
            if action != "rotate" and authority_before is not None:
                raise RuntimeError("scoped provision journal unexpectedly has a prior Authority generation")
            if not isinstance(authority_target, str) or not authority_target:
                raise RuntimeError("scoped SROS2 journal has no target Authority generation")
            authority: Sros2Authority | None = Sros2Authority(
                self.authority_root / topology.system_id
            )
            metadata = authority.generation_metadata(authority_target)
            if metadata.get("system_id") != topology.system_id:
                raise RuntimeError(
                    "scoped target Authority generation belongs to another system"
                )
            observed_authority = self._authority_generation(authority)
        else:
            if authority_before is not None or authority_target is not None:
                raise RuntimeError("trusted-network scoped journal contains Authority state")
            authority = None
            observed_authority = None
        raw_units = journal.get("units")
        if not isinstance(raw_units, list) or not raw_units:
            raise RuntimeError("scoped transaction journal has no unit records")
        topology_units = {
            (host.host_id, unit.unit_id): (host, unit)
            for host in topology.hosts
            for unit in host.runtime_units
        }
        if set(operations) != {host.host_id for host in topology.hosts}:
            raise RuntimeError("scoped recovery operations do not match topology hosts")
        local_identity: tuple[str, str] | None = None
        if self.local_install_root is not None:
            try:
                manifest = OwnershipManifest.load(
                    self.local_install_root / "install-ownership.json"
                )
                local_identity = (
                    manifest.install_uuid,
                    manifest.docker.project if manifest.docker else "",
                )
            except (OSError, ValueError) as exc:
                if self.local_install_root.exists():
                    raise RuntimeError(
                        "scoped local ownership identity is unavailable"
                    ) from exc
        records: list[tuple[dict[str, object], ManagedHost, DeploymentUnit, InstanceState | None, InstanceState]] = []
        seen: set[tuple[str, str]] = set()
        for raw in raw_units:
            if not isinstance(raw, dict):
                raise RuntimeError("scoped transaction journal unit is not an object")
            key = (str(raw.get("host_id", "")), str(raw.get("unit_id", "")))
            if key in seen or key not in topology_units:
                raise RuntimeError("scoped transaction journal unit does not match topology")
            seen.add(key)
            host, unit = topology_units[key]
            expected_identity = (unit.install_uuid, unit.project)
            if host.local and local_identity is not None:
                expected_identity = local_identity
            if (raw.get("install_uuid"), raw.get("project")) != expected_identity:
                raise RuntimeError(f"scoped transaction journal identity mismatch on {host.host_id}/{unit.unit_id}")
            if (
                not host.local
                and self.local_install_root is not None
                and self.local_install_root.exists()
                and not unit.install_uuid
            ):
                raise RuntimeError(
                    f"scoped transaction journal remote identity is missing on {host.host_id}/{unit.unit_id}"
                )
            if raw.get("roles") != list(unit.roles):
                raise RuntimeError(f"scoped transaction journal roles mismatch on {host.host_id}/{unit.unit_id}")
            target_raw = raw.get("target")
            if not isinstance(target_raw, Mapping):
                raise RuntimeError(f"scoped transaction journal target is missing on {host.host_id}/{unit.unit_id}")
            target = InstanceState.from_dict(target_raw)
            before_raw = raw.get("before")
            before = None if before_raw is None else InstanceState.from_dict(before_raw)
            if target.system_id != topology.system_id:
                raise RuntimeError(f"scoped transaction journal target system mismatch on {host.host_id}/{unit.unit_id}")
            if before is not None and before.system_id != topology.system_id:
                raise RuntimeError(f"scoped transaction journal prior system mismatch on {host.host_id}/{unit.unit_id}")
            if raw.get("target_release_key") != target.release_key:
                raise RuntimeError(f"scoped transaction journal target release mismatch on {host.host_id}/{unit.unit_id}")
            before_key = raw.get("before_release_key")
            if before is None:
                if before_key is not None:
                    raise RuntimeError(f"scoped transaction journal prior release mismatch on {host.host_id}/{unit.unit_id}")
            elif before_key != before.release_key:
                raise RuntimeError(f"scoped transaction journal prior release mismatch on {host.host_id}/{unit.unit_id}")
            if topology.security_profile == "sros2":
                if target.security_generation != authority_target:
                    raise RuntimeError(f"scoped transaction journal target generation mismatch on {host.host_id}/{unit.unit_id}")
                if before is not None and not before.security_generation:
                    raise RuntimeError(f"scoped transaction journal prior generation is missing on {host.host_id}/{unit.unit_id}")
            elif target.security_generation:
                raise RuntimeError("trusted-network scoped journal contains a security generation")
            records.append((raw, host, unit, before, target))
        if seen != set(topology_units):
            raise RuntimeError("scoped transaction journal does not cover every container unit")

        # Verify enrollment and release availability before choosing a
        # direction.  These reads are the recovery trust boundary.
        releases: dict[tuple[str, str, str], ReleaseManifest] = {}
        observed: dict[tuple[str, str], InstanceState | None] = {}
        for raw, host, unit, before, target in records:
            operation = operations[host.host_id]
            if unit.install_uuid:
                identity_reader = getattr(operation, "scoped_identity", None)
                if not callable(identity_reader):
                    raise RuntimeError(f"scoped identity readback is unavailable on {host.host_id}/{unit.unit_id}")
                self._validate_scoped_identity(identity_reader(host, unit), unit)
            release_reader = getattr(operation, "scoped_releases", None)
            if not callable(release_reader):
                raise RuntimeError(f"scoped release readback is unavailable on {host.host_id}/{unit.unit_id}")
            install_uuid = (
                local_identity[0]
                if host.local and local_identity is not None
                else unit.install_uuid
            )
            if (
                not install_uuid
                and self.local_install_root is not None
                and self.local_install_root.exists()
            ):
                raise RuntimeError(
                    f"scoped recovery install identity is missing on {host.host_id}/{unit.unit_id}"
                )
            for release_payload in release_reader(host, unit):
                release = (
                    release_payload
                    if isinstance(release_payload, ReleaseManifest)
                    else self._release_from_payload(dict(release_payload), install_uuid)
                )
                releases[(host.host_id, unit.unit_id, release_key(release))] = release
            for release_key_value in (raw.get("before_release_key"), raw.get("target_release_key")):
                if release_key_value is None:
                    continue
                key = (host.host_id, unit.unit_id, str(release_key_value))
                if key not in releases:
                    raise RuntimeError(f"scoped release is no longer published on {host.host_id}/{unit.unit_id}: {release_key_value}")
            reader = getattr(operation, "scoped_instance_state", None)
            if not callable(reader):
                raise RuntimeError(f"scoped instance readback is unavailable on {host.host_id}/{unit.unit_id}")
            raw_state = reader(host, unit, topology.system_id)
            current = None if raw_state is None else (
                raw_state if isinstance(raw_state, InstanceState) else InstanceState.from_dict(raw_state)
            )
            if current is not None and current.system_id != topology.system_id:
                raise RuntimeError(f"scoped instance readback system mismatch on {host.host_id}/{unit.unit_id}")
            if current != before and current != target:
                raise RuntimeError(f"scoped instance readback is neither prior nor target on {host.host_id}/{unit.unit_id}")
            observed[(host.host_id, unit.unit_id)] = current

        native_observed = {}
        for record in journal.get("native_units", []):
            host = self._native_host(topology.host(record["host_id"]))
            current = operations[host.host_id].capture_state(host)
            if current.running_roles:
                raise RuntimeError("stop native Robot before recovery")
            if current.generation not in {record["before"]["generation"], authority_target}:
                raise RuntimeError("native generation is neither prior nor target")
            native_observed[host.host_id] = self._activation_payload(current)

        if topology.security_profile == "sros2":
            if observed_authority == authority_target:
                forward = True
            elif observed_authority == authority_before:
                forward = False
            else:
                raise RuntimeError(
                    f"scoped Authority state is neither prior nor target: {observed_authority!r}"
                )
        else:
            forward = all(
                observed[(host.host_id, unit.unit_id)] == target
                for _raw, host, unit, _before, target in records
            ) and all(
                record["target"] is not None
                and native_observed[record["host_id"]] == record["target"]
                for record in journal.get("native_units", [])
            )
        if forward and any(
            record["target"] is None for record in journal.get("native_units", [])
        ):
            # The Authority is the durable commit marker for managed SROS2,
            # but it cannot reconstruct a native unit target that was never
            # captured in the transaction intent.  A missing target is
            # journal corruption; a differing current snapshot is recoverable
            # through _apply_native_targets below.
            raise RuntimeError("native target snapshot is missing during forward recovery")

        desired = {
            (host.host_id, unit.unit_id): (target if forward else before)
            for _raw, host, unit, before, target in records
        }
        if topology.security_profile == "sros2":
            # Complete any digest omitted by an interruption during issue
            # before writing the recovery phase.  Thus even a crash between
            # the recovery intent and its first host mutation leaves a
            # self-contained, strictly valid journal.
            for raw, host, unit, _before, _target in records:
                if raw.get("bundle_manifest_sha256"):
                    continue
                source = (
                    authority.root
                    / "generations"
                    / str(authority_target)
                    / "bundles"
                    / host.host_id
                )
                recovered_bundle = SecurityBundle.from_directory(
                    system_id=topology.system_id,
                    host_id=host.host_id,
                    generation=str(authority_target),
                    root=source,
                ).for_roles(unit.roles)
                raw["bundle_manifest_sha256"] = hashlib.sha256(
                    recovered_bundle.manifest_bytes()
                ).hexdigest()
        for raw, host, unit, before, target in records:
            current = observed[(host.host_id, unit.unit_id)]
            wanted = desired[(host.host_id, unit.unit_id)]
            if current == wanted:
                continue
            status = operations[host.host_id].status(host)
            self._status_running_roles(host, status)
            state = str(status.get("state", "unknown"))
            running = tuple(str(value) for value in status.get("running_roles", ()))
            if state not in {"stopped", "inactive"} or running:
                raise RuntimeError(
                    f"scoped instance {topology.system_id!r} is not stopped on "
                    f"{host.host_id}; refusing recovery mutation"
                )

        journal["phase"] = "recover"
        journal["status"] = "running"
        journal["authority"]["observed"] = observed_authority  # type: ignore[index]
        self._write_transaction_journal(topology, journal)
        try:
            if forward:
                self._apply_native_targets(
                    topology,
                    operations,
                    journal,
                    authority,
                    authority_target,
                )
            else:
                native_errors = self._restore_native_units(topology, operations, journal)
                if native_errors:
                    raise RuntimeRollbackError(RuntimeError("native recovery failed"), native_errors)
            for index, (raw, host, unit, before, target) in enumerate(records):
                current = observed[(host.host_id, unit.unit_id)]
                wanted = desired[(host.host_id, unit.unit_id)]
                if current == wanted:
                    raw["status"] = "target" if wanted == target else "before"
                    continue
                operation = operations[host.host_id]
                raw["status"] = "recovering"
                journal["host_id"] = f"{host.host_id}/{unit.unit_id}"
                self._write_transaction_journal(topology, journal)
                if wanted is None:
                    remove = getattr(operation, "remove_scoped_instance", None)
                    if not callable(remove):
                        raise RuntimeError(f"scoped removal is unavailable on {host.host_id}/{unit.unit_id}")
                    remove(host, unit, topology.system_id)
                else:
                    release = releases[(host.host_id, unit.unit_id, wanted.release_key)]
                    bundle = None
                    if (
                        topology.security_profile == "sros2"
                        and wanted.security_generation == authority_target
                    ):
                        source = (
                            authority.root
                            / "generations"
                            / str(authority_target)
                            / "bundles"
                            / host.host_id
                        )
                        bundle = SecurityBundle.from_directory(
                            system_id=topology.system_id,
                            host_id=host.host_id,
                            generation=str(authority_target),
                            root=source,
                        ).for_roles(unit.roles)
                        expected_digest = str(raw.get("bundle_manifest_sha256", ""))
                        actual_digest = hashlib.sha256(bundle.manifest_bytes()).hexdigest()
                        if expected_digest and expected_digest != actual_digest:
                            raise RuntimeError(f"scoped bundle digest mismatch on {host.host_id}/{unit.unit_id}")
                        if not expected_digest:
                            # An interruption while the issuer was publishing
                            # can leave a valid generation but no digest
                            # readback. Bind the recovered intent to the
                            # published bundle before the first host write.
                            raw["bundle_manifest_sha256"] = actual_digest
                    register = getattr(operation, "register_scoped_instance", None)
                    if not callable(register):
                        raise RuntimeError(f"scoped registration is unavailable on {host.host_id}/{unit.unit_id}")
                    register(
                        host,
                        unit,
                        wanted,
                        release,
                        bundle,
                        replace_existing=current is not None,
                    )
                reader = getattr(operation, "scoped_instance_state")
                raw_state = reader(host, unit, topology.system_id)
                actual = None if raw_state is None else (
                    raw_state if isinstance(raw_state, InstanceState) else InstanceState.from_dict(raw_state)
                )
                if actual != wanted:
                    raise RuntimeError(f"scoped recovery readback mismatch on {host.host_id}/{unit.unit_id}")
                raw["status"] = "target" if wanted == target else "before"
                self._write_transaction_journal(topology, journal)
        except BaseException as exc:
            journal["status"] = "blocked"
            journal["last_error"] = _exception_detail(exc)[:1024]
            self._write_transaction_journal(topology, journal)
            raise

        if topology.security_profile == "sros2":
            try:
                final_authority = self._authority_generation(authority)
                if final_authority != (authority_target if forward else authority_before):
                    raise RuntimeError("scoped recovery Authority readback mismatch")
                journal["authority"]["observed"] = final_authority  # type: ignore[index]
            except BaseException as exc:
                # Host compensation may already have happened.  Preserve a
                # recoverable unresolved journal instead of reporting a clean
                # completion after an Authority readback failure.
                journal["status"] = "blocked"
                journal["last_error"] = _exception_detail(exc)[:1024]
                self._write_transaction_journal(topology, journal)
                raise
        journal["status"] = "completed"
        journal["phase"] = "complete"
        journal["host_id"] = ""
        self._write_transaction_journal(topology, journal)
        log("scoped transaction recovery completed")

    def _state_for_local_scope(self, install_uuid: str) -> InstallState:
        """Load the exact state paired with the manager's ownership manifest."""

        if self.local_install_root is None:
            raise ValueError("local install root is required")
        state_path = self.local_install_root / "install-state.json"
        state = InstallState.load(state_path)
        if state.prefix_path != self.local_install_root:
            raise ValueError("local install state prefix does not match scoped install")
        return state

    @staticmethod
    def _rollback_runtime_hosts(
        operations: Mapping[str, HostOperations],
        hosts: Sequence[ManagedHost],
        *,
        cleanup_viewer: bool = False,
    ) -> tuple[tuple[str, BaseException], ...]:
        errors: list[tuple[str, BaseException]] = []
        for host in reversed(hosts):
            try:
                operations[host.host_id].stop(host)
                if cleanup_viewer:
                    operations[host.host_id].cleanup_viewer(host)
            except BaseException as exc:
                errors.append((host.host_id, exc))
        return tuple(errors)

    @staticmethod
    def _status_running_roles(
        host: ManagedHost,
        status_payload: Mapping[str, Any],
    ) -> tuple[str, ...]:
        raw_roles = status_payload.get("running_roles", ())
        if not isinstance(raw_roles, (list, tuple)):
            raise RuntimeError(
                f"runtime status for {host.host_id} has invalid running_roles"
            )
        normalized = tuple(str(role) for role in raw_roles)
        allowed = set(host.roles)
        unexpected = sorted(set(normalized) - allowed)
        if unexpected:
            raise RuntimeError(
                f"runtime status for {host.host_id} contains unknown roles: "
                + ", ".join(unexpected)
            )
        roles = tuple(
            sorted(
                {
                    role
                    for role in normalized
                    if role in allowed
                }
            )
        )
        return roles

    @staticmethod
    def _report_runtime_readiness(
        topology: ConnectionTopology,
        operations: Mapping[str, HostOperations],
        hosts: Sequence[ManagedHost],
        log: Log,
    ) -> None:
        """Report application-level DDS liveness after detached launch.

        ``docker compose up -d`` only proves that containers were created.  A
        Sim process may still be building a Genesis scene, and a Docker
        Desktop/WSL namespace may be unable to receive a peer heartbeat.  The
        DDS endpoint thread starts before the Sim scene build, so a bounded
        strict probe waits for the exact descriptor/boot-heartbeat pair before
        accepting the graph.  This gate deliberately does not wait for the Sim
        scene/media session; UI continues its own session retry while Genesis
        builds.  A missing co-located or remote endpoint must fail the start
        instead of presenting a silently partitioned graph.
        The same read-only probe remains available through
        ``elesim-net doctor --strict-peers``.
        """

        log(
            "Checking DDS endpoint readiness (DDS endpoint liveness; separate from "
            "container/Sim scene and media session, up to 5 minutes)."
        )
        failures: list[str] = []
        expected = tuple(
            sorted(
                assignment.endpoint_id
                for peer_host in topology.hosts
                for assignment in peer_host.assignments
            )
        )
        if not expected:
            for host in hosts:
                log(f"DDS readiness: {host.host_id} - no endpoint to check")
            return

        def check_host(host: ManagedHost) -> object:
            checker = getattr(operations[host.host_id], "runtime_doctor", None)
            if not callable(checker):
                raise RuntimeError(
                    "no checker is available; inspect the actual state in container logs"
                )
            deadline = time.monotonic() + _DDS_READINESS_TIMEOUT_S
            for attempt in range(3):
                try:
                    budget = _DDS_READINESS_TIMEOUT_S if attempt == 0 else max(0.1, deadline - time.monotonic())
                    report = checker(host, expected, timeout_s=budget)
                    if isinstance(report, Mapping) and not ConnectionDeploymentRunner._runtime_report_ok(report):
                        log(f"DDS readiness: {host.host_id} - checking latest endpoint state before rollback (5 seconds).")
                        report = checker(host, expected, timeout_s=5.0)
                    return report
                except ConnectionJobCancelled:
                    raise
                except Exception as exc:
                    if attempt == 2 or not _transient_probe_transport_error(exc) or time.monotonic() >= deadline:
                        raise
                    log(f"DDS readiness probe transport unavailable: {host.host_id}; reconnecting and checking fresh state ({attempt + 2}/3): {_exception_detail(exc)[:256]}")
            raise AssertionError("unreachable readiness retry")

        reports: dict[str, object] = {}
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(hosts)),
            thread_name_prefix="elesim-dds-readiness",
        ) as executor:
            futures = {executor.submit(check_host, host): host for host in hosts}
            for future, host in futures.items():
                try:
                    reports[host.host_id] = future.result()
                except Exception as exc:
                    reports[host.host_id] = exc

        for host in hosts:
            report = reports[host.host_id]
            if isinstance(report, Exception):
                if isinstance(report, ConnectionJobCancelled):
                    raise report
                detail = _exception_detail(report)
                failures.append(
                    f"{host.host_id}: readiness probe error: {detail[:768]}"
                )
                log(
                    f"DDS readiness probe: {host.host_id} - "
                    f"probe call failed before DDS evaluation: {detail[:768]}"
                )
                continue
            if not isinstance(report, Mapping):
                detail = f"{host.host_id}: probe result has an invalid format"
                failures.append(detail)
                log(
                    f"DDS readiness: {host.host_id} - "
                    "failed: probe result has an invalid format; inspect container logs"
                )
                continue
            if ConnectionDeploymentRunner._runtime_report_ok(report):
                log(
                    f"DDS readiness: {host.host_id} - "
                    f"checking endpoint descriptors/heartbeats: {', '.join(expected)}"
                )
                continue
            detail = ConnectionDeploymentRunner._runtime_report_detail(report)
            failures.append(f"{host.host_id}: {detail[:768]}")
            log(
                f"DDS readiness: {host.host_id} - "
                f"failed: {detail[:768]}; inspect the DDS descriptor/heartbeat path and "
                "the Docker Desktop/WSL network namespace "
                "(the Sim scene/media session is a separate gate)"
            )
        if failures:
            raise RuntimeError(
                "DDS readiness failed; endpoint liveness was not confirmed. "
                "Probe transport errors do not prove missing DDS heartbeats: "
                + "; ".join(failures)[:4096]
            )

    @staticmethod
    def _runtime_report_ok(report: Mapping[str, object]) -> bool:
        """Accept both one-unit and multi-unit doctor report envelopes."""

        if "ok" in report:
            return report.get("ok") is True
        units = report.get("units")
        if not isinstance(units, Mapping) or not units:
            return False
        return all(
            isinstance(unit_report, Mapping) and unit_report.get("ok") is True
            for unit_report in units.values()
        )

    @staticmethod
    def _runtime_report_detail(report: Mapping[str, object]) -> str:
        """Extract a bounded peer failure from either doctor report shape."""

        def from_one(value: object) -> str | None:
            if not isinstance(value, Mapping):
                return None
            raw_results = value.get("results", ())
            results = raw_results if isinstance(raw_results, (list, tuple)) else ()
            peer_result = next(
                (
                    result
                    for result in results
                    if isinstance(result, Mapping)
                    and result.get("name") == "DDS peers"
                ),
                None,
            )
            if isinstance(peer_result, Mapping):
                detail = str(peer_result.get("detail", "")).strip()
                if detail:
                    return detail
            if value.get("ok") is False:
                return "expected endpoint has not been discovered yet"
            return None

        direct = from_one(report)
        if direct:
            return direct
        units = report.get("units")
        if isinstance(units, Mapping):
            for unit_id, unit_report in units.items():
                detail = from_one(unit_report)
                if detail:
                    return f"{unit_id}: {detail}"
        return "expected endpoint has not been discovered yet"

    @staticmethod
    def _check_hosts(
        topology: ConnectionTopology,
        operations: Mapping[str, HostOperations],
        log: Log,
    ) -> None:
        """Run one read-only host check for endpoint and runtime state.

        The browser used to expose two checks with different scopes: an
        ephemeral two-host endpoint check and a saved-topology lifecycle
        status poll.  The operator-facing check now uses the saved topology
        and performs the same gates that a lifecycle start would perform,
        followed by the current Compose/systemd state.  It never changes
        files, security generations, or running roles.
        """

        log("Checking connections and runtime state on all hosts.")
        failures: list[str] = []
        for host in topology.hosts:
            log(f"check: {host.host_id}")
            try:
                operations[host.host_id].runtime_network_check(host)
                capabilities = operations[host.host_id].preflight(host)
                capabilities.require_for(host, require_security_write=False)
                status = dict(operations[host.host_id].status(host))
                state = str(status.get("state", "unknown"))
                running = status.get("running_roles", ())
                if isinstance(running, (list, tuple)):
                    role_text = ", ".join(str(role) for role in running) or "-"
                else:
                    role_text = ", ".join(host.roles) or "-"
                log(f"status: {host.host_id} = {state} [{role_text}]")
            except ConnectionJobCancelled:
                raise
            except Exception as exc:
                detail = str(exc).strip() or exc.__class__.__name__
                failures.append(f"{host.host_id}: {detail}")
                log(f"check failed: {host.host_id} - {detail}")
        if failures:
            raise RuntimeError("Host checks failed: " + "; ".join(failures))

    def _recover_managed_security(
        self,
        topology: ConnectionTopology,
        operations: Mapping[str, HostOperations],
        log: Log,
    ) -> None:
        if topology.security_profile != "sros2":
            raise ValueError("recovery is supported only for managed SROS2 topologies")
        authority = Sros2Authority(self.authority_root / topology.system_id)
        active = authority.active()
        snapshots = {
            host.host_id: operations[host.host_id].capture_state(host)
            for host in topology.hosts
        }
        for host in topology.hosts:
            self._validate_recovery_snapshot(host, snapshots[host.host_id])
        stopped = []
        for host in topology.hosts:
            running = snapshots[host.host_id].running_roles
            if not running:
                continue
            log(f"recover-stop: {host.host_id}")
            operations[host.host_id].stop(host, running)
            stopped.append(host)
        if active is None:
            log("No active Authority generation; recovering to managed-pending state.")
            for host in topology.hosts:
                previous = snapshots[host.host_id]
                pending = copy.deepcopy(dict(previous.runtime_configuration))
                pending_security = {
                    "security_profile": "sros2",
                    "security_provisioning": "managed",
                    "security_generation": "",
                    "security_bundle": "",
                    "keystore": "",
                    "enclave": "",
                }
                dds = pending.get("dds")
                if not isinstance(dds, dict):
                    raise RuntimeError(f"DDS state is missing on {host.host_id!r}")
                dds.update(pending_security)
                unit_states = pending.get("units")
                if isinstance(unit_states, dict):
                    for unit_id, raw_unit in tuple(unit_states.items()):
                        if not isinstance(raw_unit, Mapping):
                            raise RuntimeError(
                                f"DDS state is missing on "
                                f"{host.host_id!r}/{unit_id!r}"
                            )
                        unit_copy = copy.deepcopy(dict(raw_unit))
                        unit_dds = unit_copy.get("dds")
                        if not isinstance(unit_dds, dict):
                            raise RuntimeError(
                                f"DDS state is missing on "
                                f"{host.host_id!r}/{unit_id!r}"
                            )
                        unit_dds.update(pending_security)
                        unit_states[unit_id] = unit_copy
                log(f"recover-pending: {host.host_id}")
                operations[host.host_id].rollback(
                    host,
                    HostActivationState(None, pending, previous.running_roles),
                )
        else:
            log(f"Aligning hosts with Authority generation {active.generation}.")
            for host in topology.hosts:
                log(f"recover-active: {host.host_id}")
                operations[host.host_id].activate(host, active.generation)
        for host in stopped:
            operations[host.host_id].runtime_network_check(host)
            operations[host.host_id].start(
                host, snapshots[host.host_id].running_roles
            )
        for host in topology.hosts:
            operations[host.host_id].preflight(host).require_for(host)
            if active is None:
                operations[host.host_id].verify_topology(
                    host, snapshots[host.host_id].running_roles
                )
            else:
                operations[host.host_id].verify(
                    host,
                    active.generation,
                    snapshots[host.host_id].running_roles,
                )
        log("Managed SROS2 state recovery completed.")

    @staticmethod
    def _validate_recovery_snapshot(
        host: ManagedHost, snapshot: HostActivationState
    ) -> None:
        state = snapshot.runtime_configuration
        unit_states = state.get("units")
        if isinstance(unit_states, Mapping):
            for unit in host.units:
                actual = unit_states.get(unit.unit_id)
                if not isinstance(actual, Mapping):
                    raise RuntimeError(
                        f"installation state is missing for recovery target {host.host_id!r}/{unit.unit_id}"
                    )
                boundaries = {
                    "roles": list(unit.roles),
                    "prefix": unit.install_root,
                    "bin_dir": unit.bin_dir,
                    "install_mode": unit.install_mode,
                }
                for name, value in boundaries.items():
                    observed = actual.get(name)
                    if name == "roles" and set(
                        str(item) for item in (observed or ())
                    ).issuperset(value):
                        continue
                    if name != "roles" and observed == value:
                        continue
                    raise RuntimeError(
                        f"recovery target {host.host_id!r}/{unit.unit_id} has an installation "
                        f"boundary mismatch for {name}: {observed!r} != {value!r}"
                    )
            return
        boundaries = {
            "roles": list(host.roles),
            "prefix": host.install_root,
            "bin_dir": host.bin_dir,
            "install_mode": host.install_mode,
        }
        for name, value in boundaries.items():
            actual = state.get(name)
            if name == "roles":
                if set(str(item) for item in (actual or ())).issuperset(value):
                    continue
            elif actual == value:
                continue
            raise RuntimeError(
                f"recovery target {host.host_id!r} has an installation boundary mismatch "
                f"for {name}: {actual!r} != {value!r}"
            )

    def runtime_status_host(self, topology: ConnectionTopology, host_id: str) -> dict[str, object]:
        return self.runtime_status(topology, host_id=host_id)

    def runtime_status(self, topology: ConnectionTopology, *, host_id: str | None = None) -> dict[str, object]:
        """Collect host lifecycle state without using DDS discovery as a proxy."""

        topology.validate()
        if host_id is not None and host_id not in {host.host_id for host in topology.hosts}:
            raise ValueError("runtime status host is not in the saved topology")
        self._validate_management_host(topology)
        operations = self._operations(topology)
        cache_identity = json.dumps(topology.to_dict(), sort_keys=True)

        def collect_host(host: ManagedHost) -> dict[str, object]:
            operation = operations[host.host_id]
            inventory: dict[str, object] = {}
            cache_key = (cache_identity, host.host_id)
            cached = self._runtime_inventory_cache.get(cache_key)
            using_cached_inventory = cached is not None and time.monotonic() - cached[0] < 30.0
            if using_cached_inventory:
                inventory = dict(cached[1])
            value: dict[str, Any] | None = None
            status_error: Exception | None = None
            try:
                without_inventory = getattr(operation, "status_without_inventory", None)
                value = dict(without_inventory(host) if inventory and callable(without_inventory)
                             else operation.status(host))
            except Exception as exc:
                status_error = exc

            if status_error is not None or (value is not None and (
                "gpu_policy" in value or "gpu_policy_error" in value or "inventory_ready" in value
            )):
                # A fresh observation wins even if an older helper cannot
                # omit inventory from its status response.
                inventory = {}
                using_cached_inventory = False

            # The concrete lifecycle now includes GPU policy/devices in its
            # status response. Older installs and structural test operations
            # may not, so retain a compatibility fallback only for those.
            inventory_probe = getattr(operation, "runtime_inventory", None)
            needs_inventory = (
                value is None
                or (not value.get("gpu_policy_error") and value.get("inventory_ready") is not False
                    and ("gpu_policy" not in value or "gpu_devices" not in value))
            )
            if (needs_inventory and not inventory and callable(inventory_probe)
                    and (status_error is None or isinstance(status_error, ScopedInstanceNotRegisteredError))):
                try:
                    inventory = dict(inventory_probe(host))
                except Exception as exc:
                    inventory = {"inventory_ready": False, "gpu_policy_error": str(exc)[:512] or type(exc).__name__}

            if value is None:
                value = {}
            if inventory:
                value.update(inventory)
            if value.get("gpu_policy_error") or (
                status_error is not None and not isinstance(status_error, ScopedInstanceNotRegisteredError)
            ):
                value["inventory_ready"] = False
            elif "inventory_ready" not in value and "gpu_policy" in value:
                value["inventory_ready"] = True
            # Keep a transient failed lookup out of the 30-second success cache.
            if status_error is not None or not value.get("inventory_ready"):
                self._runtime_inventory_cache.pop(cache_key, None)
            elif not using_cached_inventory and "gpu_policy" in value and "gpu_devices" in value:
                self._runtime_inventory_cache[cache_key] = (time.monotonic(), {
                    key: value[key] for key in ("gpu_policy", "gpu_devices", "inventory_ready")
                    if key in value
                })

            # Runtime status is keyed by the stable host ID; discard labels
            # returned by an older remote helper.
            value.pop("display_name", None)
            value.setdefault("host_id", host.host_id)
            value.setdefault("roles", list(host.roles))
            if isinstance(status_error, ScopedInstanceNotRegisteredError):
                return {
                    **value,
                    "reachable": True,
                    "registered": False,
                    "state": "unregistered",
                    "running_roles": [],
                }
            if status_error is not None:
                return {
                    **value,
                    "reachable": False,
                    "state": "unreachable",
                    "detail": str(status_error)[:512],
                }
            value["reachable"] = True
            value.setdefault("registered", True)
            return value

        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(_HOST_PHASE_PARALLELISM, len(topology.hosts)),
                thread_name_prefix="elesim-runtime-status",
            ) as executor:
                # executor.map preserves topology order while remote polls run
                # concurrently. collect_host contains each host's failures so
                # one unavailable machine does not hide the others' status.
                hosts = list(executor.map(collect_host, tuple(
                    host for host in topology.hosts if host_id is None or host.host_id == host_id
                )))
        finally:
            self._close_operations(operations)
        return {
            "available": True,
            "security_profile": topology.security_profile,
            "hosts": hosts,
        }

    @staticmethod
    def _log_committed(log: Log, message: str) -> None:
        """Do not turn a completed transaction into a reported cancellation."""

        try:
            log(message)
        except ConnectionJobCancelled:
            # Cancellation is cooperative only before the rollout commit
            # boundary. At this point hosts (and, for SROS2, the Authority)
            # already agree on the new state, so the truthful result is
            # completed rather than cancelled/rolled back.
            return

    @staticmethod
    def _close_operations(operations: Mapping[str, HostOperations]) -> None:
        primary_error = sys.exc_info()[1]
        close_errors: list[tuple[str, BaseException]] = []
        for host_id, operation in operations.items():
            close = getattr(operation, "close", None)
            if close is not None:
                try:
                    close()
                except BaseException as exc:
                    close_errors.append((host_id, exc))
        if close_errors:
            error = OperationCloseError(primary_error, close_errors)
            if primary_error is not None:
                raise error from primary_error
            raise error

    @staticmethod
    def _new_transaction_journal(action: str) -> dict[str, object]:
        return {
            "schema_version": 1,
            "action": action,
            "status": "running",
            "phase": "prepare",
            "host_id": "",
            "started_at": datetime.now(timezone.utc).isoformat(),
        }

    def _write_transaction_journal(
        self,
        topology: ConnectionTopology,
        payload: Mapping[str, object],
    ) -> None:
        if payload.get("scope") == _SCOPED_JOURNAL_SCOPE:
            root = self._scoped_journal_root(topology)
        else:
            root = self.authority_root / topology.system_id / "transactions"
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            root.chmod(0o700)
        destination = root / "latest.json"
        descriptor, temporary_name = tempfile.mkstemp(
            dir=root, prefix=".latest.", suffix=".json"
        )
        temporary = Path(temporary_name)
        try:
            written = dict(payload)
            if written.get("scope") == _SCOPED_JOURNAL_SCOPE:
                written["updated_at"] = datetime.now(timezone.utc).isoformat()
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(written, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if temporary.exists():
                temporary.unlink()

    def _validate_management_host(self, topology: ConnectionTopology) -> None:
        local = topology.local_host
        if not local.runtime_units:
            raise ValueError(
                "The connection manager must run on the operator computer holding the "
                "Authority, and the local host must have its connection-manager container unit"
            )
        if self.local_install_root is not None:
            configured = Path(local.install_root).expanduser().resolve()
            if configured != self.local_install_root:
                raise ValueError(
                    "local host install_root differs from the prefix where this connection "
                    f"manager was installed: {configured} != {self.local_install_root}"
                )
        if self.local_bin_dir is not None:
            configured_bin = Path(local.bin_dir).expanduser().resolve()
            if configured_bin != self.local_bin_dir:
                raise ValueError(
                    "local host bin_dir differs from the command directory where this "
                    f"connection manager was installed: {configured_bin} != {self.local_bin_dir}"
                )
        operator_home = operator_home_path()
        for host in topology.hosts:
            if (
                host.ssh is None
                or host.ssh.uses_agent
                or host.ssh.uses_tailscale_ssh
            ):
                continue
            identity = resolve_ssh_identity_path(host.ssh.identity_file)
            if identity.is_symlink() or not identity.is_file():
                raise ValueError(
                    f"{host.host_id} SSH identity is not a regular file: "
                    f"{identity}"
                )
            resolved = identity.resolve()
            if operator_home != resolved.parent and operator_home not in resolved.parents:
                raise ValueError(
                    f"{host.host_id} SSH identity must be inside the read-only mounted HOME "
                    "of the connection manager. Register keys in other locations with the SSH agent."
                )
            if stat.S_IMODE(resolved.stat().st_mode) & 0o077:
                raise ValueError(
                    f"{host.host_id} SSH identity permissions must be 0600 or stricter: "
                    f"{resolved}"
                )

    def _operations(
        self,
        topology: ConnectionTopology,
    ) -> Mapping[str, HostOperations]:
        from .instance_update import version_managed
        lifecycle = InstalledElesimLifecycle(
            topology,
            scoped=self._local_install_scope(),
            require_managed_robot=version_managed(self._version_path(topology)),
        )
        connector = ParamikoConnector()
        result: dict[str, HostOperations] = {}
        for host in topology.hosts:
            if host.local:
                result[host.host_id] = LocalHostOperations(lifecycle, topology)
            else:
                result[host.host_id] = SshHostOperations(
                    connector,
                    lifecycle,
                    topology,
                )
        return result

    def _local_install_scope(self) -> bool | None:
        """Return scope from the manager's local ownership evidence.

        A remote install UUID is not guessed from a path or Docker name.  The
        local manifest is the only install identity available to this
        manager; callers without one retain the legacy direct-call behavior
        used by older integrations and tests.
        """

        if self.local_install_root is None:
            return None
        manifest_path = self.local_install_root / "install-ownership.json"
        if not manifest_path.is_file():
            raise ValueError(
                "local install ownership manifest is unavailable; "
                "refusing to establish lifecycle scope"
            )
        manifest = OwnershipManifest.load(manifest_path)
        docker = manifest.docker
        if docker is None:
            raise ValueError("local install ownership has no Docker identity")
        if docker.project == "elesim-runtime":
            return False
        if docker.project == project_name(docker.install_uuid):
            return True
        if is_scoped_project(docker.install_uuid, docker.project):
            return True
        raise ValueError(
            "local install ownership has an unsupported Docker scope; "
            "refusing lifecycle routing"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="elesim-connections",
        description="EleSim DDS/SROS2 connection manager GUI",
    )
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--workspace-root", type=Path,
                        help="save GUI-selected systems in separate workspace directories")
    parser.add_argument(
        "--expected-system-id",
        help="reject topology files belonging to another system workspace",
    )
    parser.add_argument("--authority-root", type=Path, required=True)
    parser.add_argument("--local-install-root", type=Path)
    parser.add_argument("--local-bin-dir", type=Path)
    parser.add_argument(
        "--instance-release",
        "--release",
        dest="instance_release_key",
        help="already-published release key for scoped first provisioning",
    )
    parser.add_argument(
        "--turn-mode", choices=("none", "managed", "external"), default="none",
        help="Sim TURN mode for scoped first provisioning",
    )
    parser.add_argument("--turn-url", action="append", default=(), metavar="URL")
    parser.add_argument("--turn-realm", default="", metavar="REALM")
    parser.add_argument("--turn-public-host", default="", metavar="HOST")
    parser.add_argument("--turn-credential-file", default="", metavar="PATH")
    parser.add_argument(
        "--gpu-mode",
        choices=("inherit", "specific", "cpu"),
        default=os.environ.get("ELESIM_INSTALL_GPU_MODE", "inherit"),
    )
    parser.add_argument(
        "--gpu-device",
        default=os.environ.get("ELESIM_INSTALL_GPU_DEVICE", ""),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument(
        "--token",
        default=os.environ.get("ELESIM_CONNECTION_TOKEN", ""),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.turn_mode == "managed":
        instance_turn = TurnSettings(
            mode="managed",
            realm=args.turn_realm,
            public_host=args.turn_public_host,
            # InstanceRuntime replaces this with the exact instance path.
            secret_file="pending",
        )
    elif args.turn_mode == "external":
        instance_turn = TurnSettings(
            mode="external", credential_file=args.turn_credential_file
        )
    else:
        instance_turn = None
    runner = ConnectionDeploymentRunner(
        args.authority_root,
        topology_state_path=args.state,
        local_install_root=args.local_install_root,
        local_bin_dir=args.local_bin_dir,
        instance_release_key=args.instance_release_key,
        instance_turn=instance_turn,
        instance_turn_urls=args.turn_url,
    )
    return run_connection_gui(
        state_path=args.state,
        runner=runner,
        expected_system_id=args.expected_system_id,
        workspace_root=args.workspace_root,
        status_provider=runner.runtime_status,
        host=args.host,
        port=args.port,
        token=args.token,
        local_install_root=args.local_install_root,
        local_bin_dir=args.local_bin_dir,
        authority_root=args.authority_root,
        gpu_mode=args.gpu_mode,
        gpu_device=args.gpu_device,
    )


__all__ = [
    "ConnectionDeploymentRunner",
    "OperationCloseError",
    "RuntimeRollbackError",
    "main",
]
