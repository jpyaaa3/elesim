"""Operator-owned source policy and restartable, multi-install version changes."""
from __future__ import annotations

import argparse
import base64
from contextlib import redirect_stdout
import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
import uuid

from elesim_setup._security_storage import secure_absolute, validate_system_id
from elesim_setup.instance_update import HostUpdate, digest, read_object
from elesim_setup.releases import write_release_index
from elesim_setup.source_target import is_descendant, resolve_branch, resolve_commit, validate_branch
from elesim_setup.state import InstallState
from .connection_manager import ConnectionTopology, DeploymentUnit, ManagedHost, workspace_write_lock
from .secure_deployment import ParamikoConnector, SshConnectionError


@dataclass(frozen=True)
class Unit:
    host: ManagedHost
    unit: DeploymentUnit

    @property
    def name(self):
        return f"{self.host.host_id}/{self.unit.unit_id}"


def assigned(topology):
    return [Unit(host, unit) for host in topology.hosts for unit in host.units]


def repin(topology, keys):
    hosts = []
    for host in topology.hosts:
        units = []
        for unit in host.units:
            if unit.install_mode == "container":
                key = keys[Unit(host, unit).name]
                unit = replace(unit, release_key=key, assignments=tuple(
                    replace(a, release_key=key) for a in unit.assignments))
            units.append(unit)
        hosts.append(replace(host, units=tuple(units)))
    return replace(topology, hosts=tuple(hosts)).validate()


def selected_keys(topology):
    keys = {}
    for item in assigned(topology):
        if item.unit.install_mode == "container":
            pins = {item.unit.release_key, *(a.release_key for a in item.unit.assignments)} - {""}
            if len(pins) > 1:
                raise ValueError(f"{item.name}: inconsistent saved pins")
            keys[item.name] = next(iter(pins), "")
    return keys


def guard_topology(path: Path, topology: ConnectionTopology) -> None:
    """Reject a stale manager tab saving yesterday's per-role image keys."""
    metadata = path.with_name("versions.json")
    if path.name != "topology.json" or not (metadata.exists() or metadata.is_symlink()):
        return
    version = read_object(metadata)
    if version.get("schema") != 1 or version.get("system") != topology.system_id:
        raise ValueError("version policy does not belong to this topology")
    if version.get("transaction") or version.get("removal"):
        raise ValueError("version transition in progress; reload after recovery")
    pending = version.get("pending")
    if pending and pending["topology_digest"] != digest(topology.to_dict()):
        raise ValueError("discard the pending version before editing this topology")
    selected = version.get("selected")
    if selected:
        if set(selected["keys"]) != {u.name for u in assigned(topology)} or any(
                selected["keys"][name] != key for name, key in selected_keys(topology).items()):
            raise ValueError("deployment changed; reload the saved instance before editing")


def call(item: Unit, system: str, request: dict) -> dict:
    if item.host.local:
        with redirect_stdout(sys.stderr):
            return HostUpdate(Path(item.unit.install_root), system).execute(request)
    if not item.host.ssh:
        raise ValueError(f"{item.name}: SSH enrollment required")
    token = base64.urlsafe_b64encode(json.dumps(request).encode()).decode()
    command = (str(Path(item.unit.bin_dir) / "elesim"), "_version-host", system, token)
    preparing = request["op"] == "prepare"
    def progress(stream, text):
        # Build logs can contain credentials. Forward only the host's stage vocabulary.
        if stream == "stderr":
            for stage in re.findall(r"(?m)^\[version\] (verify|checkout|snapshot|build|publish|warmup|ready)$", text):
                print(f"[{system}] {item.name} {stage}", file=sys.stderr, flush=True)

    for attempt in range(2):
        try:
            with ParamikoConnector(command_timeout_s=7200 if preparing else 120).connect(item.host.ssh) as session:
                result = session.run_streaming(command, output=progress, check=False)
            if result.exit_status < 0:
                raise ConnectionError("SSH channel closed without an exit status")
            break
        except (SshConnectionError, EOFError, OSError):
            if not preparing or attempt:
                raise
            print(f"[{system}] {item.name} reconnecting to job {request['job']}", file=sys.stderr, flush=True)
    if result.exit_status:
        raise RuntimeError(f"{item.name}: {request['op']} failed: {result.stderr[-600:]}")
    rows = [line[8:] for line in result.stdout.splitlines() if line.startswith("ELESIM: ")]
    if len(rows) != 1:
        raise ValueError(f"{item.name}: missing host update receipt")
    return json.loads(rows[0])


def version_managed(path: Path | None) -> bool:
    if path is None:
        return False
    metadata = path.with_name("versions.json")
    return metadata.exists() or metadata.is_symlink()


def guard_lifecycle(path: Path, topology: ConnectionTopology, *, stopping: bool) -> None:
    """A tracking policy alone grants no permission to control the saved hosts."""
    policy = read_object(path.with_name("versions.json"))
    if (policy.get("schema") != 1 or policy.get("system") != topology.system_id
            or policy.get("transaction") or policy.get("removal") or policy.get("creating")):
        raise ValueError("complete instance selection or recovery before controlling this deployment")
    selected = policy.get("selected")
    # A first update can be pending because the previous registration is
    # running. Only that inspected deployment may be stopped, never the
    # candidate. The scoped host handlers still verify actual ownership.
    binding = selected or (policy.get("pending") if stopping else None)
    if not binding:
        raise ValueError("complete instance selection first or use the existing per-host instance command")
    digest_key = "target_digest" if selected else "topology_digest"
    if binding.get(digest_key) != digest(topology.to_dict()):
        raise ValueError("topology changed since selection; review before controlling this deployment")
    units = assigned(topology)
    names = {item.name for item in units}
    baseline = binding.get("baseline", {})
    pins = selected_keys(topology)
    if set(baseline) != names or (selected and set(selected.get("keys", {})) != names):
        raise ValueError("incomplete deployment ownership record")
    for item in units:
        row = baseline[item.name]
        if (not item.unit.install_uuid or not isinstance(row, list) or len(row) != 3
                or row[0] != item.unit.install_uuid or not row[1] or not row[2]):
            raise ValueError(f"{item.name}: installation ownership changed")
        if item.unit.install_mode == "container":
            expected = selected["keys"][item.name] if selected else row[1]
            if not item.unit.project or not expected or pins[item.name] != expected:
                raise ValueError(f"{item.name}: registered project or release pin changed")


def reuse_selection(path, topology, plans, authority, *, rpc=call):
    """Reuse the enrolled role views only for the deployment that bound them."""
    if not version_managed(path):
        return False
    policy = read_object(path.with_name("versions.json"))
    if policy.get("creating") or policy.get("removal"):
        raise ValueError("finish creating or removing this instance before launch")
    selected = policy.get("selected")
    if not selected:
        return False
    if policy.get("transaction") or policy.get("system") != topology.system_id:
        raise ValueError("version transition in progress or workspace changed")
    units = assigned(topology)
    names = {item.name for item in units}
    containers = {item.name for item in units if item.unit.install_mode == "container"}
    matched = (selected.get("target_digest") == digest(topology.to_dict())
               and set(selected["keys"]) == set(selected["generations"]) == names
               and len(plans) == len(containers) and {Unit(h, u).name for h, u, *_ in plans} == containers
               and selected.get("authority") == authority and authority is not None
               and bool(authority) == (topology.security_profile == "sros2"))
    for host, unit, instance, release, previous, _ in plans:
        name = Unit(host, unit).name
        matched = matched and (
            previous is not None and previous.release_key == selected["keys"].get(name)
            and release.source_revision == "git-" + selected["sha"]
            and previous.security_generation == selected["generations"].get(name)
            and previous == replace(instance, security_generation=previous.security_generation))
    for item in units:
        if item.unit.install_mode != "native":
            continue
        if not matched:
            raise ValueError("registered Robot topology or runtime options changed; review before starting")
        graph = topology.dds_graph
        row = rpc(item, topology.system_id, dict(
            op="check-start", robot_id=item.unit.assignments[0].endpoint_id,
            dds=dict(system_id=topology.system_id, domain_id=graph.domain_id,
                     rmw_implementation=graph.rmw_implementation, discovery_mode=graph.discovery_mode,
                     static_peers=list(topology.discovery_peers(item.host.host_id)),
                     interface=item.host.dds.interface, security_profile=topology.security_profile)))
        if (row.get("blocked") or row.get("fence") or row["active"] is not False
                or row["uuid"] != item.unit.install_uuid or row["key"] != selected["keys"][item.name]
                or row["revision"] != "git-" + selected["sha"]
                or row["generation"] != selected["generations"][item.name]):
            raise ValueError("native deployment no longer matches selected version")
    return matched


def _empty():
    return dict(schema=1, branch=None, enabled=False, selected=None, previous=None,
                pending=None, transaction=None)


def _deployment_pin(rows):
    revisions = {row["revision"] for row in rows.values()}
    revision = next(iter(revisions)) if len(revisions) == 1 else ""
    return dict(keys={name: row["key"] for name, row in rows.items()},
                sha=revision[4:] if re.fullmatch(r"git-[a-f0-9]{40}", revision) else None)


class Coordinator:
    def __init__(self, prefix: Path, system: str, *, rpc=call):
        validate_system_id(system)
        self.prefix = secure_absolute(prefix)
        self.system = system
        self.folder = secure_absolute(prefix / "connections" / system)
        self.path = self.folder / "topology.json"
        self.meta = secure_absolute(self.folder / "versions.json")
        self.topology = ConnectionTopology.load(self.path)
        if self.topology.system_id != system:
            raise ValueError("workspace system mismatch")
        self.state = InstallState.load(prefix / "install-state.json")
        if self.state.prefix_path != self.prefix:
            raise ValueError("operator installation mismatch")
        self.repo = self.state.source_repository
        self.units = assigned(self.topology)
        self.rpc = rpc
        self.data = read_object(self.meta) if self.meta.exists() else _empty()
        if (self.data.get("schema") != 1 or not _empty().keys() <= self.data.keys()
                or (self.meta.exists() and (self.data.get("repository") != self.repo
                                            or self.data.get("system") != self.system))
                or type(self.data.get("enabled")) is not bool
                or type(self.data.get("frozen", False)) is not bool):
            raise ValueError("unsupported tracking policy or repository changed")
        if self.data["branch"] is not None or self.data["enabled"]:
            validate_branch(self.data["branch"])
        for field in ("selected", "previous", "pending", "transaction", "frozen_pin"):
            record = self.data.get(field)
            if record is None:
                continue
            if (not isinstance(record, dict) or not isinstance(record.get("keys"), dict)
                    or any(not re.fullmatch("[a-f0-9]{64}", key) for key in record["keys"].values())
                    or (not (field in {"previous", "frozen_pin"} and record.get("sha") is None)
                        and not re.fullmatch("[a-f0-9]{40}", record.get("sha", "")))):
                raise ValueError(f"invalid {field} version receipt")
            if field == "frozen_pin" and (
                not self.data.get("frozen") or not record["keys"] or "sha" not in record
                or not isinstance(record.get("owners"), dict) or set(record["owners"]) != set(record["keys"])
                or not all(isinstance(value, str) and value for value in record["owners"].values())
            ):
                raise ValueError("invalid frozen deployment ownership")

    def save(self, **values):
        data = dict(self.data, repository=self.repo, system=self.system, **values)
        with workspace_write_lock(self.folder):
            if ConnectionTopology.load(self.path) != self.topology:
                raise ValueError("topology changed while preparing the update")
            write_release_index(self.meta, data)
        self.data = data

    def track(self, branch, enabled):
        if self.data["transaction"] or self.data["pending"]:
            raise ValueError("finish the existing update before changing policy")
        head = resolve_branch(self.repo, branch)
        self.save(branch=branch, enabled=enabled, branch_tip=head, frozen=False, frozen_pin=None, frozen_origin=None)
        self.enable_updates()
        return dict(system=self.system, branch=branch, head=head, enabled=enabled)

    def enable_updates(self):
        write_release_index(self.prefix / "maintenance/instance-updates.enabled", {"schema": 1})

    def freeze(self):
        if self.data["transaction"] or self.data["pending"]:
            raise ValueError("finish or discard the existing update before freezing")
        pin = self._frozen_pin()
        if not self.data.get("frozen") or "frozen_pin" not in self.data:
            selected = self.data["selected"]
            if selected:
                guard_lifecycle(self.path, self.topology, stopping=False)
                pin = dict(sha=selected["sha"], keys=selected["keys"], owners=self._owners())
            # A legacy registration has no verified revision yet. Its active
            # pins are protected by the registry until the first explicit
            # switch inspects every host. Freeze itself stays local.
            self.save(frozen=True, enabled=False, frozen_pin=pin,
                      frozen_origin=None if pin else digest(self.topology.to_dict()))
        self.enable_updates()
        return dict(system=self.system, status="frozen", branch=self.data["branch"], sha=pin and pin["sha"])

    def _owners(self):
        return {item.name: item.unit.install_uuid for item in self.units}

    def _frozen_pin(self):
        pin = self.data.get("frozen_pin")
        if pin and pin["owners"] != self._owners():
            raise ValueError("frozen deployment installation changed")
        origin = self.data.get("frozen_origin")
        if not pin and origin and origin != digest(self.topology.to_dict()):
            raise ValueError("legacy topology changed since freeze")
        return pin

    def versions(self):
        frozen = self.data.get("frozen_pin")
        running = None
        local = [item for item in self.units if item.host.local and item.unit.install_mode == "container"]
        if len(local) == 1 and Path(local[0].unit.install_root) == self.prefix:
            try:
                row = HostUpdate(self.prefix, self.system).snapshot()
                roles = [a.role for a in local[0].unit.assignments]
                if (row["uuid"] == local[0].unit.install_uuid and roles and
                        all(row["running"].get(role) == row["images"][role] for role in roles)
                        and re.fullmatch("git-[a-f0-9]{40}", row["revision"])):
                    running = row["revision"][4:]
            except Exception:
                # Policy inspection remains available offline and with Docker stopped.
                pass
        return {k: self.data.get(k) for k in
                ("branch", "enabled", "selected", "previous", "pending", "last_success", "last_error")} | {
            "system": self.system, "running": running, "frozen": self.data.get("frozen", False),
            "frozen_sha": frozen and frozen["sha"],
            "frozen_restore_available": bool(frozen and frozen["sha"] and frozen["owners"] == self._owners()
                                             and not self.data["transaction"] and not self.data["pending"]
                                             and not self.data.get("removal")),
            "rollback_available": bool((self.data["previous"] or {}).get("sha")),
            "removal_pending": bool(self.data.get("removal")),
            "recovery_required": bool(self.data["transaction"])}

    def discard(self):
        if self.data["transaction"]:
            raise ValueError("recover the interrupted deployment first")
        pending = self.data["pending"]
        if pending:
            fresh = self.inspect()
            for item in self.units:
                keep = {fresh[item.name]["key"]}
                previous = self.data["previous"]
                if previous and item.name in previous["keys"]:
                    keep.add(previous["keys"][item.name])
                self._finish(item, dict(pending, before=fresh), keep)
            self.save(pending=None)
        return {"system": self.system, "status": "discarded"}

    def inspect(self, sha=None, *, reuse=None, robot=None):
        pins = selected_keys(self.topology)
        return {item.name: self._inspect_one(item, pins, sha, reuse, robot) for item in self.units}

    def _inspect_one(self, item, pins, sha=None, reuse=None, robot=None):
        unit = item.unit
        if item.host.local and (Path(unit.install_root) != self.prefix or
                                Path(unit.bin_dir) != self.state.bin_path):
            raise ValueError("local unit is not this operator installation")
        if not unit.install_uuid or (unit.install_mode == "container" and (
                not unit.project or not pins.get(item.name))):
            raise ValueError(f"{item.name}: enroll the installation first")
        query = {"op": "inspect"}
        if sha is not None:
            query["sha"] = sha
        if reuse is not None:
            query["reuse"] = reuse[item.name]
        if robot is not None:
            query["robot_id"] = robot
        try:
            row = self.rpc(item, self.system, query)
        except Exception as exc:
            raise RuntimeError(f"{item.name}: cannot read installation state: {exc}") from exc
        if (row["version"] != 1 or row["mode"] != unit.install_mode
                or row["root"] != unit.install_root or row["repository"] != self.repo
                or (unit.install_uuid and unit.install_uuid != row["uuid"])
                or (unit.project and unit.project != row.get("project"))):
            raise ValueError(f"{item.name}: installation or repository mismatch")
        if not row.get("blocked"):
            if (row["security"] != self.topology.security_profile
                    or row["endpoints"] != {a.role: a.endpoint_id for a in unit.assignments}):
                raise ValueError(f"{item.name}: endpoint or security mismatch")
            if pins.get(item.name) and pins[item.name] != row["key"]:
                raise ValueError(f"{item.name}: topology and host pins differ")
            selected = self.data.get("selected")
            if selected and selected["keys"].get(item.name) != row["key"]:
                raise ValueError(f"{item.name}: selected version differs from host")
            # A version switch preserves the registered DDS configuration.
            domain = row.get("domain")
            if unit.install_mode == "native":
                dds = row.get("dds")
                domain = dds.get("domain_id") if isinstance(dds, dict) else None
            if type(domain) is not int or domain != self.topology.dds_graph.domain_id:
                return dict(row, blocked="registered DDS domain does not match the saved topology")
        return row

    def host_versions(self):
        """Probe saved units on request. A failed peer never hides the other units."""
        pins = selected_keys(self.topology)
        selected = self.data.get("selected") or {}
        views = {}
        for item in self.units:
            roles = {a.role for a in item.unit.assignments}
            view = dict(state="unknown", registered=None, running=None, running_roles=[])
            views[item.name] = view
            try:
                row = self._inspect_one(item, pins)
                if row.get("blocked") or row.get("fence"):
                    view["state"] = "blocked"
                    continue
                revision = row["revision"]
                if not re.fullmatch(r"(?:git-[0-9a-f]{40}|sha256-[0-9a-f]{64})", revision):
                    continue
                if selected and (revision != "git-" + selected["sha"]
                                 or row["generation"] != selected["generations"][item.name]):
                    view["state"] = "blocked"
                    continue
                view["registered"] = revision
                if row["active"] is False and not row.get("running"):
                    view["state"] = "stopped"
                elif row["active"] is True:
                    if item.unit.install_mode == "native":
                        if row.get("owner") != self.system:
                            continue
                        live = roles
                    else:
                        live = roles.intersection(row["running"])
                        if not live or any(not re.fullmatch(r"sha256:[0-9a-f]{64}", row["running"][role])
                                           or row["running"][role] != row["images"][role] for role in live):
                            continue
                    view.update(state="running" if roles == live else "partial", running=revision,
                                running_roles=sorted(live))
            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                # Do not echo remote error output, paths, or credentials into the browser.
                continue
        return views

    def _authority(self, rows):
        if self.topology.security_profile != "sros2":
            return ""
        active = read_object(self.prefix / "authority" / self.system / "active.json")["generation"]
        if not isinstance(active, str) or not active:
            raise ValueError("no active Authority generation")
        previous = self.data.get("selected") or {}
        generations = {name: row["generation"] for name, row in rows.items()}
        if set(generations.values()) != {active} and (
                active != previous.get("authority") or generations != previous.get("generations")):
            raise ValueError("registered security generations do not match the operator Authority")
        return active

    def _selected(self, candidate, generations, **fields):
        if self.data.get("creating"):
            fields.update(creating=None, enabled=self.data["branch"] is not None)
        if candidate["action"] == "update":
            fields["branch_tip"] = candidate["sha"]
        self.save(selected=dict(candidate, generations=generations,
                                target_digest=digest(self.topology.to_dict())),
                  pending=None, last_success=datetime.now(timezone.utc).isoformat(), last_error=None, **fields)

    def _invoke(self, item, tx, op, **fields):
        old = tx["before"][item.name]
        if op in {"prepare", "select", "restore"}:
            print(f"[{self.system}] {item.name} {op} {tx['sha'][:12]}", file=sys.stderr, flush=True)
        return self.rpc(item, self.system, dict(
            op=op, uuid=old["uuid"], job=tx["job"], sha=tx["sha"],
            fingerprint=old["fingerprint"], robot_id=tx["robot_id"], **fields))

    def _finish(self, item, job, keep):
        # The host atomically replaces the entire per-system retention set,
        # including on discard and confirmed-transaction recovery.
        frozen = self._frozen_pin()
        if frozen:
            keep.add(frozen["keys"][item.name])
        self._invoke(item, job, "finish", keep=sorted(keep))

    def _finalize(self, tx):
        for item in self.units:
            self._finish(item, tx, {tx["keys"][item.name], tx["before"][item.name]["key"]})
        for item in self.units:
            self._invoke(item, tx, "unlock")
        self.save(transaction=None)

    def recover(self):
        tx = self.data["transaction"]
        if not tx:
            raise ValueError("no interrupted deployment")
        original = ConnectionTopology.from_dict(tx["topology"])
        if (original.system_id != self.system or digest(original.to_dict()) != tx["original"]
                or digest(repin(original, tx["keys"]).to_dict()) != tx["target"]
                or digest(self.topology.to_dict()) not in {tx["original"], tx["target"]}):
            raise ValueError("topology changed outside the transaction; recovery blocked")
        if tx["phase"] == "confirmed":
            if digest(self.topology.to_dict()) != tx["target"]:
                raise ValueError("confirmed topology mismatch")
            for name, row in self.inspect().items():
                if (row.get("blocked") or row["key"] != tx["keys"][name]
                        or row["revision"] != "git-" + tx["sha"]):
                    raise ValueError(f"{name}: confirmed deployment mismatch")
            self._finalize(tx)
            return {"status": "confirmed"}
        if tx["phase"] != "switching":
            raise ValueError("unknown deployment phase")
        for item in reversed(self.units):
            self._invoke(item, tx, "restore")
        original.save(self.path, version_transaction=True)
        self.topology = original
        for item in self.units:
            self._invoke(item, tx, "unlock")
        self.save(transaction=None)
        return {"status": "restored", "job": tx["job"]}

    def _apply(self, candidate, before):
        if ConnectionTopology.load(self.path) != self.topology:
            raise ValueError("topology changed while preparing the update")
        target = repin(self.topology, candidate["keys"])
        tx = dict(candidate, phase="switching", before=before, topology=self.topology.to_dict(),
                  original=digest(self.topology.to_dict()), target=digest(target.to_dict()))
        self.save(transaction=tx)
        try:
            for item in self.units:
                self._invoke(item, tx, "lock", key=tx["keys"][item.name])
            generations = {}
            for item in self.units:
                readback = self._invoke(item, tx, "select")
                if (readback["key"] != tx["keys"][item.name]
                        or readback["revision"] != "git-" + tx["sha"]
                        or readback["uuid"] != before[item.name]["uuid"] or readback["active"] is not False):
                    raise RuntimeError(f"{item.name}: selection readback mismatch")
                generations[item.name] = readback["generation"]
                if bool(readback["generation"]) != bool(candidate["authority"]):
                    raise RuntimeError(f"{item.name}: security readback mismatch")
            target.save(self.path, version_transaction=True)
            self.topology = target
            previous = _deployment_pin(before)
            self._selected(candidate, generations, transaction=dict(tx, phase="confirmed"), previous=previous)
        except BaseException:
            # A failed fsync can follow a successful rename. Read the durable decision again.
            self.data = read_object(self.meta)
            self.topology = ConnectionTopology.load(self.path)
            self.recover()
            raise
        self._finalize(tx)
        return dict(status="selected", system=self.system, sha=tx["sha"], keys=tx["keys"])

    def run(self, action, value=None, *, plan=False, review=None, initial_sha=None):
        if self.data.get("frozen") and action == "update":
            return dict(status="skipped", system=self.system, reason="frozen")
        if self.data["transaction"]:
            raise ValueError(f"interrupted deployment; run elesim recover-update {self.system}")
        pending = self.data["pending"]
        previous = self.data["previous"]
        frozen = self._frozen_pin()
        reuse = {}
        rewritten = False
        if initial_sha is not None:
            if (self.data["selected"] or not re.fullmatch("[a-f0-9]{40}", initial_sha)
                    or (pending and (pending["sha"] != initial_sha or pending["action"] != action))):
                raise ValueError("invalid initial version")
            sha = initial_sha
        elif (pending and action == pending["action"]
                and (action == "update" or (action == "overwrite" and value == pending.get("input")))):
            sha = pending["sha"]
            print(f"Resuming prepared revision {sha}; no new ref lookup.", file=sys.stderr)
        elif action == "rollback":
            if not previous or not previous.get("sha"):
                raise ValueError("no previous verified Git deployment")
            sha, reuse = previous["sha"], previous["keys"]
        elif action == "overwrite":
            # Only an exact frozen SHA is unambiguous offline. Abbreviated
            # hashes always go through the repository's uniqueness check.
            if frozen and isinstance(value, str) and value.lower() == frozen["sha"]:
                sha = frozen["sha"]
            else:
                sha = resolve_commit(self.repo, value)
        elif action == "update":
            if not self.data["branch"]:
                raise ValueError(f"legacy pin; first run elesim track {self.system} --branch <name>")
            sha = resolve_branch(self.repo, self.data["branch"])
            tip = self.data.get("branch_tip")
            rewritten = bool(tip and tip != sha and not is_descendant(self.repo, tip, sha))
        else:
            raise ValueError("unsupported update action")
        if pending and (pending["sha"] != sha or pending["action"] != action):
            raise ValueError(f"another target is pending: {pending['sha']}; finish or discard it first")
        if action == "rollback" and set(reuse) != {u.name for u in self.units}:
            raise ValueError("previous deployment does not cover every installation")
        if pending:
            # Keep the original preparation path even across a manager upgrade.
            reuse = pending.get("reuse", reuse)
        elif action == "overwrite" and frozen and sha == frozen["sha"]:
            reuse = frozen["keys"]
        elif (action in {"update", "overwrite"} and previous and previous["sha"] == sha
              and self.data["selected"] and all(u.unit.install_mode == "container" for u in self.units)
              and set(previous["keys"]) == {u.name for u in self.units}):
            # The origin has already resolved the ref. Verify the protected previous
            # releases on every host before skipping checkout, publish and warmup.
            reuse = previous["keys"]
        robot = next((a.endpoint_id for h in self.topology.hosts for a in h.assignments if a.role == "robot"), "")
        topology_digest = digest(self.topology.to_dict())
        if pending and pending["topology_digest"] != topology_digest:
            raise ValueError("pending deployment topology changed")
        before = self.inspect(sha, reuse=reuse or None, robot=robot)
        blocked = [name for name, row in before.items() if row.get("blocked")
                   or row.get("fence") or type(row.get("active")) is not bool]
        authority = None
        baseline = {}
        if not blocked:
            authority = self._authority(before)
            baseline = {k: [v["uuid"], v["key"], v["fingerprint"]] for k, v in before.items()}
            if pending and (pending["baseline"] != baseline or pending["authority"] != authority):
                raise ValueError("host configuration changed since preparation; discard the pending version first")
        report = dict(system=self.system, action=action, sha=sha, units=before, branch=self.data["branch"],
                      pending=pending and pending["sha"], non_fast_forward=rewritten, authority=authority,
                      blocked=blocked, running=[k for k, v in before.items() if v.get("active") is True],
                      changes=[k for k, v in before.items() if v.get("revision") != "git-" + sha
                               or (reuse and v.get("key") != reuse[k])])
        stamp = digest(dict(report=report, topology=topology_digest, policy=self.data, value=value))
        if plan:
            return dict(status="plan", review=stamp, **report)
        if review is not None and review != stamp:
            raise ValueError("review expired; source, policy, topology or host state changed")
        if rewritten:
            raise ValueError("branch history changed; review the plan and explicitly track the branch again")
        if blocked:
            name = blocked[0]
            raise ValueError(f"{name}: {before[name].get('blocked') or 'unknown status or unresolved operation'}")
        if (not pending and not report["changes"] and self.data["selected"]
                and self.data["selected"]["sha"] == sha
                and self.data["selected"]["target_digest"] == topology_digest
                and self.data["selected"]["generations"] == {k: v["generation"] for k, v in before.items()}
                and self.data["selected"]["authority"] == authority):
            if action == "update" and self.data.get("branch_tip") != sha:
                self.save(branch_tip=sha)
            return dict(status="unchanged", system=self.system, sha=sha)
        candidate = pending or dict(sha=sha, input=value, job=uuid.uuid4().hex, action=action, keys={}, reuse=reuse,
                                    robot_id=robot, topology_digest=topology_digest,
                                    baseline=baseline, authority=authority)
        if self.data.get("frozen") and not frozen:
            pin = dict(_deployment_pin(before), owners=self._owners())
            self.save(pending=candidate, frozen_pin=pin, frozen_origin=None)
        elif not pending:
            self.save(pending=candidate)
        for item in self.units:
            receipt = self._invoke(item, dict(candidate, before=before), "prepare", reuse=reuse.get(item.name, ""))
            if (receipt.get("revision") != "git-" + sha or not re.fullmatch("[a-f0-9]{64}", receipt["key"])
                    or receipt["key"] != candidate["keys"].get(item.name, receipt["key"])
                    or receipt["key"] != reuse.get(item.name, receipt["key"])):
                raise ValueError(f"{item.name}: candidate revision or release key mismatch")
            candidate["keys"][item.name] = receipt["key"]
            self.save(pending=candidate)
        fresh = self.inspect(sha, reuse=reuse or None, robot=robot)
        if any(fresh[k].get("blocked") or fresh[k].get("fence") or type(fresh[k].get("active")) is not bool
               or fresh[k]["fingerprint"] != v["fingerprint"] or fresh[k]["uuid"] != v["uuid"]
               for k, v in before.items()) or self._authority(fresh) != authority:
            raise ValueError("host configuration changed while preparing")
        if all(fresh[k]["key"] == key for k, key in candidate["keys"].items()):
            self.discard()
            self._selected(candidate, {k: v["generation"] for k, v in fresh.items()})
            return dict(status="unchanged", system=self.system, sha=sha)
        if any(r["active"] for r in fresh.values()):
            return dict(status="pending", sha=sha, system=self.system)
        return self._apply(candidate, fresh)



def _parser():
    parser = argparse.ArgumentParser(prog="elesim")
    parser.add_argument("--prefix", type=Path, required=True, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("update", "overwrite", "track", "rollback", "versions", "recover-update",
                   "discard-update", "create", "freeze", "remove", "up", "down", "status", "_version-host"):
        sub = commands.add_parser(action)
        if action == "update":
            sub.add_argument("system", nargs="?")
        else:
            sub.add_argument("system")
        if action in {"overwrite", "_version-host"}:
            sub.add_argument("value")
        if action == "versions":
            sub.add_argument("--hosts", action="store_true", help="Inspect registered and running versions on each saved host")
        if action in {"update", "overwrite", "rollback"}:
            mode = sub.add_mutually_exclusive_group()
            mode.add_argument("--plan", action="store_true")
            mode.add_argument("--review", help=argparse.SUPPRESS)
        if action == "create":
            sub.add_argument("--from", dest="source", required=True)
            sub.add_argument("--without-robot", action="store_true")
            ref = sub.add_mutually_exclusive_group(required=True)
            ref.add_argument("--branch")
            ref.add_argument("--commit")
        if action == "remove":
            sub.add_argument("--all-hosts", action="store_true", required=True)
        if action == "track":
            sub.add_argument("--branch", required=True)
            sub.add_argument("--exclude-from-all", action="store_true")
    return parser


def _execute(args, system):
    from .connections import ConnectionDeploymentRunner, _SCOPED_TERMINAL_STATUSES
    if args.action == "create":
        from .instance_workspace import create
        return create(args)
    co = Coordinator(args.prefix, system)
    if args.action == "versions":
        if getattr(args, "hosts", False):
            return {"system": system, "hosts": co.host_versions()}
        return co.versions()
    if args.system is None and not co.data["enabled"]:
        reason = "frozen" if co.data.get("frozen") else "legacy or excluded"
        return {"system": system, "status": "skipped", "reason": reason}
    if co.data.get("removal") and args.action != "remove":
        raise ValueError("interrupted removal; repeat remove --all-hosts")
    if co.data.get("creating") and args.action not in {"down", "status", "recover-update", "discard-update", "remove"}:
        raise ValueError("instance creation incomplete; repeat the original create command")
    runner = ConnectionDeploymentRunner(args.prefix / "authority", topology_state_path=co.path,
                                        local_install_root=args.prefix, local_bin_dir=co.state.bin_path)
    if args.action in {"up", "down", "status"}:
        if not co.meta.exists():
            raise ValueError("use the existing per-host instance command for a legacy registration")
        if args.action == "status":
            return runner.runtime_status(co.topology)
        guard_lifecycle(co.path, co.topology, stopping=args.action == "down")
        with redirect_stdout(sys.stderr):
            runner(co.topology, "start" if args.action == "up" else "stop",
                   lambda text: print(text, file=sys.stderr, flush=True))
        return dict(system=system, status="started" if args.action == "up" else "stopped")
    if getattr(args, "plan", False):
        journal = secure_absolute(args.prefix / "authority" / system / "transactions/latest.json")
        if journal.exists():
            payload = read_object(journal)
            runner._validate_scoped_journal(payload, co.topology)
            if payload.get("status") not in _SCOPED_TERMINAL_STATUSES:
                raise RuntimeError("unresolved scoped transaction journal; run scoped recover first")
        return co.run(args.action, getattr(args, "value", None), plan=True)
    lock = runner._acquire_scoped_transaction_lock(co.topology)
    try:
        co = Coordinator(args.prefix, system)
        runner._refuse_unresolved_scoped_journal(co.topology)
        if args.action == "remove":
            from .instance_workspace import remove
            return remove(co)
        if co.data.get("removal"):
            raise ValueError("interrupted removal; repeat remove --all-hosts")
        if args.action == "freeze":
            return co.freeze()
        if args.action == "recover-update":
            return co.recover()
        if args.action == "discard-update":
            return co.discard()
        if args.action == "track":
            return co.track(args.branch, not args.exclude_from_all)
        if args.system is None and not co.data["enabled"]:
            return {"system": system, "status": "skipped", "reason": "legacy or excluded"}
        try:
            return co.run(args.action, getattr(args, "value", None), review=args.review)
        except Exception as exc:
            # Persist a bounded, non-secret category. Never persist SSH output or URLs.
            if co.meta.exists() and (not args.review or co.data["pending"]) and not co.data["transaction"]:
                co.save(last_error=f"{args.action}: {type(exc).__name__}")
            raise
    finally:
        runner._release_scoped_transaction_lock(lock)


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        prefix = secure_absolute(args.prefix)
        if args.action == "_version-host":
            if len(args.value) > 16384:
                raise ValueError("oversized version request")
            request = json.loads(base64.b64decode(args.value, altchars=b"-_", validate=True))
            with redirect_stdout(sys.stderr):
                result = HostUpdate(prefix, args.system).execute(request)
            print("ELESIM: " + json.dumps(result, sort_keys=True))
            return 0
        if getattr(args, "review", None) is not None and (
                args.system is None or not re.fullmatch("[a-f0-9]{64}", args.review)):
            raise ValueError("review requires one instance and its exact plan digest")
        if args.system is not None:
            validate_system_id(args.system)
            systems = [args.system]
        else:
            if args.plan:
                print(json.dumps(dict(status="plan", action="update", scope="installation",
                                      changes=["installation"], instances=[])), flush=True)
            connections = secure_absolute(prefix / "connections")
            # The tracking marker can outlive the last versioned workspace.
            if not any(connections.glob("*/versions.json")):
                return 0
            systems = sorted(p.parent.name for p in connections.glob("*/topology.json"))
        if not systems:
            raise ValueError("no saved operator topology")
        failed = False
        for system in systems:
            try:
                print(json.dumps(_execute(args, system), sort_keys=True), flush=True)
            except Exception as exc:
                print(f"[{system}] {exc}", file=sys.stderr)
                failed = True
        return int(failed)
    except Exception as exc:
        print(f"version request failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
