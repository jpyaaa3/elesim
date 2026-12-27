"""Operator-owned source policy and restartable, multi-install version changes."""
from __future__ import annotations

import argparse
import base64
from contextlib import redirect_stdout
import json
from dataclasses import dataclass, replace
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
from .secure_deployment import ParamikoConnector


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
    if version.get("transaction"):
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
        return HostUpdate(Path(item.unit.install_root), system).execute(request)
    if not item.host.ssh:
        raise ValueError(f"{item.name}: SSH enrollment required")
    token = base64.urlsafe_b64encode(json.dumps(request).encode()).decode()
    command = (str(Path(item.unit.bin_dir) / "elesim"), "_version-host", system, token)
    with ParamikoConnector(command_timeout_s=7200 if request["op"] == "prepare" else 120).connect(
        item.host.ssh
    ) as session:
        if request["op"] == "prepare":
            # Docker and native builds can fill the SSH stderr window before stdout is ready.
            result = session.run_streaming(command, output=lambda *_: None, check=False)
        else:
            result = session.run(command, check=False)
    if result.exit_status:
        raise RuntimeError(f"{item.name}: {request['op']} failed: {result.stderr[-600:]}")
    rows = [line[8:] for line in result.stdout.splitlines() if line.startswith("ELESIM: ")]
    if len(rows) != 1:
        raise ValueError(f"{item.name}: missing host update receipt")
    return json.loads(rows[0])


def reuse_selection(path, topology, plans, authority, *, rpc=call):
    """Reuse the enrolled role views only for the deployment that bound them."""
    if path is None or not path.with_name("versions.json").exists():
        return False
    policy = read_object(path.with_name("versions.json"))
    selected = policy.get("selected")
    if not selected:
        return False
    if policy.get("transaction") or policy.get("system") != topology.system_id:
        raise ValueError("version transition in progress or workspace changed")
    matched = (selected.get("target_digest") == digest(topology.to_dict())
               and selected.get("authority") == authority and authority is not None)
    for host, unit, instance, release, previous, _ in plans:
        name = Unit(host, unit).name
        matched = matched and (
            previous is not None and previous.release_key == selected["keys"].get(name)
            and release.source_revision == "git-" + selected["sha"]
            and previous.security_generation == selected["generations"].get(name)
            and previous == replace(instance, security_generation=previous.security_generation))
    for item in assigned(topology):
        if item.unit.install_mode != "native":
            continue
        if not matched:
            raise ValueError("registered Robot topology or runtime options changed; review before starting")
        row = rpc(item, topology.system_id, {"op": "check-start"})
        if (row.get("blocked") or row.get("fence") or row["active"] is not False
                or row["uuid"] != item.unit.install_uuid or row["key"] != selected["keys"][item.name]
                or row["revision"] != "git-" + selected["sha"]
                or row["generation"] != selected["generations"][item.name]):
            raise ValueError("native deployment no longer matches selected version")
    return matched


def _empty():
    return dict(schema=1, branch=None, enabled=False, selected=None, previous=None,
                pending=None, transaction=None)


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
                or type(self.data.get("enabled")) is not bool):
            raise ValueError("unsupported tracking policy or repository changed")
        if self.data["branch"] is not None or self.data["enabled"]:
            validate_branch(self.data["branch"])
        for field in ("selected", "previous", "pending", "transaction"):
            record = self.data[field]
            if record is None:
                continue
            if (not isinstance(record, dict) or not isinstance(record.get("keys"), dict)
                    or any(not re.fullmatch("[a-f0-9]{64}", key) for key in record["keys"].values())
                    or (not (field == "previous" and record.get("sha") is None)
                        and not re.fullmatch("[a-f0-9]{40}", record.get("sha", "")))):
                raise ValueError(f"invalid {field} version receipt")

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
        write_release_index(self.prefix / "maintenance/instance-updates.enabled", {"schema": 1})
        self.save(branch=branch, enabled=enabled, branch_tip=head)
        return dict(system=self.system, branch=branch, head=head, enabled=enabled)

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
                self._invoke(item, dict(pending, before=fresh), "finish", keep=sorted(keep))
            self.save(pending=None)
        return {"system": self.system, "status": "discarded"}

    def inspect(self, sha=None):
        result = {}
        pins = selected_keys(self.topology)
        for item in self.units:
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
            result[item.name] = row
        return result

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
        if candidate["action"] == "update":
            fields["branch_tip"] = candidate["sha"]
        self.save(selected=dict(candidate, generations=generations,
                                target_digest=digest(self.topology.to_dict())),
                  pending=None, **fields)

    def _invoke(self, item, tx, op, **fields):
        old = tx["before"][item.name]
        if op in {"prepare", "select", "restore"}:
            print(f"[{self.system}] {item.name} {op} {tx['sha'][:12]}", file=sys.stderr, flush=True)
        return self.rpc(item, self.system, dict(
            op=op, uuid=old["uuid"], job=tx["job"], sha=tx["sha"],
            fingerprint=old["fingerprint"], robot_id=tx["robot_id"], **fields))

    def _finalize(self, tx):
        for item in self.units:
            self._invoke(item, tx, "finish", keep=[
                tx["keys"][item.name], tx["before"][item.name]["key"]])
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
            revisions = {r["revision"] for r in before.values()}
            previous = dict(keys={k: v["key"] for k, v in before.items()}, sha=None)
            if len(revisions) == 1 and re.fullmatch(r"git-[a-f0-9]{40}", next(iter(revisions))):
                previous["sha"] = next(iter(revisions))[4:]
            self._selected(candidate, generations, transaction=dict(tx, phase="confirmed"), previous=previous)
        except BaseException:
            # A failed fsync can follow a successful rename. Read the durable decision again.
            self.data = read_object(self.meta)
            self.topology = ConnectionTopology.load(self.path)
            self.recover()
            raise
        self._finalize(tx)
        return dict(status="selected", system=self.system, sha=tx["sha"], keys=tx["keys"])

    def run(self, action, value=None, *, plan=False):
        if self.data["transaction"]:
            raise ValueError(f"interrupted deployment; run elesim recover-update {self.system}")
        pending = self.data["pending"]
        previous = self.data["previous"]
        reuse = {}
        rewritten = False
        if (pending and action == pending["action"]
                and (action == "update" or (action == "overwrite" and value == pending.get("input")))):
            sha = pending["sha"]
            print(f"Resuming prepared revision {sha}; no new ref lookup.", file=sys.stderr)
        elif action == "rollback":
            if not previous or not previous.get("sha"):
                raise ValueError("no previous verified Git deployment")
            sha, reuse = previous["sha"], previous["keys"]
        elif action == "overwrite":
            sha = resolve_commit(self.repo, value)
        elif action == "update":
            if not self.data["branch"]:
                raise ValueError(f"legacy pin; first run elesim track {self.system} --branch <name>")
            sha = resolve_branch(self.repo, self.data["branch"])
            tip = self.data.get("branch_tip")
            rewritten = bool(tip and tip != sha and not is_descendant(self.repo, tip, sha))
        else:
            raise ValueError("unsupported update action")
        before = self.inspect(sha)
        report = dict(system=self.system, action=action, sha=sha, units=before, branch=self.data["branch"],
                      pending=pending and pending["sha"], non_fast_forward=rewritten)
        if plan:
            if not any(row.get("blocked") for row in before.values()):
                report["authority"] = self._authority(before)
            report["blocked"] = [name for name, row in before.items() if row.get("blocked")
                                 or row.get("fence") or type(row.get("active")) is not bool]
            report["running"] = [name for name, row in before.items() if row.get("active") is True]
            report["changes"] = [name for name, row in before.items() if row.get("revision") != "git-" + sha]
            return dict(status="plan", **report)
        if rewritten:
            raise ValueError("branch history changed; review the plan and explicitly track the branch again")
        for name, row in before.items():
            if row.get("blocked") or row.get("fence") or type(row.get("active")) is not bool:
                raise ValueError(f"{name}: {row.get('blocked') or 'unknown status or unresolved operation'}")
        if pending and (pending["sha"] != sha or pending["action"] != action):
            raise ValueError(f"another target is pending: {pending['sha']}; finish or discard it first")
        robot = next((a.endpoint_id for h in self.topology.hosts for a in h.assignments if a.role == "robot"), "")
        baseline = {k: [v["uuid"], v["key"], v["fingerprint"]] for k, v in before.items()}
        authority = self._authority(before)
        candidate = pending or dict(sha=sha, input=value, job=uuid.uuid4().hex, action=action, keys={},
                                    robot_id=robot, topology_digest=digest(self.topology.to_dict()),
                                    baseline=baseline, authority=authority)
        if candidate["topology_digest"] != digest(self.topology.to_dict()):
            raise ValueError("pending deployment topology changed")
        if candidate["baseline"] != baseline or candidate["authority"] != authority:
            raise ValueError("host configuration changed since preparation; discard the pending version first")
        if not pending:
            self.save(pending=candidate)
        for item in self.units:
            receipt = self._invoke(item, dict(candidate, before=before), "prepare", reuse=reuse.get(item.name, ""))
            if (receipt.get("revision") != "git-" + sha or not re.fullmatch("[a-f0-9]{64}", receipt["key"])
                    or receipt["key"] != candidate["keys"].get(item.name, receipt["key"])
                    or receipt["key"] != reuse.get(item.name, receipt["key"])):
                raise ValueError(f"{item.name}: candidate revision or release key mismatch")
            candidate["keys"][item.name] = receipt["key"]
            self.save(pending=candidate)
        fresh = self.inspect(sha)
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
                   "discard-update", "_version-host"):
        sub = commands.add_parser(action)
        if action == "update":
            sub.add_argument("system", nargs="?")
        else:
            sub.add_argument("system")
        if action in {"overwrite", "_version-host"}:
            sub.add_argument("value")
        if action in {"update", "overwrite", "rollback"}:
            sub.add_argument("--plan", action="store_true")
        if action == "track":
            sub.add_argument("--branch", required=True)
            sub.add_argument("--exclude-from-all", action="store_true")
    return parser


def _execute(args, system):
    from .connections import ConnectionDeploymentRunner
    co = Coordinator(args.prefix, system)
    if args.action == "versions":
        return {k: co.data[k] for k in ("branch", "enabled", "selected", "previous", "pending")} | {
            "system": system, "recovery_required": bool(co.data["transaction"])}
    if args.system is None and not co.data["enabled"]:
        return {"system": system, "status": "skipped", "reason": "legacy or excluded"}
    if getattr(args, "plan", False):
        return co.run(args.action, getattr(args, "value", None), plan=True)
    runner = ConnectionDeploymentRunner(args.prefix / "authority", topology_state_path=co.path,
                                        local_install_root=args.prefix, local_bin_dir=co.state.bin_path)
    lock = runner._acquire_scoped_transaction_lock(co.topology)
    try:
        co = Coordinator(args.prefix, system)
        runner._refuse_unresolved_scoped_journal(co.topology)
        if args.action == "recover-update":
            return co.recover()
        if args.action == "discard-update":
            return co.discard()
        if args.action == "track":
            return co.track(args.branch, not args.exclude_from_all)
        if args.system is None and not co.data["enabled"]:
            return {"system": system, "status": "skipped", "reason": "legacy or excluded"}
        return co.run(args.action, getattr(args, "value", None))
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
        if args.system is not None:
            validate_system_id(args.system)
            systems = [args.system]
        else:
            systems = sorted(p.parent.name for p in
                             secure_absolute(prefix / "connections").glob("*/topology.json"))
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
