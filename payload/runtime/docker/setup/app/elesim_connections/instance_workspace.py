"""Stopped-only creation and removal of explicitly named operator workspaces."""
from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import uuid

from elesim_setup._security_storage import secure_absolute, validate_system_id
from elesim_setup.instance_update import digest
from elesim_setup.source_target import resolve_branch, resolve_commit
from elesim_setup.state import ComputeSettings

from .connection_manager import ConnectionTopology, workspace_write_lock
from .instance_update import Coordinator, assigned, selected_keys


@dataclass(frozen=True)
class Placement:
    compute: ComputeSettings
    roles: dict[str, ComputeSettings]
    viewer: bool

    @classmethod
    def load(cls, unit, row):
        if row["turn_mode"] != "none" or row["has_turn_urls"]:
            raise ValueError("configure a separate TURN allocation before cloning a relay deployment")
        if type(row["viewer"]) is not bool or not set(row["role_compute"]) <= set(unit.roles):
            raise ValueError("invalid saved placement")
        return cls(ComputeSettings(**row["compute"]).validate(),
                   {k: ComputeSettings(**v).validate() for k, v in row["role_compute"].items()},
                   row["viewer"])

    def apply(self, instance):
        return replace(instance, compute=self.compute, role_compute=self.roles, viewer=self.viewer)


def _containers(source, without_robot):
    hosts = []
    for host in source.hosts:
        if host.robot_units and not without_robot:
            raise ValueError("Robot requires separate enrollment; use --without-robot for a simulation")
        if host.runtime_units:
            hosts.append(replace(host, units=host.runtime_units))
    return replace(source, hosts=tuple(hosts)).validate()


def _derive(topology, system, domains):
    # Keep low DDS domains available across Linux and Windows ephemeral port defaults.
    domain = next((i for i in range(1, 102) if i not in domains), None)
    if domain is None:
        raise ValueError("no free DDS domain in 1..101")
    hosts = []
    for host in topology.hosts:
        units = []
        for unit in host.units:
            cards = tuple(replace(a, endpoint_id=f"{a.role}-{system}") for a in unit.assignments)
            units.append(replace(unit, assignments=cards))
        hosts.append(replace(host, units=tuple(units)))
    result = replace(topology, system_id=system, hosts=tuple(hosts),
                     dds_graph=replace(topology.dds_graph, domain_id=domain)).validate()
    if ({a.endpoint_id for h in result.hosts for a in h.assignments}
            & {a.endpoint_id for h in topology.hosts for a in h.assignments}):
        raise ValueError("chosen name would reuse a source endpoint")
    return result


def _inspect_source(source, topology, system, *, resume=None):
    registrations = set()
    placements = {}
    domains = {source.topology.dds_graph.domain_id}
    pins = selected_keys(topology)
    for item in assigned(topology):
        unit = item.unit
        if item.host.local and (Path(unit.install_root) != source.prefix or
                                Path(unit.bin_dir) != source.state.bin_path):
            raise ValueError("source installation does not match operator")
        inventory = source.rpc(item, system, {"op": "inventory"})
        row = source.rpc(item, source.system, {"op": "inspect"})
        for result in (inventory, row):
            if (result.get("version") != 1 or result.get("mode") != "container"
                    or not unit.install_uuid or result.get("uuid") != unit.install_uuid
                    or not unit.project or result.get("project") != unit.project
                    or result.get("root") != unit.install_root or result.get("repository") != source.repo):
                raise ValueError(f"{item.name}: source installation changed")
        if (row.get("blocked") or row.get("fence") or row.get("key") != pins[item.name]
                or row["domain"] != source.topology.dds_graph.domain_id
                or row["security"] != source.topology.security_profile
                or row["endpoints"] != {a.role: a.endpoint_id for a in unit.assignments}):
            raise ValueError(f"{item.name}: source registration incomplete or changed")
        if system in inventory["instances"]:
            if not resume or inventory["registrations"][system] != resume.dds_graph.domain_id:
                raise ValueError(f"{item.name}: destination already in use")
            registrations.add(item.name)
        elif system in inventory["reserved"] and not resume:
            raise ValueError(f"{item.name}: destination contains unmanaged data")
        domains.update(domain for key, domain in inventory["registrations"].items() if key != system)
        placements[item.name] = Placement.load(unit, row)
    return placements, domains, registrations


def create(args):
    from .connections import ConnectionDeploymentRunner
    validate_system_id(args.source)
    validate_system_id(args.system)
    source = Coordinator(args.prefix, args.source)
    if source.data["transaction"] or source.data.get("removal"):
        raise ValueError("resolve the source transaction first")
    topology = _containers(source.topology, args.without_robot)
    folder = secure_absolute(source.folder.parent / args.system)
    authority = secure_absolute(args.prefix / "authority" / args.system)
    spec = dict(source=args.source, branch=args.branch, commit=args.commit,
                without_robot=args.without_robot, original=digest(topology.to_dict()))
    path = folder / "topology.json"
    existing = None
    if folder.exists():
        co = Coordinator(args.prefix, args.system)
        intent = co.data.get("creating") or {}
        if (intent.get("request") != spec or intent.get("target") != digest(co.topology.to_dict())
                or co.data.get("transaction") or co.data.get("removal")):
            raise ValueError("destination workspace already exists or does not match the initial request")
        existing, sha = co.topology, intent["sha"]
    elif authority.exists():
        raise ValueError("destination Authority already exists")
    else:
        sha = resolve_branch(source.repo, args.branch) if args.branch is not None else resolve_commit(
            source.repo, args.commit)
    placements, domains, registrations = _inspect_source(source, topology, args.system, resume=existing)
    issuer = _issuer(source, authority) if topology.security_profile == "sros2" else None
    with workspace_write_lock(folder.parent):
        if source.topology != ConnectionTopology.load(source.path):
            raise ValueError("source workspace changed during preparation")
        for other in folder.parent.glob("*/topology.json"):
            if other != path:
                domains.add(ConnectionTopology.load(other).dds_graph.domain_id)
        if existing is None:
            if authority.exists() or folder.exists():
                raise ValueError("workspace changed during preparation")
            target = _derive(topology, args.system, domains)
            folder.mkdir(mode=0o700)
            target.save(path)
            co = Coordinator(args.prefix, args.system)
            co.save(branch=args.branch, enabled=False, branch_tip=sha if args.branch else None,
                    creating=dict(request=spec, sha=sha, target=digest(target.to_dict())))
        else:
            target = existing
            if target.dds_graph.domain_id in domains:
                raise ValueError("reserved DDS domain was taken while offline")
    # Provision new enclaves and render defaults without copying endpoint files,
    # authority material, sockets, or paths to operator-owned credentials.
    runner = ConnectionDeploymentRunner(authority.parent, topology_state_path=path,
                                        local_install_root=args.prefix, local_bin_dir=source.state.bin_path,
                                        new_placements=placements, issuer_command=issuer)
    if registrations:
        if registrations != set(placements):
            raise ValueError("partial registration; recover the connection transaction first")
        journal = runner._load_scoped_journal(target)
        if not journal or journal.get("status") != "completed":
            raise ValueError("unconfirmed registration; recover the connection transaction first")
    else:
        with redirect_stdout(sys.stderr):
            target = runner(target, "provision" if target.security_profile == "sros2" else "deploy",
                            lambda message: print(message, file=sys.stderr, flush=True))
    lock = runner._acquire_scoped_transaction_lock(target)
    try:
        co = Coordinator(args.prefix, args.system)
        if co.topology != target or co.data.get("creating", {}).get("sha") != sha:
            raise ValueError("destination workspace changed during registration")
        runner._refuse_unresolved_scoped_journal(target)
        result = co.run("update" if args.branch else "overwrite", args.commit, initial_sha=sha)
        co.enable_updates()
        return dict(result, source=args.source, domain=target.dds_graph.domain_id, branch=args.branch)
    finally:
        runner._release_scoped_transaction_lock(lock)


def remove(co):
    if co.data["transaction"] or co.data["pending"]:
        raise ValueError("finish, recover or discard the existing update first")
    if any(item.unit.install_mode != "container" for item in co.units):
        raise ValueError("Robot deregistration requires local administrator review")
    tx = co.data.get("removal")
    if not tx:
        rows = co.inspect()
        if any(r.get("blocked") or r.get("fence") or r.get("active") is not False for r in rows.values()):
            raise ValueError("stop all assigned roles and resolve host errors before removal")
        tx = dict(job=uuid.uuid4().hex, topology=digest(co.topology.to_dict()), done=[],
                  units={k: {f: v[f] for f in ("uuid", "key", "fingerprint")} for k, v in rows.items()})
    if (tx["topology"] != digest(co.topology.to_dict())
            or set(tx["units"]) != {item.name for item in co.units}):
        raise ValueError("removal topology changed")
    items = sorted(co.units, key=lambda item: item.host.local)
    for op in ("remove-check", "remove"):
        for item in items:
            if item.name in tx["done"]:
                continue
            result = co.rpc(item, co.system, dict(tx["units"][item.name], op=op, job=tx["job"]))
            if result.get("ready" if op == "remove-check" else "removed") is not True:
                raise ValueError(f"{item.name}: removal receipt missing")
            if op == "remove":
                tx["done"].append(item.name)
                co.save(removal=tx)
        if op == "remove-check":
            co.save(removal=tx)
    # Preserve the operator's history, credentials and Authority outside the active list.
    archive = secure_absolute(co.prefix / "maintenance/removed-instances" / co.system / tx["job"])
    archive.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with workspace_write_lock(co.folder):
        if archive.exists() or ConnectionTopology.load(co.path) != co.topology:
            raise ValueError("removal archive collision or topology changed")
        co.folder.rename(archive)
    return dict(system=co.system, status="removed", archive=str(archive))


def _issuer(source, authority):
    """Run only the ROS security CLI in the installation's pinned tools image."""
    import os
    import re
    import subprocess
    import yaml
    from elesim_setup.instance_publication import _inspect
    from elesim_setup.instance_update import HostUpdate

    host = HostUpdate(source.prefix, source.system)
    host._check_installation()
    boundary = host.owner.docker
    compose = secure_absolute(Path(boundary.compose_file))
    if not compose.is_relative_to(source.prefix):
        raise ValueError("tools manifest outside installation")
    service = yaml.safe_load(compose.read_text())["services"]["manager"]
    labels = service["build"]["labels"]
    image = service["image"]
    if (not image.startswith("elesim/tools:") or image not in boundary.local_images
            or labels["com.docker.compose.project"] != boundary.project
            or labels["io.elesim.install_uuid"] != host.owner.install_uuid
            or not re.fullmatch("[a-f0-9]{64}", labels["io.elesim.build_fingerprint"])):
        raise ValueError("tools image is not managed by this installation")
    record = _inspect(boundary, image, labels)
    if record is None:
        raise ValueError("install the verified connection manager tools first")

    def issue(command):
        if (len(command) < 6 or command[0] != "env" or not re.fullmatch("ROS_DOMAIN_ID=[0-9]+", command[1])
                or tuple(command[2:4]) != ("ros2", "security")
                or {"create_keystore": 6, "create_enclave": 7, "create_permission": 8}.get(command[4]) != len(command)):
            raise ValueError("unsupported security operation")
        key = secure_absolute(Path(command[5]))
        if not key.is_relative_to(authority / ".staging") or key.name != "keystore":
            raise ValueError("keystore must belong to the new Authority")
        mount = key.parent
        volumes = ["--volume", f"{mount}:{mount}:rw"]
        if command[4] == "create_permission":
            policy = secure_absolute(Path(command[-1]))
            if not policy.is_file() or not policy.name.endswith(".policy.xml"):
                raise ValueError("invalid role permission input")
            volumes += ["--volume", f"{policy}:{policy}:ro"]
        host._check_installation()
        args = ["docker", "--context", boundary.context, "run", "--rm", "--pull=never",
                "--network=none", "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop=ALL",
                "--security-opt=no-new-privileges", "--label", "io.elesim.install_uuid=" + host.owner.install_uuid,
                "--label", "io.elesim.operation=authority", *volumes, record["Id"],
                "env", "HOME=/tmp", "PYTHONPATH=/usr/lib/python3/dist-packages:/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages",
                *command[1:]]
        result = subprocess.run(args, timeout=120, capture_output=True, text=True,
                                env={k: v for k, v in os.environ.items() if k != "DOCKER_HOST"})
        if result.returncode:
            raise RuntimeError(f"security {command[4]} failed: {result.stderr[-400:]}")
    return issue
