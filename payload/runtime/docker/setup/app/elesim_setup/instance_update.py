"""Host-side, installation-scoped version selection. No service start or device I/O."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, replace

from ._security_storage import secure_absolute, validate_system_id
from .instance_security import stage_instance_security, validate_instance_security_generation
from .instance_identity import instance_container_name, service_key
from .instances import InstanceState
from .ownership import OwnershipManifest
from .releases import load_release, runtime_data_digest, write_release_index
from .source_target import checkout_source
from .state import InstallState


def read_object(path: Path) -> dict:
    secure_absolute(path)
    if not path.is_file() or path.stat().st_size > 1048576:
        raise ValueError(f"missing or oversized metadata: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data


def digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _hex(value: str, length: int) -> str:
    if not isinstance(value, str) or not re.fullmatch(f"[a-f0-9]{{{length}}}", value):
        raise ValueError(f"expected {length} lowercase hex characters")
    return value


def _state_digest(root: Path, instance: InstanceState) -> str:
    files = {}
    for endpoint in instance.endpoints:
        config = secure_absolute(root / "endpoints" / endpoint.endpoint_id / "config")
        if not config.is_dir():
            raise ValueError("endpoint configuration missing")
        for path in config.rglob("*"):
            if path.is_symlink():
                raise ValueError("unsafe endpoint config")
            if path.is_file():
                files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest([instance.to_dict(), files])


class HostUpdate:
    """The SSH peer supplies immutable identifiers, never source paths or shell commands."""

    def __init__(self, prefix: Path, system: str):
        validate_system_id(system)
        self.prefix = secure_absolute(prefix)
        self.system = system
        self.state = InstallState.load(secure_absolute(self.prefix / "install-state.json"))
        self.owner = OwnershipManifest.load(secure_absolute(self.prefix / "install-ownership.json"))
        if self.state.prefix_path != self.prefix or self.owner.prefix_path != self.prefix:
            raise ValueError("installation prefix mismatch")
        self.native = self.state.install_mode == "native"
        self.root = self.prefix / "instances" / system
        self.fence = secure_absolute(self.root.parent / ".locks" / (system + ".update"))
        self.jobs = self.prefix / "maintenance" / "updates"
        if not self.native:
            from .cli import _load_instance_runtime
            state, owner, self.runtime = _load_instance_runtime(self.prefix / "install-state.json")
            if state != self.state or owner != self.owner:
                raise ValueError("installation changed while loading")

    def _identity(self) -> dict:
        return dict(version=1, uuid=self.owner.install_uuid, repository=self.state.source_repository,
                    mode=self.state.install_mode, root=str(self.prefix), project=self.owner.docker.project)

    def _check_installation(self) -> None:
        """Long SSH jobs may have waited across an installation refresh."""
        owner = OwnershipManifest.load(secure_absolute(self.prefix / "install-ownership.json"))
        if (owner.install_uuid != self.owner.install_uuid or owner.prefix_path != self.prefix
                or Path(owner.bin_dir) != self.state.bin_path or not owner.docker
                or owner.docker.project != self.owner.docker.project
                or owner.docker.context != self.owner.docker.context
                or owner.docker.context != self.state.container_network.docker_context
                or owner.docker.engine_id != self.state.container_network.docker_engine_id
                or owner.docker.engine_id != self.owner.docker.engine_id
                or InstallState.load(secure_absolute(self.prefix / "install-state.json")) != self.state):
            raise ValueError("installation changed")
        if self._docker("info", "--format", "{{.ID}}") != self.owner.docker.engine_id:
            raise ValueError("Docker Engine mismatch")

    def _docker(self, *args: str) -> str:
        return subprocess.run(
            ["docker", "--context", self.owner.docker.context, *args], text=True, timeout=30,
            check=True, capture_output=True, env={k: v for k, v in os.environ.items() if k != "DOCKER_HOST"},
        ).stdout.strip()

    def _release(self, key: str, sha: str = "", *, verify: bool = False):
        root = self.prefix / "releases" / _hex(key, 64)
        release = load_release(root)
        if release.install_uuid != self.owner.install_uuid or (sha and release.source_revision != "git-" + sha):
            raise ValueError("release source or ownership mismatch")
        if verify:
            if runtime_data_digest(root / "data") != release.runtime_data_digest:
                raise ValueError("release data digest mismatch")
            self._check_installation()
            for role, image in release.image_ids.items():
                try:
                    meta, = json.loads(self._docker("image", "inspect", image))
                except (subprocess.SubprocessError, ValueError) as exc:
                    raise ValueError(f"cannot verify {role} image {image}") from exc
                labels = meta["Config"]["Labels"] or {}
                if (meta["Id"] != image or labels.get("io.elesim.install_uuid") != self.owner.install_uuid
                        or labels.get("com.docker.compose.project") != self.owner.docker.project
                        or f"{meta.get('Os')}/{meta.get('Architecture')}" != release.platform
                        or labels.get("io.elesim.build_fingerprint") != release.build_fingerprints[role]):
                    raise ValueError(f"unverified image for {role}")
        return release

    def instance(self) -> InstanceState:
        current = InstanceState.from_dict(read_object(self.root / "state.json"))
        if current.system_id != self.system:
            raise ValueError("instance system mismatch")
        if current.security_profile == "sros2":
            expected = self.root / "security/generations" / current.security_generation
            if (self.root / "security/current").resolve(strict=True) != expected:
                raise ValueError("security generation changed")
            validate_instance_security_generation(expected, self.owner.install_uuid, current)
        return current

    def _activity(self, instance: InstanceState) -> tuple[dict, bool]:
        rows = self._docker("ps", "-a", "--no-trunc", "--filter",
                            "label=io.elesim.install_uuid=" + self.owner.install_uuid,
                            "--format", '{{.ID}}|{{.State}}|{{.Label "io.elesim.system_id"}}')
        occupied, running = False, {}
        endpoints = {e.endpoint_id: e.role for e in instance.endpoints}
        if instance.turn.mode == "managed":
            endpoints["coturn"] = "sim"
        for line in rows.splitlines():
            identity, state, system = line.split("|", 2)
            if state not in {"created", "exited", "dead", "running", "restarting", "paused", "removing"}:
                raise ValueError("unknown Docker container state")
            if state in {"created", "exited"} or not system:
                continue
            occupied = True
            if system != self.system:
                continue
            if state != "running":
                raise ValueError("instance containers are not in a stable running or stopped state")
            # Docker ps prints a mutable tag. Inspect the actual container ID,
            # and keep all container environment/credential fields off the RPC.
            record, = json.loads(self._docker("container", "inspect", _hex(identity, 64)))
            labels = record["Config"]["Labels"]
            endpoint = labels.get("io.elesim.endpoint_id")
            role = endpoints.get(endpoint)
            if (not role or record["Id"] != identity
                    or labels.get("io.elesim.install_uuid") != self.owner.install_uuid
                    or labels.get("io.elesim.system_id") != self.system
                    or labels.get("com.docker.compose.project") != self.owner.docker.project
                    or labels.get("com.docker.compose.service") != service_key(system, endpoint)
                    or labels.get("io.elesim.role") != role
                    or record["Name"] != "/" + instance_container_name(
                        self.owner.install_uuid, system, role, endpoint, install_name=self.runtime.install_name,
                        naming=self.runtime.container_naming)):
                raise ValueError("unverified active instance container")
            name = "coturn" if endpoint == "coturn" else role
            if name in running or not re.fullmatch(r"sha256:[0-9a-f]{64}", record["Image"]):
                raise ValueError("invalid active instance image")
            running[name] = record["Image"]
        return running, occupied

    def snapshot(self, *, verify: bool = False) -> dict:
        if self.native:
            from .native_update import execute_native
            return execute_native(self, {"op": "inspect"})
        inst = self.instance()
        release = self._release(inst.release_key, verify=verify)
        if not verify:
            self._check_installation()
        running, occupied = self._activity(inst)
        return dict(self._identity(), key=inst.release_key, revision=release.source_revision,
                    generation=inst.security_generation, active=bool(running), running=running,
                    images=release.image_ids, platform=release.platform,
                    compute=asdict(inst.compute), role_compute={r: asdict(c) for r, c in inst.role_compute.items()},
                    viewer=inst.viewer, turn_mode=inst.turn.mode, has_turn_urls=bool(inst.turn_urls),
                    domain=inst.domain_id,
                    occupied=occupied, fingerprint=_state_digest(self.root, inst),
                    endpoints={e.role: e.endpoint_id for e in inst.endpoints},
                    security=inst.security_profile,
                    fence=read_object(self.fence)["job"] if self.fence.exists() else "")

    def _inspect(self, request: dict) -> dict:
        row = dict(self._identity(), active=None)
        check = "current release"
        try:
            row = self.snapshot()
            self._release(row["key"], verify=True)
            if any(role != "coturn" and row["images"].get(role) != image
                   for role, image in row["running"].items()):
                raise ValueError("active images do not match the selected release")
            if request.get("reuse"):
                check = "rollback release"
                previous = self._release(request["reuse"], _hex(request["sha"], 40), verify=True)
                if previous.platform != row["platform"]:
                    raise ValueError("platform mismatch")
            if "robot_id" in request:
                check = "generated configuration"
                self._check_rendered_config(self.instance(), request["robot_id"])
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            # Never send a Docker error payload, environment, or YAML excerpt to the operator.
            reason = str(exc) if type(exc) is ValueError and "\n" not in str(exc) else type(exc).__name__
            row["blocked"] = f"{check}: {reason[:240]}"
        return row

    @contextmanager
    def _job(self, job: str, sha: str, op: str):
        """Serialize late SSH retries with discard, without holding the lifecycle lock during checkout."""
        path = secure_absolute(self.jobs / job)
        path.mkdir(mode=0o700, exist_ok=True, parents=True)
        identity = dict(system=self.system, sha=sha, uuid=self.owner.install_uuid)
        with self.runtime._lock_file(self.fence.with_suffix(".prepare")), self.runtime._lock_file(path / ".lock"):
            self._check_installation()
            intent = path / "intent.json"
            if intent.exists():
                if read_object(intent) != identity:
                    raise ValueError("update job identity changed")
            else:
                receipt = path / "prepared.json"
                if receipt.exists():
                    saved = read_object(receipt)
                    if saved["system"] != self.system or saved["sha"] != sha:
                        raise ValueError("update job identity changed")
                write_release_index(intent, identity)
            closed = secure_absolute(path / "closed.json")
            if closed.exists() and op == "prepare":
                raise ValueError("update job is already closed")
            yield closed

    def prepare(self, job: str, sha: str, current: dict, reuse: str) -> str:
        from .instance_publication import publish_candidate, retain_job
        path = secure_absolute(self.jobs / job)
        receipt = path / "prepared.json"
        if receipt.exists():
            saved = read_object(receipt)
            if (saved["system"] != self.system or saved["sha"] != sha
                    or (reuse and saved["key"] != reuse)):
                raise ValueError("update job identity changed")
            key = saved["key"]
        elif reuse or current["revision"] == "git-" + sha:
            key = reuse or current["key"]
        else:
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
            source = path / "source"
            if not source.exists():
                print("[version] checkout", file=sys.stderr, flush=True)
                checkout_source(self.state.source_repository, sha, source)
                write_release_index(path / "checkout.json", {"sha": sha, "digest": runtime_data_digest(source)})
            elif read_object(path / "checkout.json") != {"sha": sha, "digest": runtime_data_digest(source)}:
                raise ValueError("incomplete or changed candidate checkout")
            key = publish_candidate(self.prefix, source, sha, job,
                                    warm_system=None if current["occupied"] else self.system,
                                    expected_uuid=self.owner.install_uuid, expected_state=self.state)
        release = self._release(key, sha, verify=True)
        if release.platform != current["platform"]:
            raise ValueError("candidate platform mismatch")
        retain_job(self.prefix, job, [current["key"], key])
        write_release_index(receipt, {"system": self.system, "sha": sha, "key": key})
        source = secure_absolute(path / "source")
        if source.is_dir() and read_object(path / "checkout.json") == {
                "sha": sha, "digest": runtime_data_digest(source)}:
            shutil.rmtree(source)
        return key

    def _prepare_or_finish(self, op: str, job: str, sha: str, request: dict) -> dict:
        from .instance_publication import retain_releases
        with self._job(job, sha, op) as closed:
            if op == "prepare":
                print("[version] verify", file=sys.stderr, flush=True)
                current = self.snapshot(verify=True)
                if current["fence"] or current["fingerprint"] != request["fingerprint"]:
                    raise ValueError("instance changed or in recovery")
                key = self.prepare(job, sha, current, request.get("reuse", ""))
                print("[version] ready", file=sys.stderr, flush=True)
                return {"key": key, "revision": "git-" + sha}
            keep = sorted({_hex(k, 64) for k in request["keep"]})
            if closed.exists():
                if read_object(closed) != {"keep": keep}:
                    raise ValueError("inconsistent closed update job")
                return {"retained": keep}
            if self.instance().release_key not in keep:
                raise ValueError("cannot release active pin")
            retain_releases(self.prefix, self.system, keep, job_id=job)
            write_release_index(closed, {"keep": keep})
            return {"retained": keep}

    def _check_rendered_config(self, instance: InstanceState, robot_id: str) -> None:
        """Never silently discard field changes to a generated endpoint file."""
        from .instance_preparation import prepare_instance_services
        with tempfile.TemporaryDirectory(dir=self.prefix / "maintenance") as tmp:
            prepare_instance_services(
                self.state, self.owner.install_uuid, instance, self._release(instance.release_key),
                output_prefix=Path(tmp), robot_id=robot_id or None,
                install_name=self.runtime.install_name, container_naming=self.runtime.container_naming,
            )
            if _state_digest(Path(tmp) / "instances" / self.system, instance) != _state_digest(self.root, instance):
                raise ValueError("generated endpoint config differs from installed files; preserve local edits first")

    def _removal_paths(self, instance: InstanceState) -> list[Path]:
        """Validate everything that the original unregister transaction will retire."""
        from .uninstall import _mount_points
        if any(path.is_relative_to(self.root) for path in _mount_points()):
            raise ValueError("refusing to remove an instance containing a mount")
        if {p.name for p in self.root.iterdir()} - {"state.json", "bin", "endpoints", "security", "secrets", "logs"}:
            raise ValueError("unknown instance data; refusing removal")
        endpoints = self.root / "endpoints"
        if {p.name for p in endpoints.iterdir()} != {e.endpoint_id for e in instance.endpoints}:
            raise ValueError("unknown endpoint data; refusing removal")
        caches = []
        for endpoint in endpoints.iterdir():
            for child in endpoint.iterdir():
                if child.name not in {"config", "cache", "pilot-state"} or not child.is_dir():
                    raise ValueError("unknown endpoint data; refusing removal")
                if child.name != "config":
                    caches.append(child)
        def fail(error):
            raise error
        for root in (endpoints, self.root / "bin"):
            if root.is_symlink() or not root.is_dir():
                raise ValueError("unsafe instance removal path")
            for path, directories, files in os.walk(root, onerror=fail, followlinks=False):
                for name in directories + files:
                    mode = (Path(path) / name).lstat().st_mode
                    if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                        raise ValueError("unsafe instance removal entry")
        secure_absolute(self.prefix / "cache/removed-instances" / self.system)
        return caches

    @contextmanager
    def _preserve_caches(self, paths: list[Path], archive: Path):
        if not paths:
            yield
            return
        archive.mkdir(mode=0o700, parents=True, exist_ok=True)
        moved = {}
        try:
            for original in paths:
                saved = secure_absolute(archive / original.relative_to(self.root / "endpoints"))
                if saved.exists():
                    raise ValueError("removal archive collision")
                saved.parent.mkdir(mode=0o700, exist_ok=True)
                original.rename(saved)
                moved[original] = saved
            yield
        except BaseException:
            # Preserve a concurrent winner, never overwrite a recreated cache.
            for original, saved in moved.items():
                if not os.path.lexists(original) and original.parent.is_dir():
                    saved.rename(secure_absolute(original))
            raise

    @staticmethod
    def _file_id(path: Path) -> list[int]:
        info = secure_absolute(path).stat()
        return [info.st_dev, info.st_ino]

    def _removal_caches(self, archive: Path, expected: dict, live: list[Path]) -> None:
        # A hard disconnect can leave a subset of directories already moved.
        # Accept each original inode in exactly one place, never a replacement.
        endpoints = self.root / "endpoints"
        current = {str(path.relative_to(endpoints)) for path in live}
        if not current <= expected.keys():
            raise ValueError("new caches since removal preflight")
        for relative, identity in expected.items():
            if not re.fullmatch(r"[a-z][a-z0-9_-]{0,62}/(?:cache|pilot-state)", relative):
                raise ValueError("invalid removal archive entry")
            saved = secure_absolute(archive / relative)
            if (relative in current) == saved.exists():
                raise ValueError("missing or duplicated removal cache")
            path = saved if saved.exists() else endpoints / relative
            if not path.is_dir() or self._file_id(path) != identity:
                raise ValueError("removal cache identity changed")

    def _remove(self, request: dict, *, check_only: bool) -> dict:
        import yaml
        from .image_cleanup import read_update_retention
        from .instance_remove import _lease, _read_target, _verify_and_remove_containers
        boundary = self.owner.docker
        identity = dict(system=self.system, uuid=self.owner.install_uuid,
                        key=_hex(request["key"], 64), fingerprint=_hex(request["fingerprint"], 64))
        job = _hex(request["job"], 32) if "job" in request else digest(identity)
        with self.runtime._lock_file(self.fence.with_suffix(".prepare")), _lease(
                self.prefix, self.system, self.owner.install_uuid, rpc_job=digest([job, identity])) as token:
            self._check_installation()
            receipt = secure_absolute(self.prefix / "maintenance/instance-removals" / self.system / (job + ".json"))
            intent = read_object(receipt) if receipt.exists() else None
            state = secure_absolute(self.root / "state.json")
            if intent == identity:
                if state.exists():
                    raise ValueError("removal receipt conflicts with a registration")
                return {"ready": True} if check_only else {"removed": True}
            if intent is not None and (intent.get("intent") != identity or intent.get("job") != job):
                raise ValueError("removal receipt identity mismatch")
            retention = self.prefix / "maintenance/instance-retention" / self.system / "retention.json"
            retained = sorted(read_update_retention(retention, self.owner.install_uuid, self.system))
            archive = secure_absolute(self.prefix / "cache/removed-instances" / self.system / job)
            compose = secure_absolute(self.prefix / "containers/compose.instances.yaml")
            if not compose.is_file():
                raise ValueError("missing scoped Compose file")
            containers = dict(prefix=self.prefix, system=self.system, install_uuid=self.owner.install_uuid,
                              project=boundary.project, context=boundary.context, engine=boundary.engine_id,
                              compose=compose, stopped_only=True)
            if state.exists():
                current = self.snapshot(verify=True)
                if (current["active"] or current["fence"] or current["key"] != identity["key"]
                        or current["fingerprint"] != identity["fingerprint"]):
                    raise ValueError("instance running or changed since removal preflight")
                registrations = self.runtime._read_instances()
                self.runtime._check_runtime_owned_trees(registrations)
                caches = self._removal_paths(registrations[self.system])
                target = list(_read_target(self.prefix, self.system))
                if intent is None:
                    if archive.exists():
                        raise ValueError("untracked removal archive")
                    intent = dict(intent=identity, job=job, state=self._file_id(state),
                                  target=target, retained=retained,
                                  caches={str(p.relative_to(self.root / "endpoints")): self._file_id(p)
                                          for p in caches})
                elif (intent["target"] != target or intent["retained"] != retained
                      or intent["state"] != self._file_id(state)):
                    raise ValueError("registration changed during removal")
                self._removal_caches(archive, intent["caches"], caches)
                if check_only:
                    _verify_and_remove_containers(**containers, target=target, check_only=True)
                    return {"ready": True}
                # Commit intent before the first destructive operation. A lost
                # acknowledgement after registry commit must remain retryable.
                write_release_index(receipt, intent)
                _verify_and_remove_containers(**containers, target=target)
                with self._preserve_caches(caches, archive):
                    self.runtime.remove(self.system, host_lease=token)
            if intent is None or state.exists() or self.system in self.runtime._read_instances():
                raise ValueError("cannot verify committed registration removal")
            services = yaml.safe_load(compose.read_bytes())["services"]
            if (not isinstance(services, dict) or not intent["target"]
                    or any(service_key(self.system, t["endpoint_id"]) in services for t in intent["target"])):
                raise ValueError("registration remains in Compose after removal")
            _verify_and_remove_containers(**containers, target=intent["target"],
                                          check_only=True, require_absent=True)
            self._removal_caches(archive, intent["caches"], [])
            if retained and retained != intent["retained"]:
                raise ValueError("retention changed during removal")
            if check_only:
                return {"ready": True}
            if retained:
                retention.unlink()
            write_release_index(receipt, identity)
            return {"removed": True}

    def _select(self, instance: InstanceState, desired: InstanceState, job: str, robot_id: str) -> None:
        release = self._release(desired.release_key, verify=True)
        with tempfile.TemporaryDirectory(dir=self.prefix / "maintenance") as tmp:
            security = None
            if desired.security_profile == "sros2":
                generations = self.root / "security/generations"
                existing = generations / desired.security_generation
                if existing.exists():
                    security = existing
                else:
                    apps = generations / instance.security_generation / "apps"
                    # The enrolled generation has an instance manifest, not an Authority bundle.
                    # Revalidate and stage only its exact role views, without issuing new keys.
                    validate_instance_security_generation(apps.parent, self.owner.install_uuid, instance)
                    views = {}
                    for endpoint in instance.endpoints:
                        view = Path(tmp) / "views" / endpoint.role / "keystore"
                        shutil.copytree(apps / endpoint.role / "keystore", view, symlinks=True)
                        views[endpoint.role] = view
                    security = stage_instance_security(Path(tmp), self.owner.install_uuid, desired,
                                                       desired.security_generation, views)
            self.runtime.replace(desired, release, security_result=security, robot_id=robot_id or None,
                                 update_job=job)
        if self.instance() != desired:
            raise RuntimeError("selected release readback failed")

    def execute(self, request: dict) -> dict:
        op = request["op"]
        if self.native:
            from .native_update import execute_native
            return execute_native(self, request)
        if op == "inventory":
            self._check_installation()
            registrations = self.runtime._read_instances()
            domains = {name: inst.domain_id for name, inst in registrations.items()}
            reserved = [p.name for p in self.root.parent.iterdir()
                        if p.name != ".locks" and p.name not in registrations] if self.root.parent.exists() else []
            return dict(self._identity(), instances=sorted(domains), domains=sorted(set(domains.values())),
                        registrations=domains, reserved=sorted(reserved))
        if op == "inspect":
            return self._inspect(request)
        if request["uuid"] != self.owner.install_uuid:
            raise ValueError("installation changed")
        if op in {"remove-check", "remove"}:
            return self._remove(request, check_only=op == "remove-check")
        job = _hex(request["job"], 32)
        sha = _hex(request["sha"], 40)
        if op in {"prepare", "finish"}:
            return self._prepare_or_finish(op, job, sha, request)
        with self.runtime._locks(self.system):
            if op == "unlock":
                if self.fence.exists():
                    if read_object(self.fence)["job"] != job:
                        raise ValueError("another update owns this instance")
                    self.fence.unlink()
                return {"released": True}
            current = self.snapshot(verify=op == "lock")
            if not current["fence"] and op == "restore" and current["fingerprint"] == request["fingerprint"]:
                return {"restored": True}
            if current["active"] or current["fence"] not in ("", job):
                raise RuntimeError("instance busy")
            if op == "lock":
                if current["fingerprint"] != request["fingerprint"]:
                    raise ValueError("instance changed during update")
                before = self.instance()
                self._check_rendered_config(before, request.get("robot_id", ""))
                key = _hex(request["key"], 64)
                if self._release(key, sha, verify=True).platform != current["platform"]:
                    raise ValueError("candidate platform mismatch")
                generation = "g-" + job if before.security_generation else ""
                target = replace(before, release_key=key, security_generation=generation)
                record = dict(job=job, before=before.to_dict(), target=target.to_dict(),
                              fingerprint=current["fingerprint"], sha=sha)
                if current["fence"] and read_object(self.fence) != record:
                    raise ValueError("conflicting update intent")
                write_release_index(self.fence, record)
                return {"locked": job}
            if op not in {"select", "restore"}:
                raise ValueError("unsupported update phase")
            fence = read_object(self.fence)
            if fence["job"] != job or fence["sha"] != sha:
                raise ValueError("unexpected update transaction")
            before, target = (InstanceState.from_dict(fence[k]) for k in ("before", "target"))
            instance = self.instance()
            desired = before if op == "restore" else target
            if instance not in (before, target):
                raise ValueError("unrecognized instance during deployment")
            if instance == before and current["fingerprint"] != fence["fingerprint"]:
                raise ValueError("configuration changed after preparation")
        if instance != desired:
            if op == "restore":
                self._check_rendered_config(instance, request.get("robot_id", ""))
            self._select(instance, desired, job, request.get("robot_id", ""))
        result = self.snapshot(verify=True)
        if op == "restore" and result["fingerprint"] != fence["fingerprint"]:
            raise ValueError("restored endpoint configuration does not match the previous version")
        return result
