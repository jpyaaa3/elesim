"""Host-side, installation-scoped version selection. No service start or device I/O."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from dataclasses import replace

from ._security_storage import secure_absolute, validate_system_id
from .instance_security import stage_instance_security, validate_instance_security_generation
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
            _, _, self.runtime = _load_instance_runtime(self.prefix / "install-state.json")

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
            if self._docker("info", "--format", "{{.ID}}") != self.owner.docker.engine_id:
                raise ValueError("Docker Engine mismatch")
            for role, image in release.image_ids.items():
                meta, = json.loads(self._docker("image", "inspect", image))
                labels = meta["Config"]["Labels"] or {}
                if (meta["Id"] != image or labels.get("io.elesim.install_uuid") != self.owner.install_uuid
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

    def snapshot(self, *, verify: bool = False) -> dict:
        common = dict(version=1, uuid=self.owner.install_uuid, repository=self.state.source_repository,
                      mode=self.state.install_mode, root=str(self.prefix))
        if self.native:
            from .native_update import execute_native
            return execute_native(self, {"op": "inspect"})
        inst = self.instance()
        release = self._release(inst.release_key, verify=verify)
        if self._docker("info", "--format", "{{.ID}}") != self.owner.docker.engine_id:
            raise ValueError("Docker Engine mismatch")
        rows = self._docker("ps", "-a", "--filter", "label=io.elesim.install_uuid=" + self.owner.install_uuid,
                            "--format", '{{.State}}|{{.Label "io.elesim.system_id"}}')
        running = []
        for line in rows.splitlines():
            state, system = line.split("|", 1)
            if state not in {"created", "exited", "dead", "running", "restarting", "paused", "removing"}:
                raise ValueError("unknown Docker container state")
            if state not in {"created", "exited"} and system:
                running.append(system)
        return dict(common, key=inst.release_key, revision=release.source_revision,
                    generation=inst.security_generation, active=self.system in running,
                    occupied=bool(running), fingerprint=_state_digest(self.root, inst),
                    endpoints={e.role: e.endpoint_id for e in inst.endpoints},
                    project=self.owner.docker.project, security=inst.security_profile,
                    fence=read_object(self.fence)["job"] if self.fence.exists() else "")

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
                checkout_source(self.state.source_repository, sha, source)
                write_release_index(path / "checkout.json", {"sha": sha, "digest": runtime_data_digest(source)})
            elif read_object(path / "checkout.json") != {"sha": sha, "digest": runtime_data_digest(source)}:
                raise ValueError("incomplete or changed candidate checkout")
            key = publish_candidate(self.prefix, source, sha, job,
                                    warm_system=None if current["occupied"] else self.system)
        self._release(key, sha, verify=True)
        retain_job(self.prefix, job, [current["key"], key])
        write_release_index(receipt, {"system": self.system, "sha": sha, "key": key})
        source = secure_absolute(path / "source")
        if source.is_dir() and read_object(path / "checkout.json") == {
                "sha": sha, "digest": runtime_data_digest(source)}:
            shutil.rmtree(source)
        return key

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
        if op == "inspect":
            return self.snapshot()
        if request["uuid"] != self.owner.install_uuid:
            raise ValueError("installation changed")
        job = _hex(request["job"], 32)
        sha = _hex(request["sha"], 40)
        if op == "prepare":
            current = self.snapshot()
            if current["fence"] or current["fingerprint"] != request["fingerprint"]:
                raise ValueError("instance changed or in recovery")
            key = self.prepare(job, sha, current, request.get("reuse", ""))
            return {"key": key, "revision": "git-" + sha}
        from .instance_publication import retain_releases
        if op == "finish":
            keep = [_hex(k, 64) for k in request["keep"]]
            if self.instance().release_key not in keep:
                raise ValueError("cannot release active pin")
            retain_releases(self.prefix, self.system, keep, job_id=job)
            return {"retained": keep}
        with self.runtime._locks(self.system):
            if op == "unlock":
                if self.fence.exists():
                    if read_object(self.fence)["job"] != job:
                        raise ValueError("another update owns this instance")
                    self.fence.unlink()
                return {"released": True}
            current = self.snapshot()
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
                self._release(key, sha, verify=True)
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
