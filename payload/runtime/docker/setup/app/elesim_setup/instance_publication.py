"""Build an instance candidate from a host-verified checkout.

The source is data for Docker builds only. The installed setup package supplies
all management code. This path does not rewrite the installation source, select
a pin, generate shared Compose, or run application services.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Iterable
import uuid

from .capabilities import require_payload_space
from .container_installer import ContainerInstaller, _reject_source_symlinks
from .demo_profile import require_standard_source
from .image_cleanup import (
    _docker, _record_available_releases, available_releases, retained_update_keys,
)
from .install_transaction import installation_lock
from .operation_lock import _safe_lock
from .ownership import OwnershipManifest, WrapperOwnership
from .release_publication import _strict_json, publish_from_evidence
from .releases import (
    _reject_symlinked_ancestors, list_releases, release_key, runtime_data_digest, write_release_index,
)
from .state import InstallState
from .source_target import validate_runtime_contract


def validate_hug_assets(source: Path) -> None:
    """Check Pilot's declared model bindings without importing the selected source."""
    import numpy as np

    data = source / "payload/data"
    pilot = source / "payload/runtime/docker/pilot/app/elesim_pilot"
    base = data / "policies/hug-d100"
    wide = data / "policies/hug-wide"

    def checked(path, expected):
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Pilot Hug model checksum mismatch: {path.name}")
        return content

    def declared(path, name):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        values = [s.value.value for s in tree.body if isinstance(s, ast.Assign)
                  and isinstance(s.value, ast.Constant) and len(s.targets) == 1
                  and isinstance(s.targets[0], ast.Name) and s.targets[0].id == name]
        if len(values) != 1:
            raise ValueError(f"unsupported Pilot model declaration: {name}")
        return values[0]

    raw = (base / "manifest.json").read_bytes()
    profile = hashlib.sha256(raw).hexdigest()
    model = json.loads(raw)
    if model.get("schema") != "elesim-hug-interpolation" or model.get("version") != 1:
        raise ValueError("unsupported Pilot Hug model")
    planning = data / "models/planning/zed-mini/arm.urdf"
    physics = data / "models/assemblies/zed-mini/robot.physics.urdf"
    upper = base / "upper-179.npz"
    if upper.is_file():
        # The stationary Sim replay has its own geometry. Never relabel the
        # shared Robot anchors as qualified for the upper assembly.
        checked(base / "manifest.json", "7ca28b2239f2eb77815d6da61a4ff897c83a90e155fca7804bf36e42a6541ad1")
        checked(planning, "a09a28b1349516f82f88bfdce921c7e9518b992ba4305e9a519517900e0dd567")
        checked(physics, "2172143399b624efd362b657c6cf19f74560d456e9d1f7fe727fcdb4492841e5")
        checked(upper, "702925f61c33003c46511ad9f4455c6e4c88426e01f80007ab50f801b5393174")
        replay = pilot / "reconstruction/hug.py"
        checked(planning, declared(replay, "UPPER_179_PLANNING"))
        with np.load(upper, allow_pickle=False) as archive:
            path = archive["commands"].astype("<f8")
            if (path.shape != (2206, 4) or not np.isfinite(path).all()
                    or hashlib.sha256(path.tobytes()).hexdigest() != declared(replay, "UPPER_179_COMMANDS")):
                raise ValueError("Pilot upper D100 #179 command mismatch")
    else:
        checked(planning, model["planning_urdf_sha256"])
        checked(physics, model["required_physics"]["model_sha256"])
    for name in ("anchors.npz", "kernel.js", "capture.json"):
        checked(base / name, model["files"][name])
    executor = pilot / "reconstruction"
    calibration = checked(executor / "robot_d100.json", declared(pilot / "robot_hug.py", "ROBOT_D100_SHA256"))
    if json.loads(calibration)["model"] != profile:
        raise ValueError("Robot D100 profile mismatch")
    index = json.loads(checked(wide / "manifest.json", declared(executor / "wide_hug.py", "MANIFEST_SHA256")))
    for diameter in range(50, 201, 5):
        if diameter == 100:
            continue
        layer = wide / f"d{diameter}.npz"
        checked(layer, index[str(diameter)])
        with np.load(layer, allow_pickle=False) as archive:
            if archive["diameter_mm"].item() != diameter or archive["profile"].item() != profile:
                raise ValueError(f"Pilot D{diameter} layer does not match the D100 profile")


def _job(prefix: Path, job_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("invalid instance update job")
    path = prefix / "maintenance/updates" / job_id
    _reject_symlinked_ancestors(path)
    return path


def _owner(prefix: Path) -> OwnershipManifest:
    if not prefix.is_absolute() or ".." in prefix.parts:
        raise ValueError("invalid installation prefix")
    path = prefix / "install-ownership.json"
    _reject_symlinked_ancestors(path)
    owner = OwnershipManifest.load(path)
    if (owner.prefix_path != prefix or owner.docker is None
            or not owner.docker.engine_id or not owner.docker.context
            or owner.docker.project == "elesim-runtime"):
        raise ValueError("instance publication requires an owned scoped installation")
    return owner


@contextmanager
def _locked(prefix: Path):
    owner = _owner(prefix)
    # Same order as the host update wrapper followed by installer refresh.
    lock = _safe_lock(prefix / "instances/.locks/install.lock")
    try:
        with installation_lock(prefix, Path(owner.bin_dir)):
            current = _owner(prefix)
            if (owner.install_uuid != current.install_uuid or owner.bin_dir != current.bin_dir
                    or owner.docker.engine_id != current.docker.engine_id):
                raise ValueError("installation changed before instance update")
            if _docker(current.docker.context, "info", "--format", "{{.ID}}").strip() != current.docker.engine_id:
                raise ValueError("Docker Engine identity changed")
            yield current
    finally:
        os.close(lock)


def _retain(root: Path, owner: OwnershipManifest, keys: set[str]) -> None:
    path = root / "retention.json"
    _reject_symlinked_ancestors(path)
    if not keys:
        path.unlink(missing_ok=True)
        return
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_release_index(path, {
        "schema_version": 1, "install_uuid": owner.install_uuid,
        "identity": root.name, "release_keys": sorted(keys),
    })


def _check_keys(prefix: Path, owner: OwnershipManifest, keys: set[str]) -> None:
    known = {release_key(m) for m in list_releases(prefix, install_uuid=owner.install_uuid)}
    retained_update_keys(prefix, owner, known)
    if not keys <= known:
        raise ValueError("cannot retain unknown instance releases")


def retain_job(prefix: Path, job: str, keys: Iterable[str]) -> None:
    """Protect both sides of a switch even while a host is unreachable."""
    root = _job(prefix, job)
    keys = set(keys)
    with _locked(prefix) as owner:
        _check_keys(prefix, owner, keys)
        _retain(root, owner, keys)


def retain_releases(
    prefix: Path, system: str, keys: Iterable[str], *, job_id: str | None = None,
) -> None:
    """Transfer candidate protection to the local system after a validated transition."""
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", system):
        raise ValueError("invalid instance name")
    job = _job(prefix, job_id) if job_id is not None else None
    keys = set(keys)
    with _locked(prefix) as owner:
        _check_keys(prefix, owner, keys)
        _retain(prefix / "maintenance/instance-retention" / system, owner, keys)
        if job is not None:
            _retain(job, owner, set())


def _inspect(boundary, image: str, labels: dict[str, str]) -> dict | None:
    try:
        raw = _docker(boundary.context, "image", "inspect", image)
    except subprocess.CalledProcessError as exc:
        if "No such image" in (exc.stderr or "") or "No such object" in (exc.stderr or ""):
            return None
        raise
    [record] = json.loads(raw)
    actual = record.get("Config", {}).get("Labels") or {}
    if any(actual.get(k) != v for k, v in labels.items()):
        raise ValueError(f"candidate image ownership or build fingerprint mismatch: {image}")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", record.get("Id", "")):
        raise ValueError(f"invalid Docker image identity: {image}")
    return record


def _build(owner: OwnershipManifest, workspace: Path, services: dict) -> None:
    # Run only the signed installation wrapper, so the private BuildKit builder
    # and its host-side space guard are the same as for an installation update.
    wrapper = Path(owner.bin_dir) / "elesim-compose"
    _reject_symlinked_ancestors(wrapper)
    if WrapperOwnership.from_path(wrapper) not in owner.wrappers:
        raise ValueError("installation Compose wrapper is unowned or changed")
    compose = workspace / "build.json"
    compose.write_text(json.dumps({
        "name": owner.docker.project, "services": services,
    }).replace("$", "$$"), encoding="utf-8")
    subprocess.run(
        [str(wrapper), "-f", str(compose), "build", *services],
        check=True, cwd=workspace, stdout=sys.stderr,
    )


def _evidence(installer: ContainerInstaller, owner: OwnershipManifest, workspace: Path) -> dict:
    boundary = owner.docker
    roles = installer.state.roles
    planned = {}
    images = {}
    previous = {}
    for role in roles:
        installer._register_role_image_reference(role)
        image = installer._image_name(role)
        build = {
            "context": str(workspace / "build" / role),
            "labels": installer._image_build_labels(image),
            "args": installer._compose_build_args(role),
        }
        images[role] = {"image": image, "build": build}
        record = _inspect(boundary, image, build["labels"])
        if record is None:
            planned[role] = images[role]
        else:
            previous[role] = record["Id"]
    if planned:
        print("[version] build", file=sys.stderr, flush=True)
        _build(owner, workspace, planned)
    platforms = set()
    evidence = {}
    for role, service in images.items():
        image = service["image"]
        record = _inspect(boundary, image, service["build"]["labels"])
        if not record or role in previous and record["Id"] != previous[role]:
            raise ValueError(f"missing or replaced instance image: {image}")
        platforms.add(f"{record['Os']}/{record['Architecture']}")
        evidence[role] = {
            "image_reference": image, "image_id": record["Id"],
            "install_uuid": owner.install_uuid, "project": boundary.project,
            "build_fingerprint": installer._image_fingerprints[role],
        }
    if len(platforms) != 1:
        raise ValueError("inconsistent instance image platforms")
    return {"schema_version": 1, "install_uuid": owner.install_uuid, "project": boundary.project,
            "platform": platforms.pop(), "roles": evidence}


def _warm(owner: OwnershipManifest, system: str, snapshot: Path, evidence: dict, path: Path) -> None:
    """Use only the selected system's GPU reservations, without its credentials."""
    boundary = owner.docker
    prefix = owner.prefix_path
    context = boundary.context
    if _docker(context, "ps", "-q", "--filter", f"label=io.elesim.install_uuid={owner.install_uuid}",
               "--filter", "label=io.elesim.system_id").strip():
        print("[update] cache warmup deferred while a system is running", file=sys.stderr)
        return
    compose = prefix / "containers/compose.instances.yaml"
    _reject_symlinked_ancestors(compose)
    services = json.loads(_docker(context, "compose", "-f", str(compose), "config", "--format", "json"))
    env = {**os.environ, "DOCKER_CONTEXT": context, "PYTHONPATH": str(prefix / "maintenance")}
    env.pop("DOCKER_HOST", None)
    env.pop("ELESIM_WARMUP_GPU", None)
    for service in services["services"].values():
        labels = service.get("labels", {})
        role = labels.get("io.elesim.role")
        if (labels.get("io.elesim.install_uuid") != owner.install_uuid
                or labels.get("io.elesim.system_id") != system or role not in {"sim", "pilot"}):
            continue
        image = evidence["roles"][role]["image_id"]
        options = dict(check=True, env=env, cwd=prefix / "maintenance", stdout=sys.stderr)
        command = [sys.executable, "-B", "-S", "-m"]
        if role == "sim":
            command.append("elesim_setup.sim_quadrants_install")
            subprocess.run([*command, "--numba", str(prefix), image], **options)
            args = [image]
        else:
            command.append("elesim_setup.pilot_curobo_install")
            args = [str(path), owner.install_uuid, boundary.project]
        subprocess.run([*command, str(prefix), str(snapshot), *args],
                       input=json.dumps({"services": {role: service}}), text=True, **options)


def publish_candidate(
    prefix: Path, source_root: Path, sha: str, job_id: str, *, warm_system: str | None = None,
    expected_uuid: str | None = None, expected_state: InstallState | None = None,
) -> str:
    """Publish from the trusted host's verified checkout, retaining the candidate.

    The caller must verify the source archive against the resolved SHA before
    entering. Only the fixed, job-private source directory is accepted here.
    """
    job = _job(prefix, job_id)
    if (not re.fullmatch(r"[0-9a-f]{40}", sha) or source_root != job / "source"
            or source_root.is_symlink() or not source_root.is_dir()):
        raise ValueError("invalid instance candidate source")
    if warm_system is not None and not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", warm_system):
        raise ValueError("invalid warmup system")
    with _locked(prefix) as owner:
        state_path = prefix / "install-state.json"
        _reject_symlinked_ancestors(state_path)
        state = InstallState.load(state_path)
        if ((expected_uuid is not None and owner.install_uuid != expected_uuid)
                or (expected_state is not None and state != expected_state)
                or state.prefix_path != prefix or state.bin_path != Path(owner.bin_dir)
                or state.container_network.docker_context != owner.docker.context
                or state.container_network.docker_engine_id != owner.docker.engine_id):
            raise ValueError("instance candidate installation mismatch")
        _reject_source_symlinks(source_root / "payload")
        if _strict_json(job / "checkout.json", "checkout receipt") != {
            "sha": sha, "digest": runtime_data_digest(source_root),
        }:
            raise ValueError("instance candidate no longer matches the verified checkout")
        require_standard_source(source_root)
        validate_runtime_contract(source_root, state.roles)
        require_payload_space(prefix, source_root / "payload", purpose="instance candidate")
        if "pilot" in state.roles:
            validate_hug_assets(source_root)
        workspace = job / ("build-" + uuid.uuid4().hex)
        workspace.mkdir(mode=0o700)
        try:
            revision = "git-" + sha
            write_release_index(workspace / "owner.json", {
                "install_uuid": owner.install_uuid, "engine_id": owner.docker.engine_id,
                "job_id": job_id, "source_revision": revision,
            })
            installer = ContainerInstaller(replace(state, source_root=str(source_root)))
            installer._install_uuid = owner.install_uuid
            installer._install_name = owner.docker.install_name
            installer._compose_project = owner.docker.project
            installer._scoped_namespace = True
            installer._build_root = workspace / "build"
            installer._validate_source()
            print("[version] snapshot", file=sys.stderr, flush=True)
            snapshot = workspace / "runtime-snapshot"
            installer._copy_runtime_snapshot(snapshot=snapshot)
            for role in state.roles:
                installer._write_role_context(role)
            installer._select_release_aliases(source_revision=revision, snapshot=snapshot)
            evidence = _evidence(installer, owner, workspace)
            path = workspace / "evidence.json"
            write_release_index(path, evidence)
            print("[version] publish", file=sys.stderr, flush=True)
            published = publish_from_evidence(
                state, owner, source_revision=revision, candidate_job=job_id,
                runtime_snapshot=snapshot, evidence_path=path,
            )
            key = published.release_key
            _retain(job, owner, {key})
            available = available_releases(prefix)
            if key not in {release_key(item) for item in available}:
                raise ValueError("published candidate no longer matches local image IDs")
            _record_available_releases(prefix, available, owner)
            if warm_system is not None:
                try:
                    print("[version] warmup", file=sys.stderr, flush=True)
                    _warm(owner, warm_system, snapshot, evidence, path)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    print(f"[update] cache warmup deferred: {exc}", file=sys.stderr)
            return key
        finally:
            shutil.rmtree(workspace)
