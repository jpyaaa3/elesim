"""Host-only collection of stopped owned orphans and unused installation images."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile

from .ownership import OwnershipManifest
from .uninstall import UninstallSafetyError, _mount_points
from .releases import (
    ReleaseManifest, _publish_lock, _reject_symlinked_ancestors, list_releases,
    load_release, release_key, runtime_data_digest, write_release_index,
)
from .operation_lock import _safe_lock
from .readable_names import lookup_image_names, reclaim_unused_image_names
from .instance_identity import instance_container_name, service_key


_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
_KEY = re.compile(r"[0-9a-f]{64}\Z")
_SYSTEM = re.compile(r"[a-z][a-z0-9_]{0,62}\Z")
_ENDPOINT = re.compile(r"[a-z][a-z0-9_-]{0,62}\Z")
_CONTAINER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_ROLES = frozenset(("pilot", "sim", "ui"))
_NAMED_IMAGE = re.compile(
    r"^elesim/[a-z0-9][a-z0-9_.-]{0,127}:([a-z]{2,16}(?:_[a-z]{2,16}|[0-9]{0,6}))-([a-z]{2,16}(?:_[a-z]{2,16}|[0-9]{0,6}))$"
)


def _has_only_self_repo_digests(
    image_id: str,
    tags: set[str],
    repo_digests: object,
) -> bool:
    """Accept Docker's self-referential local digest, but no foreign one.

    Recent Docker/BuildKit daemons can attach ``repository@sha256:<image-id>``
    to a locally loaded image.  That is not an external ownership reference:
    it is another spelling of the exact local image.  A digest for another
    repository, or a digest that does not equal the inspected image ID, still
    means the cleanup boundary cannot prove that removing this image is safe.
    """

    if not repo_digests:
        return True
    if not isinstance(repo_digests, list) or not all(
        isinstance(value, str) for value in repo_digests
    ):
        return False
    image_digest = image_id.removeprefix("sha256:")
    repositories = {
        tag.rsplit(":", 1)[0]
        for tag in tags
        if ":" in tag
    }
    if not repositories:
        return False
    expected_digest = f"sha256:{image_digest}"
    for value in repo_digests:
        repository, separator, digest = value.rpartition("@")
        if (
            separator != "@"
            or not repository
            or digest != expected_digest
            or repository not in repositories
        ):
            return False
    return True


def _docker(context: str, *args: str) -> str:
    result = subprocess.run(("docker", "--context", context, *args),
                            capture_output=True, text=True, check=True)
    return result.stdout


def _container_records(call) -> dict[str, dict]:
    records = {}
    for container in call("ps", "-aq", "--no-trunc").splitlines():
        if not _KEY.fullmatch(container):
            raise ValueError("invalid Docker container identity")
        inspected = json.loads(call("container", "inspect", container))
        if not isinstance(inspected, list) or len(inspected) != 1 or not isinstance(inspected[0], dict):
            raise ValueError("invalid Docker container metadata")
        records[container] = inspected[0]
    return records


def _record_references(records: dict[str, dict]) -> dict[str, tuple[str, str | None]]:
    references = {}
    for container, record in records.items():
        image = record["Image"]
        if not isinstance(image, str) or not _ID.fullmatch(image):
            raise ValueError("invalid container image identity")
        config = record.get("Config") or {}
        reference = config.get("Image")
        if reference is not None and not isinstance(reference, str):
            raise ValueError("invalid container image reference")
        references[container] = (image, reference or None)
    return references


def _container_references(call) -> dict[str, tuple[str, str | None]]:
    """Every surviving container protects its image and original tag."""
    return _record_references(_container_records(call))


def _container_metadata_changes(before: dict, after: dict) -> tuple[str, ...]:
    """Ignore Mounts ordering while retaining every metadata/content check.

    Repeated inspect calls on stopped containers can return the same mounts
    in a different order. Keep duplicates and all mount fields in the
    comparison so an actual mount change still prevents removal.
    """
    changed = []
    for key in sorted(before.keys() | after.keys()):
        if key not in before or key not in after:
            changed.append(key)
            continue
        old, new = before[key], after[key]
        if key == "Mounts" and isinstance(old, list) and isinstance(new, list):
            old = sorted(json.dumps(mount, sort_keys=True) for mount in old)
            new = sorted(json.dumps(mount, sort_keys=True) for mount in new)
        if old != new:
            changed.append(key)
    return tuple(changed)


def _current_services(call, boundary) -> dict:
    configured = json.loads(call("compose", "-p", boundary.project, "-f", boundary.compose_file,
                                 "config", "--format", "json"))
    if not isinstance(configured, dict) or not isinstance(configured.get("services"), dict):
        raise ValueError("invalid current Compose service metadata")
    services = configured["services"]
    for service in services.values():
        if not isinstance(service, dict):
            raise ValueError("invalid current Compose service metadata")
        name = service.get("container_name")
        if name is not None and (not isinstance(name, str) or not _CONTAINER_NAME.fullmatch(name)):
            raise ValueError("invalid current Compose container name")
    return services


def _is_stopped_orphan(container, record, *, owner, services, protected_names, role_images) -> bool:
    """Require exact provenance; readable names alone never authorize removal."""
    if record.get("Id") != container:
        return False
    name = record.get("Name")
    if not isinstance(name, str) or not name.startswith("/") or not _CONTAINER_NAME.fullmatch(name[1:]):
        return False
    name = name[1:]
    if name in protected_names:
        return False
    state = record.get("State")
    if (not isinstance(state, dict) or state.get("Status") not in {"exited", "dead"}
            or any(state.get(flag) is not False for flag in ("Running", "Paused", "Restarting"))):
        return False
    config = record.get("Config")
    labels = config.get("Labels") if isinstance(config, dict) else None
    boundary = owner.docker
    if (not isinstance(labels, dict) or labels.get("io.elesim.install_uuid") != owner.install_uuid
            or labels.get("com.docker.compose.project") != boundary.project
            or labels.get("io.elesim.service_kind") is not None):
        return False
    files = labels.get("com.docker.compose.project.config_files")
    if not isinstance(files, str):
        return False
    paths = set(files.split(","))
    approved = {boundary.compose_file, str(owner.prefix_path / "containers/compose.instances.yaml")}
    if not paths or not paths <= approved:
        return False
    service = labels.get("com.docker.compose.service")
    oneoff = labels.get("com.docker.compose.oneoff")
    if not isinstance(service, str) or not isinstance(oneoff, str) or oneoff.lower() not in {"true", "false"}:
        return False
    oneoff = oneoff.lower() == "true"
    if boundary.compose_file in paths and service in services and not oneoff:
        return False  # A declared base service may use Compose's automatic name.
    system, endpoint, role = (labels.get(key) for key in (
        "io.elesim.system_id", "io.elesim.endpoint_id", "io.elesim.role"))
    if all(value is None for value in (system, endpoint, role)):
        # Historical diagnostics used the base role service before scoped
        # endpoint labels existed. Only completed Compose one-offs qualify.
        if boundary.compose_file not in paths or service not in _ROLES or not oneoff:
            return False
        role = service
    else:
        if (not isinstance(system, str) or not _SYSTEM.fullmatch(system)
                or not isinstance(endpoint, str) or not _ENDPOINT.fullmatch(endpoint)
                or endpoint == "coturn" or not isinstance(role, str) or role not in _ROLES):
            return False
        expected = instance_container_name(owner.install_uuid, system, role, endpoint,
                                          install_name=boundary.install_name, naming=boundary.container_naming)
        if not oneoff and name != expected:
            return False
        scoped = str(owner.prefix_path / "containers/compose.instances.yaml")
        if service == service_key(system, endpoint):
            if scoped not in paths:
                return False
        elif service != role or boundary.compose_file not in paths or not oneoff:
            return False
    return record.get("Image") in role_images.get(role, set())


def available_releases(prefix: Path, *, docker=_docker) -> tuple[ReleaseManifest, ...]:
    """Return only releases whose exact role tags still name their image IDs."""
    _reject_symlinked_ancestors(prefix)
    owner = OwnershipManifest.load(prefix / "install-ownership.json")
    boundary = owner.docker
    if owner.prefix_path != prefix or boundary is None or not boundary.context or not boundary.engine_id:
        raise ValueError("available releases require an owned, pinned Docker installation")
    call = lambda *args: docker(boundary.context, *args)
    if call("info", "--format", "{{.ID}}").strip() != boundary.engine_id:
        raise ValueError("Docker Engine identity changed; refusing release lookup")
    found = []
    for release in list_releases(prefix, install_uuid=owner.install_uuid):
        for role, tag in release.role_images.items():
            try:
                records = json.loads(call("image", "inspect", tag))
            except subprocess.CalledProcessError as exc:
                if "No such image" not in (exc.stderr or "") and "No such object" not in (exc.stderr or ""):
                    raise
                break
            if (not isinstance(records, list) or len(records) != 1
                    or records[0].get("Id") != release.image_ids[role]):
                break
        else:
            found.append(release)
    return tuple(found)


def recorded_available_releases(
    prefix: Path, *, keys: set[str] | None = None,
) -> tuple[ReleaseManifest, ...]:
    """Read the host cleanup result from a GUI without a Docker socket."""
    _reject_symlinked_ancestors(prefix)
    owner = OwnershipManifest.load(prefix / "install-ownership.json")
    path = prefix / "maintenance/available-releases.json"
    _reject_symlinked_ancestors(path)
    if not path.exists():
        return list_releases(prefix, install_uuid=owner.install_uuid)
    if not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("invalid available release index")
    data = json.loads(path.read_text())
    expected_engine = owner.docker.engine_id if owner.docker is not None else ""
    if (not isinstance(data, dict) or set(data) != {"schema_version", "install_uuid", "engine_id", "release_keys"}
            or type(data["schema_version"]) is not int or data["schema_version"] != 1
            or data["install_uuid"] != owner.install_uuid
            or data["engine_id"] != expected_engine or not isinstance(data["release_keys"], list)
            or not all(isinstance(key, str) and _KEY.fullmatch(key) for key in data["release_keys"])):
        raise ValueError("invalid available release index")
    available = set(data["release_keys"])
    if keys is None:
        releases = list_releases(prefix, install_uuid=owner.install_uuid)
        return tuple(item for item in releases if release_key(item) in available)
    root = prefix / "releases"
    _reject_symlinked_ancestors(root)
    with _publish_lock(root, exclusive=False):
        releases = tuple(load_release(root / key / "manifest.json") for key in sorted(keys & available))
    if any(release.install_uuid != owner.install_uuid for release in releases):
        raise ValueError("release belongs to another installation")
    return releases


def scoped_plan_snapshot(prefix: Path, system: str, selected: str) -> dict[str, object]:
    """Read the registered system and the manifests needed to plan its start."""
    if not _SYSTEM.fullmatch(system) or (selected and not _KEY.fullmatch(selected)):
        raise ValueError("invalid system or selected release")
    _reject_symlinked_ancestors(prefix)
    owner = OwnershipManifest.load(prefix / "install-ownership.json")
    if owner.docker is None:
        raise ValueError("installation has no Docker identity")
    install_path = prefix / "install-state.json"
    instance_path = prefix / "instances" / system / "state.json"
    for path in (install_path, instance_path):
        _reject_symlinked_ancestors(path)
        if path.exists() and (not path.is_file() or path.stat().st_size > 1024 * 1024):
            raise ValueError(f"invalid state file: {path}")
    install = json.loads(install_path.read_text())
    if not isinstance(install, dict) or install.get("prefix") != str(prefix):
        raise ValueError("installation state belongs to another prefix")
    compute = install.get("compute", {})
    if not isinstance(compute, dict):
        raise ValueError("invalid installed compute policy")
    keys = {selected} if selected else None
    try:
        instance = json.loads(instance_path.read_text())
    except FileNotFoundError:
        if instance_path.parent.exists():
            raise
        instance = None
    else:
        if not isinstance(instance, dict) or instance.get("system_id") != system:
            raise ValueError("registered instance identity mismatch")
        previous = instance.get("release_key")
        if not isinstance(previous, str) or not _KEY.fullmatch(previous):
            raise ValueError("invalid registered release key")
        if keys is not None:
            keys.add(previous)
    return {
        "identity": {"schema_version": 1, "install_uuid": owner.install_uuid, "project": owner.docker.project},
        "compute": {key: compute[key] for key in ("gpu_mode", "gpu_device") if key in compute},
        "instance": instance,
        "releases": [release.to_dict() for release in recorded_available_releases(prefix, keys=keys)],
    }


def _record_available_releases(prefix: Path, releases: tuple[ReleaseManifest, ...], owner: OwnershipManifest) -> None:
    path = prefix / "maintenance/available-releases.json"
    payload = {
        "schema_version": 1,
        "install_uuid": owner.install_uuid,
        "engine_id": owner.docker.engine_id if owner.docker is not None else "",
        "release_keys": [release_key(item) for item in releases],
    }
    write_release_index(path, payload)


def _latest_keys(prefix: Path, owner: OwnershipManifest, releases: dict[str, ReleaseManifest],
                 current_releases: list[ReleaseManifest]) -> set[str]:
    path = prefix / "maintenance/latest-release.json"
    _reject_symlinked_ancestors(path)
    if not path.exists():
        # Older installations have no publication order. Preserve every match
        # until a successful publication identifies the exact key.
        return {release_key(item) for item in current_releases}
    if not path.is_file() or path.stat().st_size > 1024:
        raise ValueError("invalid latest release record")
    record = json.loads(path.read_text())
    if not isinstance(record, dict) or record.get("install_uuid") != owner.install_uuid:
        raise ValueError("invalid latest release owner")
    key = record.get("release_key")
    if not isinstance(key, str) or key not in releases:
        raise ValueError("unknown latest release key")
    return {key}


def read_update_retention(path: Path, install_uuid: str, identity: str) -> set[str]:
    """Validate the same strict receipt for removal, handoff and collection."""
    _reject_symlinked_ancestors(path)
    if not path.exists():
        return set()
    if not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size > 65536:
        raise ValueError("invalid update retention path; cleanup deferred")
    record = json.loads(path.read_bytes())
    if (not isinstance(record, dict)
            or set(record) != {"schema_version", "install_uuid", "identity", "release_keys"}
            or type(record["schema_version"]) is not int or record["schema_version"] != 1
            or record["install_uuid"] != install_uuid or record["identity"] != identity
            or not isinstance(record["release_keys"], list) or not record["release_keys"]
            or not all(isinstance(k, str) and _KEY.fullmatch(k) for k in record["release_keys"])):
        raise ValueError("invalid update retention record; cleanup deferred")
    return set(record["release_keys"])


def retained_update_keys(prefix: Path, owner: OwnershipManifest, releases: set[str]) -> set[str]:
    """Protect uncommitted host candidates and rollback targets from garbage collection."""
    retained: set[str] = set()
    for folder, jobs in (("updates", True), ("instance-retention", False)):
        root = prefix / "maintenance" / folder
        _reject_symlinked_ancestors(root)
        if not root.exists():
            continue
        for child in root.iterdir():
            keys = read_update_retention(child / "retention.json", owner.install_uuid, child.name)
            pattern = r"[0-9a-f]{32}" if jobs else _SYSTEM
            if keys and (not re.fullmatch(pattern, child.name) or not keys <= releases):
                raise ValueError("invalid update retention record; cleanup deferred")
            retained.update(keys)
    return retained


def _bound_release_keys(root: Path, containers) -> set[str]:
    keys = set()
    for record in containers:
        for mount in record.get("Mounts", []):
            if mount.get("Type") == "bind":
                source = Path(mount["Source"])
                if source.is_relative_to(root):
                    parts = source.relative_to(root).parts
                    if parts:
                        keys.add(parts[0])
    return keys


def _verify_obsolete(root: Path, candidates: dict[str, ReleaseManifest]) -> None:
    if not candidates:
        return
    # A bind mounted directory can be on the very same device. A matching
    # digest does not give permission to delete files on the source mount.
    try:
        mounts = _mount_points()
    except UninstallSafetyError as exc:
        raise ValueError("cannot verify release mount boundaries") from exc
    for mount in mounts:
        if mount.is_relative_to(root):
            parts = mount.relative_to(root).parts
            if parts and parts[0] in candidates:
                raise ValueError(f"obsolete release contains a mount: {mount}")

    for key, expected in candidates.items():
        path = root / key
        if (load_release(path) != expected
                or {entry.name for entry in path.iterdir()} != {"manifest.json", "data"}
                or runtime_data_digest(path / "data") != expected.runtime_data_digest):
            raise ValueError(f"obsolete release contains unverified data: {path}")


def _retire_releases(prefix: Path, candidates: dict[str, ReleaseManifest], *, dry_run: bool) -> None:
    if not candidates:
        return
    root = prefix / "releases"
    with _publish_lock(root, exclusive=not dry_run):
        for key in candidates:
            if dry_run:
                print(f"[dry-run] remove obsolete release: {key}")
                continue
            # Detach the complete tree first so readers cannot see half a release.
            maintenance = prefix / "maintenance"
            _reject_symlinked_ancestors(maintenance)
            maintenance.mkdir(exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=f".retiring-{key}-", dir=maintenance))
            try:
                (root / key).rename(staging / key)
                shutil.rmtree(staging / key)
            finally:
                if not any(staging.iterdir()):
                    staging.rmdir()
            print(f"[cleanup] removed obsolete release: {key}", flush=True)


def collect(prefix: Path, *, docker=_docker, dry_run: bool = False) -> tuple[str, ...]:
    """Caller holds the installation lock. Never delete by prefix or prune.

    Remove proven stopped orphans before collecting the images they held.
    Keep release data for registered instances and the latest publication.
    Return IDs selected for full removal; retained runtime images may lose
    unused tags. A dry run reports the same plan and leaves all resources alone.
    """
    _reject_symlinked_ancestors(prefix)
    owner = OwnershipManifest.load(prefix / "install-ownership.json")
    boundary = owner.docker
    if owner.prefix_path != prefix or boundary is None:
        raise ValueError("image cleanup requires an owned container installation")
    project = boundary.project
    if project == "elesim-runtime" or not boundary.context or not boundary.engine_id:
        raise ValueError("image cleanup requires a pinned, install-scoped Docker backend")
    call = lambda *args: docker(boundary.context, *args)
    if call("info", "--format", "{{.ID}}").strip() != boundary.engine_id:
        raise ValueError("Docker Engine identity changed; refusing image cleanup")

    releases = {release_key(item): item for item in list_releases(prefix, install_uuid=owner.install_uuid)}
    _reject_symlinked_ancestors(Path(boundary.compose_file))
    current_tags = set(call("compose", "--profile", "*", "-p", project, "-f", boundary.compose_file,
                            "config", "--images").splitlines())
    current_ids = {}
    runtime_tags = {tag for item in releases.values() for tag in item.role_images.values()}
    for tag in current_tags & runtime_tags:
        current_ids[tag] = json.loads(call("image", "inspect", tag))[0]["Id"]
    current_releases = [item for item in releases.values()
                        if all(current_ids.get(tag) == item.image_ids[role]
                               for role, tag in item.role_images.items())]
    if not current_releases:
        raise ValueError("current build has no published release; refusing image cleanup")
    services = _current_services(call, boundary)
    protected_names = {service["container_name"] for service in services.values() if service.get("container_name")}
    protected = {value for item in current_releases for value in item.image_ids.values()}
    latest_keys = _latest_keys(prefix, owner, releases, current_releases)
    protected_tags = set(current_tags)
    for key in latest_keys:
        protected.update(releases[key].image_ids.values())
        protected_tags.update(releases[key].role_images.values())
    pinned_release_keys = retained_update_keys(prefix, owner, set(releases))
    for key in pinned_release_keys:
        protected.update(releases[key].image_ids.values())
        protected_tags.update(releases[key].role_images.values())
    instances = prefix / "instances"
    _reject_symlinked_ancestors(instances)
    for child in instances.iterdir():
        _reject_symlinked_ancestors(child)
        if child.name == ".locks":
            if not child.is_dir():
                raise ValueError("instance lock directory is invalid")
            # A managed transaction lease may span multiple host operations.
            # Conservatively defer all collection while one exists.
            if any(path.suffix in {".json", ".lease", ".update"} for path in child.iterdir()):
                raise ValueError("active instance transaction; image cleanup deferred")
            continue
        if not _SYSTEM.fullmatch(child.name) or not child.is_dir():
            raise ValueError("unknown instance registry entry; refusing image cleanup")
        state_path = child / "state.json"
        _reject_symlinked_ancestors(state_path)
        if not state_path.exists():
            retained = tuple(child.iterdir())
            if retained and all(not path.is_symlink() and path.is_dir()
                                and path.name in {"security", "logs", "secrets"} for path in retained):
                continue
        if not state_path.is_file() or state_path.stat().st_size > 1024 * 1024:
            raise ValueError("invalid instance state; refusing image cleanup")
        state = json.loads(state_path.read_text())
        if not isinstance(state, dict):
            raise ValueError("instance state must be an object")
        key = state.get("release_key")
        if (state.get("schema_version") not in (2, 3) or state.get("system_id") != child.name
                or not isinstance(key, str) or not _KEY.fullmatch(key) or key not in releases):
            raise ValueError("invalid instance release pin; refusing image cleanup")
        pinned_release_keys.add(key)
        protected.update(releases[key].image_ids.values())
        protected_tags.update(releases[key].role_images.values())
        endpoints = state.get("endpoints")
        if not isinstance(endpoints, list) or not endpoints:
            raise ValueError("invalid instance endpoint registry; refusing cleanup")
        roles, identities = set(), set()
        for endpoint in endpoints:
            if not isinstance(endpoint, dict) or set(endpoint) != {"role", "endpoint_id"}:
                raise ValueError("invalid instance endpoint registry; refusing cleanup")
            role, identity = endpoint["role"], endpoint["endpoint_id"]
            if (not isinstance(role, str) or role not in _ROLES or role not in releases[key].role_images
                    or not isinstance(identity, str) or not _ENDPOINT.fullmatch(identity)
                    or role in roles or identity in identities):
                raise ValueError("invalid instance endpoint registry; refusing cleanup")
            roles.add(role)
            identities.add(identity)
            protected_names.add(instance_container_name(owner.install_uuid, child.name, role, identity,
                                                        install_name=boundary.install_name, naming=boundary.container_naming))

    # Inspect all containers, including stopped/foreign ones; label filtering
    # here would miss a different project consuming one of our images.
    records = _container_records(call)
    original_references = _record_references(records)
    # Keep every alias on a dev image used by any container. Container.Image
    # is immutable; Config.Image can still name a tag which has since moved.
    dev_references = current_tags | {
        reference for pair in original_references.values() for reference in pair if reference
    }
    dev_references = {
        ref.removeprefix("docker.io/").removeprefix("index.docker.io/") for ref in dev_references
    }
    role_images = {role: {item.image_ids[role] for item in releases.values() if role in item.image_ids}
                   for role in _ROLES}
    orphan_plans = {container: record for container, record in records.items()
                    if _is_stopped_orphan(container, record, owner=owner, services=services,
                                          protected_names=protected_names, role_images=role_images)}
    retained_keys = latest_keys | pinned_release_keys
    retained_keys.update(_bound_release_keys(prefix / "releases",
                        (record for cid, record in records.items() if cid not in orphan_plans)))
    obsolete = {key: item for key, item in releases.items() if key not in retained_keys}
    if obsolete and str(prefix / "releases") not in owner.managed_roots:
        raise ValueError("release registry is outside managed installation roots")
    _verify_obsolete(prefix / "releases", obsolete)
    container_references = {container: reference for container, reference in original_references.items()
                            if container not in orphan_plans}
    unknown_references = set()
    for image, reference in container_references.values():
        protected.add(image)
        if reference is None:
            unknown_references.add(image)
        else:
            protected_tags.add(reference)
            if ":" not in reference.rsplit("/", 1)[-1] and "@" not in reference:
                protected_tags.add(reference + ":latest")

    owned_tags = set(boundary.local_images)
    release_ids = {image for item in releases.values() for image in item.image_ids.values()}
    candidates = set(release_ids)
    # Tools and dev images have no release manifest. Require both inventory
    # and image provenance for them as well.
    for image in call("image", "ls", "--quiet", "--no-trunc", "--filter",
                      f"label=io.elesim.install_uuid={owner.install_uuid}").splitlines():
        if not _ID.fullmatch(image):
            raise ValueError("invalid Docker image identity")
        candidates.add(image)
    available = set(call("image", "ls", "--quiet", "--no-trunc").splitlines())
    plans = []
    for image in sorted(candidates & available):
        records = json.loads(call("image", "inspect", image))
        record = records[0]
        labels = record.get("Config", {}).get("Labels") or {}
        tags = set(record.get("RepoTags") or ())
        if record.get("Id") != image:
            raise ValueError("Docker image identity changed")
        retained = image in protected or bool(tags & protected_tags)
        dev_tags = {tag for tag in tags if tag.startswith("elesim/dev:")}
        if dev_tags and (retained or tags != dev_tags or image in dev_references
                         or tags & dev_references
                         or dev_references.intersection(record.get("RepoDigests") or ())
                         or labels.get("com.docker.compose.service") not in (None, "dev")):
            continue
        kept_tags = tags & protected_tags
        if image in unknown_references:
            kept_tags = set(tags)  # Incomplete container metadata cannot prove a tag is unused.
        elif retained and tags and not kept_tags:
            # Containers created by ID need the image, not every historical
            # name. Keep one stable anchor instead of removing its final tag.
            kept_tags.add(min(tags))
        references = tuple(sorted(tags - kept_tags)) if tags else (() if retained else (image,))
        if not references:
            continue
        if not tags and image not in release_ids:
            continue  # An intermediate/cache image is not a published release.
        if (labels.get("io.elesim.install_uuid") != owner.install_uuid
                or labels.get("com.docker.compose.project") != project):
            raise ValueError("release image ownership mismatch; refusing cleanup")
        fingerprint = labels.get("io.elesim.build_fingerprint", "")
        if not isinstance(fingerprint, str) or not _KEY.fullmatch(fingerprint):
            raise ValueError("release image fingerprint is invalid")
        expected_old = re.compile(
            r"elesim/[a-z][a-z0-9_-]*:"
            + owner.install_uuid.replace("-", "")
            + "-"
            + fingerprint
            + r"\Z"
        )
        expected_named = re.compile(
            r"elesim/[a-z][a-z0-9_.-]*:"
            + re.escape(owner.docker.install_name)
            + r"-[a-z]{2,16}(?:_[a-z]{2,16}|[0-9]{0,6})\Z"
        ) if owner.docker.install_name else None
        if (
            not _has_only_self_repo_digests(
                record.get("Id", ""), tags, record.get("RepoDigests")
            )
            or not tags <= owned_tags
            or any(
                not expected_old.fullmatch(tag)
                and (expected_named is None or not expected_named.fullmatch(tag))
                for tag in tags
            )
        ):
            continue  # Preserve foreign or otherwise unowned aliases.
        named_dev_tags = {tag for tag in dev_tags if not expected_old.fullmatch(tag)}
        if named_dev_tags:
            aliases = lookup_image_names(prefix / "containers/image-names.json", "dev", fingerprint)
            reserved_tags = {f"elesim/dev:{boundary.install_name}-{alias}" for alias in aliases}
            if not named_dev_tags <= reserved_tags:
                continue  # A reused readable tag alone does not prove build identity.
        plans.append((image, record, references, retained))
    # No mutation until every registry/provenance check has completed. Docker's
    # non-force removal is the final fence against a newly created container.
    if (plans or orphan_plans) and _container_references(call) != original_references:
        raise ValueError("Docker container references changed before cleanup")
    if orphan_plans or dry_run:
        for image, expected, _, _ in plans:
            if json.loads(call("image", "inspect", image))[0] != expected:
                raise ValueError("Docker image metadata changed before cleanup")
    for container, expected in orphan_plans.items():
        inspected = json.loads(call("container", "inspect", container))
        identity = f"{expected['Name'][1:]} ({container})"
        if not isinstance(inspected, list) or len(inspected) != 1 or not isinstance(inspected[0], dict):
            raise ValueError(f"invalid Docker container metadata before cleanup: {identity}")
        changed = _container_metadata_changes(expected, inspected[0])
        if changed:
            raise ValueError(f"Docker container metadata changed before cleanup: {identity}; "
                             f"changed fields: {', '.join(changed)}")
        if dry_run:
            print(f"[dry-run] stopped orphan container: {identity}")
            continue
        # No force, stop, or volume removal. A concurrent start makes Docker
        # refuse this exact-ID removal rather than interrupting that process.
        call("container", "rm", container)
        print(f"[cleanup] removed stopped orphan container: {expected['Name'][1:]} ({container})", flush=True)
    if dry_run:
        _retire_releases(prefix, obsolete, dry_run=True)
        for image, _, references, retained in plans:
            action = "untag" if retained else "remove image"
            print(f"[dry-run] {action}: {image} ({', '.join(references)})")
        return tuple(image for image, _, _, retained in plans if not retained)
    if orphan_plans and _container_references(call) != container_references:
        raise ValueError("Docker container references changed after orphan cleanup")
    removed = []
    for image, expected, references, retained in plans:
        if json.loads(call("image", "inspect", image))[0] != expected:
            raise ValueError("Docker image metadata changed before cleanup")
        # Remove exact validated tags without force. A retained image keeps
        # its referenced names or one anchor; only an unprotected image is
        # allowed to lose its final tag and image data.
        for reference in references:
            call("image", "rm", reference)
            if retained:
                print(f"[cleanup] removed unreferenced tag: {reference}", flush=True)
        if not retained:
            removed.append(image)
            print(f"[cleanup] removed unreferenced image: {image}", flush=True)
    if boundary.install_name:
        # Query the daemon after removals. A historical manifest is not an
        # ownership claim on a tag that no longer exists; the pinned instance
        # and all container references were already protected above.
        live_tags = set(call("image", "ls", "--format", "{{.Repository}}:{{.Tag}}").splitlines())
        prefix_tag = f"{boundary.install_name}-"
        live_aliases = {
            tag.rsplit("-", 1)[-1]
            for tag in live_tags
            if tag.startswith("elesim/") and tag.partition(":")[2].startswith(prefix_tag)
        }
        live_aliases.update(
            tag.rsplit("-", 1)[-1]
            for key in pinned_release_keys
            for tag in releases[key].role_images.values()
            if tag.startswith("elesim/") and tag.partition(":")[2].startswith(prefix_tag)
        )
        reclaimed = reclaim_unused_image_names(prefix / "containers/image-names.json", live_aliases)
        for alias in reclaimed:
            print(f"[cleanup] reclaimed image alias: {alias}", flush=True)
    if obsolete:
        mounted = _bound_release_keys(prefix / "releases", _container_records(call).values())
        if mounted.intersection(obsolete):
            raise ValueError("obsolete release acquired a container mount during cleanup")
    _retire_releases(prefix, obsolete, dry_run=False)
    _record_available_releases(prefix, available_releases(prefix, docker=docker), owner)
    return tuple(removed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument("--dry-run", action="store_true", help="show cleanup candidates without changing Docker or installation files")
    args = parser.parse_args()
    prefix = Path(os.path.abspath(args.prefix.expanduser()))
    lock = prefix / "instances/.locks/install.lock"
    fd = None
    try:
        if args.lock_fd is not None:
            _reject_symlinked_ancestors(lock)
            actual, expected = os.fstat(args.lock_fd), lock.stat()
            if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
                raise ValueError("installation lock identity mismatch")
            fcntl.flock(args.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif args.dry_run:
            # Share an existing operation lock; a preview must never create
            # the lock or chmod its directory on an older/fresh installation.
            _reject_symlinked_ancestors(lock)
            try:
                fd = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                pass
            else:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("invalid installation lock")
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        else:
            fd = _safe_lock(lock)
        if args.dry_run:
            selected = collect(prefix, dry_run=True)
            print(f"[dry-run] {len(selected)} unreferenced image(s) eligible for removal.")
            return 0
        if os.environ.get("ELESIM_KEEP_RUNTIME_ARTIFACTS") == "1":
            owner = OwnershipManifest.load(prefix / "install-ownership.json")
            _record_available_releases(prefix, available_releases(prefix), owner)
            print("[cleanup] skipped: ELESIM_KEEP_RUNTIME_ARTIFACTS=1; release index refreshed")
            return 0
        removed = collect(prefix)
        print(f"[cleanup] reclaimed {len(removed)} unreferenced image(s).")
        return 0
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as exc:
        detail = str(exc)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            detail += ": " + exc.stderr.strip()[-600:]
        print(f"Runtime cleanup failed; the completed installation operation was not rolled back: {detail}", file=sys.stderr)
        return 1
    finally:
        if fd is not None:
            os.close(fd)


if __name__ == "__main__":
    raise SystemExit(main())
