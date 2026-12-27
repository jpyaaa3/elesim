"""Prepare a private Robot configuration and switch a stopped instance's pin.

No hardware credentials are included in release manifests. The installation's
physical configuration is authoritative even when it matches an old default.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import shutil

from ._security_storage import (
    atomic_json, copy_secure_tree, file_sha256, read_json_object, require_regular_file,
    secure_absolute, validate_generation, validate_system_id, validate_tree, verify_bundle,
)
from .install_transaction import installation_lock
from .native_activation import native_fence, native_migration_ready, stopped_native_host
from .native_releases import (
    _digest, native_installation, preflight_native_config, verify_native_release,
)
from .state import DdsSettings, InstallState, NetworkSettings


def _instance(prefix: Path, system: str) -> Path:
    validate_system_id(system)
    return secure_absolute(prefix / "native/instances" / system)


def _files(root: Path) -> dict[str, str]:
    validate_tree(root)
    return {str(p.relative_to(root)): file_sha256(p) for p in root.rglob("*")
            if p.is_file() and p != root / "binding.json"}


def _profile(prefix: Path) -> Path:
    return require_regular_file(prefix / "apps/robot/config/installed.yaml")


def _validate_binding(prefix: Path, system: str, binding: dict, *, bridge: bool = False) -> Path:
    _, owner = native_installation(prefix)
    if (not isinstance(binding, dict)
            or set(binding) != {"install_uuid", "system", "key", "sha", "job_id", "artifact",
                                "profile", "generation", "files", "config", "intent", "schema_version"}
            or binding["schema_version"] != 1 or binding["system"] != system
            or binding["install_uuid"] != owner.install_uuid):
        raise ValueError("invalid native instance binding")
    validate_generation(binding["job_id"])
    root = secure_absolute(_instance(prefix, system) / "generations" / binding["job_id"])
    if (read_json_object(root / "binding.json") != binding
            or file_sha256(require_regular_file(root / "installed.yaml")) != binding["config"]
            or (not bridge and _digest(_files(root)) != binding["files"])
            or binding["profile"] != file_sha256(_profile(prefix))):
        raise ValueError("native settings or hardware profile changed")
    if binding["artifact"] != _digest(verify_native_release(prefix, binding["key"], binding["sha"])):
        raise ValueError("native release changed after registration")
    return root


def launch_pin(prefix: Path, system: str, role: str) -> dict:
    """Only Robot may read its role credentials. The bridge needs the config hash."""
    pin = read_json_object(_instance(prefix, system) / "state.json")["selected"]
    _validate_binding(prefix, system, pin, bridge=role == "unitree-bridge")
    return pin


def native_status(prefix: Path, system: str) -> dict:
    """A missing migration receipt or absent pin never establishes stopped state."""
    _, owner = native_installation(prefix)
    path = secure_absolute(_instance(prefix, system) / "state.json")
    pins = {"selected": None, "previous": None}
    if path.exists():
        saved = read_json_object(path)
        if (set(saved) != {"schema_version", "install_uuid", "system", *pins}
                or saved["schema_version"] != 1 or saved["install_uuid"] != owner.install_uuid
                or saved["system"] != system):
            raise ValueError("invalid native registration")
        for field in pins:
            pins[field] = saved[field]
            if pins[field] is not None:
                _validate_binding(prefix, system, pins[field])
    return {**pins, "install_uuid": owner.install_uuid,
            "migration_required": not native_migration_ready(prefix)}


def _config(state: InstallState, root: Path, release: Path, profile: Path, bundle: Path) -> None:
    from .configuration import (
        _dds_payload, _read_yaml, _robot_config, _write_yaml, dds_enclave, rgbd_right_topic, write_cyclonedds_config,
    )
    settings = _robot_config(state, release / "config/default.yaml")
    deployed = _read_yaml(profile)
    # Preserve every existing hardware field, including per-axis limits, the
    # private Unitree NIC/domain, offsets and the actual serial device.
    for section in ("arm", "mapping", "safety", "camera", "runtime", "go2"):
        if not isinstance(deployed.get(section), dict):
            raise ValueError(f"missing Robot hardware section {section}")
        excluded = {"endpoint_id", "topic", "right_topic"} if section in {"runtime", "camera"} else set()
        settings[section].update({k: v for k, v in deployed[section].items() if k not in excluded})
    if settings["camera"].get("backend") == "zed":
        settings["camera"]["right_topic"] = rgbd_right_topic(state, "robot")
    else:
        settings["camera"].pop("right_topic", None)
    view = None
    if state.dds.security_profile == "sros2":
        security = verify_bundle(bundle).manifest
        expected = dds_enclave(state, "robot")
        if (state.dds.security_provisioning != "managed" or security.schema_version != 2
                or security.system_id != state.dds.system_id
                or security.generation != state.dds.security_generation
                or not any(e.role == "robot" and e.endpoint_id == state.network.robot_id
                           and e.enclave == expected for e in security.enclaves)):
            raise ValueError("SROS2 staging does not match Robot")
        copy_secure_tree(bundle / "apps/robot/keystore", root / "keystore")
        view = root / "keystore", expected
    settings["dds"] = _dds_payload(state, "robot", security_view=view)
    settings["dds"]["vendor_config"] = str(write_cyclonedds_config(root / "cyclonedds.xml", state.dds))
    _write_yaml(root / "installed.yaml", settings)
    preflight_native_config(release, root / "installed.yaml")


def prepare_native_instance(
    prefix: Path, system: str, key: str, sha: str, job_id: str, *,
    dds: DdsSettings | None = None, network: NetworkSettings | None = None,
) -> dict:
    """Stage only; live units, installation defaults and active security are untouched."""
    validate_generation(job_id)
    installed, owner = native_installation(prefix)
    state = replace(installed, dds=dds or installed.dds, network=network or installed.network)
    state.require_runnable_dds()
    if state.dds.system_id != system or not state.dds.interface:
        raise ValueError("native DDS identity or interface missing")
    if installed.dds.security_profile == "sros2" and state.dds.security_profile != "sros2":
        raise ValueError("native update may not downgrade SROS2")
    root = secure_absolute(_instance(prefix, system) / "generations" / job_id)
    bundle = secure_absolute(prefix / "maintenance/updates" / job_id / "security")
    with installation_lock(prefix, installed.bin_path):
        if native_installation(prefix) != (installed, owner):
            raise ValueError("native installation changed")
        artifact = _digest(verify_native_release(prefix, key, sha))
        profile = _profile(prefix)
        binding = {
            "schema_version": 1, "system": system, "key": key, "sha": sha,
            "install_uuid": owner.install_uuid, "profile": file_sha256(profile), "artifact": artifact,
            "job_id": job_id, "generation": state.dds.security_generation,
            "intent": _digest([asdict(state.dds), asdict(state.network)]),
        }
        if root.exists():
            return _read_existing_binding(prefix, system, root, binding)
        root.mkdir(mode=0o700, parents=True)
        try:
            _config(state, root, prefix / "native/releases" / key, profile, bundle)
            if file_sha256(profile) != binding["profile"]:
                raise ValueError("native hardware profile changed during preparation")
            binding["config"] = file_sha256(root / "installed.yaml")
            binding["files"] = _digest(_files(root))
            atomic_json(root / "binding.json", binding)
        except BaseException:
            if not (root / "binding.json").exists():
                shutil.rmtree(root)
            raise
    return binding


def _read_existing_binding(prefix: Path, system: str, root: Path, binding: dict) -> dict:
    saved = read_json_object(root / "binding.json")
    if any(saved.get(k) != v for k, v in binding.items()):
        raise ValueError("native job already used with different inputs")
    _validate_binding(prefix, system, saved)
    return saved


def select_native_instance(
    prefix: Path, system: str, binding: dict | None, expected: dict | None, *, transaction: str = "",
) -> None:
    """Compare and swap the registration, never start the Robot or Bridge."""
    state, owner = native_installation(prefix)
    with installation_lock(prefix, state.bin_path), stopped_native_host(prefix):
        fence = native_fence(prefix, system)
        if fence.exists() or transaction:
            intent = read_json_object(fence)
            if not transaction or intent["job"] != transaction or binding not in (intent["target"], intent["before"]):
                raise ValueError("native registration blocked by a transaction")
        status = native_status(prefix, system)
        if status["install_uuid"] != owner.install_uuid:
            raise ValueError("native installation changed")
        if binding is not None:
            _validate_binding(prefix, system, binding)
        if status["selected"] == binding:
            return
        if status["selected"] != expected:
            raise ValueError("native selected pin changed")
        atomic_json(_instance(prefix, system) / "state.json", {
            "schema_version": 1, "install_uuid": owner.install_uuid,
            "system": system, "selected": binding, "previous": expected,
        })


def restage_native_binding(
    prefix: Path, system: str, key: str, sha: str, job_id: str, previous: dict,
) -> dict:
    """Rebind the same validated credentials to a new version of this system."""
    from .configuration import _read_yaml, _write_yaml

    validate_generation(job_id)
    state, owner = native_installation(prefix)
    with installation_lock(prefix, state.bin_path):
        old = _validate_binding(prefix, system, previous)
        artifact = _digest(verify_native_release(prefix, key, sha))
        root = secure_absolute(old.parent / job_id)
        data = _read_yaml(old / "installed.yaml")
        dds = data["dds"]
        if dds["system_id"] != system or dds["vendor_config"] != str(old / "cyclonedds.xml"):
            raise ValueError("unexpected native generation identity")
        managed = dds["security_profile"] == "sros2"
        binding = dict(previous, job_id=job_id, key=key, sha=sha, artifact=artifact,
                       generation="g-" + job_id if managed else "")
        del binding["files"], binding["config"]
        if root.exists():
            return _read_existing_binding(prefix, system, root, binding)
        root.mkdir(mode=0o700)
        try:
            if managed:
                if (dds["security_generation"] != previous["generation"]
                        or dds["keystore"] != str(old / "keystore")
                        or dds["security_provisioning"] != "managed"):
                    raise ValueError("unrecognized native security generation")
                copy_secure_tree(old / "keystore", root / "keystore")
                dds.update(keystore=str(root / "keystore"), security_generation=binding["generation"])
            elif dds["security_profile"] != "trusted-network":
                raise ValueError("unsupported native security profile")
            shutil.copyfile(old / "cyclonedds.xml", root / "cyclonedds.xml")
            dds["vendor_config"] = str(root / "cyclonedds.xml")
            _write_yaml(root / "installed.yaml", data)
            preflight_native_config(prefix / "native/releases" / key, root / "installed.yaml")
            if owner.install_uuid != previous["install_uuid"] or _digest(_files(old)) != previous["files"]:
                raise ValueError("native binding changed during preparation")
            binding["config"] = file_sha256(root / "installed.yaml")
            binding["files"] = _digest(_files(root))
            atomic_json(root / "binding.json", binding)
        except BaseException:
            if not (root / "binding.json").exists():
                shutil.rmtree(root)
            raise
        return binding


def stage_initial(
    prefix: Path, system: str, job: str, sha: str, repository: Path, wheelhouse: Path,
    bundle: Path | None = None,
) -> dict:
    """Local administrative staging only. Never expose local paths through RPC."""
    from .native_activation import migration_draft, refuse_legacy_refresh
    from .native_releases import publish_native_candidate
    from .source_target import checkout_source

    validate_generation(job)
    state, _ = native_installation(prefix)
    refuse_legacy_refresh(prefix)
    if system != state.dds.system_id or (bundle is not None) != (state.dds.security_profile == "sros2"):
        raise ValueError("migration requires installed system and matching security package")
    path = secure_absolute(prefix / "maintenance/updates" / job)
    path.mkdir(mode=0o700, parents=True)
    if bundle is not None:
        from .configuration import app_keystore_path

        verify_bundle(bundle)
        copy_secure_tree(bundle, path / "security")
        current = app_keystore_path(state, "robot")
        if _files(current) != _files(path / "security/apps/robot/keystore"):
            raise ValueError("migration must retain the installed Robot credentials")
    checkout_source(secure_absolute(repository), sha, path / "source")
    key = publish_native_candidate(prefix, path / "source", sha, job, wheelhouse=secure_absolute(wheelhouse))
    binding = prepare_native_instance(prefix, system, key, sha, job)
    migration_draft(prefix, sha, path / "migration")
    return dict(migration=str(path / "migration"), key=key, sha=sha, binding=_digest(binding))


def initialize_native(prefix: Path, system: str, job: str) -> dict:
    from .native_activation import native_revision_allowed, require_inactive_units

    validate_generation(job)
    binding = read_json_object(_instance(prefix, system) / "generations" / job / "binding.json")
    _validate_binding(prefix, system, binding)
    if binding["job_id"] != job or not native_revision_allowed(prefix, binding["sha"]):
        raise ValueError("migration or commit authorization required")
    require_inactive_units()
    select_native_instance(prefix, system, binding, expected=None)
    return dict(system=system, key=binding["key"], sha=binding["sha"])


def activation_ticket(prefix: Path, system: str) -> dict:
    from .native_activation import native_revision_allowed, require_inactive_units

    with stopped_native_host(prefix):
        require_inactive_units()
        status = native_status(prefix, system)
        binding = status["selected"]
        if (not binding or native_fence(prefix, system).exists()
                or not native_revision_allowed(prefix, binding["sha"])):
            raise ValueError("cannot issue native activation ticket")
        return dict(system=system, install_uuid=status["install_uuid"], binding=_digest(binding),
                    boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip())


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(prog="python -m elesim_setup.native_instances")
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--system", required=True)
    commands = parser.add_subparsers(dest="operation", required=True)
    stage = commands.add_parser("stage")
    stage.add_argument("--job", required=True)
    stage.add_argument("--repository", type=Path, required=True)
    stage.add_argument("--wheelhouse", type=Path, required=True)
    stage.add_argument("--sha", required=True)
    stage.add_argument("--bundle", type=Path)
    commands.add_parser("initialize").add_argument("--job", required=True)
    commands.add_parser("ticket")
    args = parser.parse_args(argv)
    if args.operation == "stage":
        result = stage_initial(args.prefix, args.system, args.job, args.sha, args.repository,
                               args.wheelhouse, args.bundle)
    elif args.operation == "initialize":
        result = initialize_native(args.prefix, args.system, args.job)
    else:
        result = activation_ticket(args.prefix, args.system)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
