"""Device-free checks for the native half of an instance update."""

from dataclasses import replace
import json
from pathlib import Path
import shutil

import pytest
import yaml

from elesim_setup import native_activation as activation
from elesim_setup import native_instances as pins
from elesim_setup import native_releases as native
from elesim_setup import native_lifecycle as commands
from elesim_setup import native_update
from elesim_setup._security_storage import SecurityAuthorityError
from elesim_setup.ownership import SystemdUnitOwnership, write_ownership_manifest
from elesim_setup.state import DdsSettings

_SHA = "a" * 40
_JOB = "test-123"
_DDS = DdsSettings(interface="tailscale0", system_id="trial")


@pytest.fixture
def site(local_state, monkeypatch):
    monkeypatch.setattr(activation, "require_inactive_units", lambda: None)
    monkeypatch.setattr(commands, "_show", lambda *_: pytest.fail("unexpected systemd read"))
    monkeypatch.setattr(commands, "_request", lambda *_: pytest.fail("unexpected systemd request"))
    monkeypatch.setattr(commands, "check_access", lambda *a, **kw: None)
    monkeypatch.setattr(pins, "check_access", lambda *a, **kw: None)
    monkeypatch.setattr(native_update, "check_access", lambda *a, **kw: None)
    state = local_state(roles=("robot",), dds=_DDS)
    prefix = state.prefix_path
    prefix.mkdir()
    state.bin_path.mkdir()
    state.state_path.write_text(json.dumps(state.to_dict()))
    source = prefix / "maintenance/updates" / _JOB / "source"
    for part in native._INPUTS:
        dst = source / part
        dst.parent.mkdir(parents=True, exist_ok=True)
        if part.suffix:
            shutil.copyfile(state.source_path / part, dst)
        else:
            dst.mkdir()
            (dst / "input").write_text("native inputs")
    installed = prefix / "apps/robot/config/installed.yaml"
    installed.parent.mkdir(parents=True)
    profile = yaml.safe_load((source / native._DEFAULT).read_text())
    profile["arm"]["baudrate"] = 57600
    profile["go2"]["network_interface"] = "eno1"
    profile["runtime"]["device"] = "/dev/test-no-io"
    installed.write_text(yaml.safe_dump(profile))
    units = prefix / "test-systemd"
    units.mkdir()
    monkeypatch.setattr(activation, "_UNIT_DIR", units)
    for name in activation._UNITS:
        (units / name).write_text("User=elesim\n" if name == "elesim-robot.service" else "User=elesim-unitree\n")
    write_ownership_manifest(
        prefix=prefix, bin_dir=state.bin_path, edition="general",
        inventory_roots=(installed,), managed_roots=(prefix / "apps",),
        created_roots=(), wrapper_paths=(), manifest_path=prefix / "install-ownership.json",
        systemd_units=tuple(SystemdUnitOwnership(name, str(units / name), native.file_sha256(units / name))
                            for name in activation._UNITS),
    )

    def build(root, checkout, wheelhouse=None):
        for name in native._REQUIRED:
            p = root / name
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_text("test role" if name != "config/default.yaml"
                         else (checkout / native._DEFAULT).read_text())

    monkeypatch.setattr(native, "_build", build)
    monkeypatch.setattr(native, "_run", lambda *args: pytest.fail("unexpected host operation"))
    monkeypatch.setattr(native, "_host", lambda: {"l4t": [36, 4, 3]})
    monkeypatch.setattr(native, "preflight_native_config", lambda *args: None)
    monkeypatch.setattr(pins, "preflight_native_config", lambda *args: None)
    monkeypatch.setattr(activation, "_RECEIPT", prefix / "unmigrated")
    return prefix, source


def test_offline_versions_coexist_and_repeated_build_is_idempotent(site, monkeypatch):
    prefix, source = site
    a = native.publish_native_candidate(prefix, source, _SHA, _JOB)
    b = native.publish_native_candidate(prefix, source, "b" * 40, _JOB)
    assert a != b
    monkeypatch.setattr(native, "_build", lambda *_: pytest.fail("rebuilt identical candidate"))
    assert native.publish_native_candidate(prefix, source, _SHA, _JOB) == a
    shutil.rmtree(source)
    assert native.verify_native_release(prefix, a, _SHA)["inputs"]["revision"] == "git-" + _SHA
    native.verify_native_release(prefix, b, "b" * 40)
    assert not (prefix / "native/instances").exists()
    with pytest.raises(ValueError, match="identity"):
        native.verify_native_release(prefix, a, "b" * 40)


def test_incomplete_build_never_published(site, monkeypatch):
    prefix, source = site
    monkeypatch.setattr(native, "_build", lambda root, src: (root / "partial").touch())
    with pytest.raises(SecurityAuthorityError):
        native.publish_native_candidate(prefix, source, _SHA, _JOB)
    assert not list((prefix / "native/releases").iterdir())


def test_reject_job_escape_and_external_symlink(site):
    prefix, source = site
    with pytest.raises(ValueError, match="generation"):
        native.publish_native_candidate(prefix, source, _SHA, "../invalid")
    with pytest.raises(ValueError, match="checkout"):
        native.publish_native_candidate(prefix, source, _SHA, "other")
    (source / native._ROBOT / "app/link").symlink_to(prefix / "install-state.json")
    with pytest.raises(SecurityAuthorityError):
        native.publish_native_candidate(prefix, source, _SHA, _JOB)
    assert not (prefix / "native").exists()


def test_offline_artifact_tamper_rejected(site):
    prefix, source = site
    key = native.publish_native_candidate(prefix, source, _SHA, _JOB)
    (prefix / "native/releases" / key / "native/libelesim_arm.so").write_text("unexpected")
    with pytest.raises(ValueError, match="files changed"):
        native.publish_native_candidate(prefix, source, _SHA, _JOB)


@pytest.mark.parametrize("initial", [True, False])
def test_jetson_current_profile_migrates_only_in_new_generation(site, initial):
    prefix, source = site
    profile = prefix / "apps/robot/config/installed.yaml"
    data = yaml.safe_load(profile.read_text())
    data["arm"].update(current_limit_ma=2500, roll_current_limit_ma=4400)
    profile.write_text(yaml.safe_dump(data))
    original = profile.read_bytes()
    template = source / native._DEFAULT
    current = template.read_bytes()
    old = yaml.safe_load(current)
    old["arm"]["current_limit_ma"] = 2500
    profile.with_name("default.yaml").write_text(yaml.safe_dump(old))
    if not initial:
        template.write_text(yaml.safe_dump(old))
    key = native.publish_native_candidate(prefix, source, _SHA, _JOB)
    binding = pins.prepare_native_instance(prefix, "trial", key, _SHA, _JOB)
    generations = prefix / "native/instances/trial/generations"
    if not initial:
        previous = generations / _JOB / "installed.yaml"
        before = previous.read_bytes()
        assert yaml.safe_load(before)["arm"]["current_limit_ma"] == 2500
        template.write_bytes(current)
        sha = "b" * 40
        key = native.publish_native_candidate(prefix, source, sha, _JOB)
        binding = pins.restage_native_binding(prefix, "trial", key, sha, "next", binding)
        assert previous.read_bytes() == before
    result = yaml.safe_load((generations / binding["job_id"] / "installed.yaml").read_text())
    assert result["arm"]["current_limit_ma"] == 4400
    assert "roll_current_limit_ma" not in result["arm"]
    assert result["arm"]["baudrate"] == 57600
    assert profile.read_bytes() == original


def test_never_replaces_hardware_or_selects_on_legacy_services(site):
    prefix, source = site
    key = native.publish_native_candidate(prefix, source, _SHA, _JOB)
    profile = prefix / "apps/robot/config/installed.yaml"
    original = profile.read_bytes()
    binding = pins.prepare_native_instance(prefix, "trial", key, _SHA, _JOB)
    assert pins.prepare_native_instance(prefix, "trial", key, _SHA, _JOB) == binding
    assert pins.native_status(prefix, "trial")["selected"] is None
    assert pins.native_status(prefix, "trial")["migration_required"]
    with pytest.raises(ValueError, match="migration"):
        pins.select_native_instance(prefix, "trial", binding, None)
    config = prefix / "native/instances/trial/generations" / _JOB / "installed.yaml"
    deployed = yaml.safe_load(config.read_text())
    assert deployed["arm"]["baudrate"] == 57600
    assert deployed["go2"]["network_interface"] == "eno1"
    assert deployed["runtime"]["device"] == "/dev/test-no-io"
    assert deployed["dds"]["vendor_config"] == str(config.with_name("cyclonedds.xml"))
    assert original == profile.read_bytes()
    with pytest.raises(ValueError, match="DDS"):
        pins.prepare_native_instance(prefix, "other", key, _SHA, _JOB)


def test_compare_and_swap_is_scoped_and_requires_valid_artifacts(site, monkeypatch):
    from contextlib import nullcontext

    prefix, source = site
    monkeypatch.setattr(pins, "stopped_native_host", lambda _: nullcontext())
    a = native.publish_native_candidate(prefix, source, _SHA, _JOB)
    x = pins.prepare_native_instance(prefix, "trial", a, _SHA, _JOB)
    b = native.publish_native_candidate(prefix, source, "b" * 40, _JOB)
    y = pins.prepare_native_instance(prefix, "trial", b, "b" * 40, "job-b")
    z = pins.prepare_native_instance(prefix, "demo", a, _SHA, _JOB,
                                     dds=replace(_DDS, system_id="demo", domain_id=71),
                                     network=replace(native.native_installation(prefix)[0].network,
                                                     robot_id="robot-demo"))
    pins.select_native_instance(prefix, "trial", x, None)
    pins.select_native_instance(prefix, "demo", z, None)
    with pytest.raises(ValueError, match="pin changed"):
        pins.select_native_instance(prefix, "trial", y, None)
    with pytest.raises(ValueError, match="binding"):
        pins.select_native_instance(prefix, "trial", z, x)
    pins.select_native_instance(prefix, "trial", y, x)
    pins.select_native_instance(prefix, "trial", y, x)
    assert pins.native_status(prefix, "trial")["previous"] == x
    pins.select_native_instance(prefix, "trial", x, y)
    assert pins.native_status(prefix, "trial")["selected"] == x
    assert pins.native_status(prefix, "demo")["selected"] == z
    (prefix / "native/instances/trial/generations/job-b/installed.yaml").write_text("changed")
    with pytest.raises(ValueError, match="settings"):
        pins.select_native_instance(prefix, "trial", y, x)


def test_builder_commands_do_not_enter_services_or_symlink_overlay(site, monkeypatch, tmp_path):
    prefix, _ = site
    # Exercise the actual protocol, ROSIDL and Robot schema declarations.
    source = native.native_installation(prefix)[0].source_path
    build = tmp_path / "candidate"
    build.mkdir()
    commands = []
    monkeypatch.setattr(native, "_run", lambda *args: commands.append(tuple(map(str, args))))
    _real_build(build, source)
    rendered = "\n".join(" ".join(command) for command in commands)
    assert "--symlink-install" not in rendered and "--copies" in rendered
    assert str(build / "venv/bin/python") in rendered
    assert str(build / "ros/install") in rendered
    assert "systemctl" not in rendered and "sudo" not in rendered and "/dev/" not in rendered


_real_build = native._build


def test_legacy_inspection_reads_no_devices_and_blocks_updates(site):
    from elesim_setup.instance_update import HostUpdate
    prefix, _ = site
    host = HostUpdate(prefix, "trial")
    result = host.execute({"op": "inspect"})
    assert result["active"] is None and result["key"] == ""
    assert "migration" in result["blocked"]
    with pytest.raises(ValueError, match="migration"):
        host.execute({"op": "prepare"})
    assert not (prefix / "native").exists()


@pytest.fixture
def migrated(site, monkeypatch):
    from contextlib import nullcontext
    from elesim_setup import native_update
    from elesim_setup.instance_update import HostUpdate

    prefix, source = site
    monkeypatch.setattr(pins, "stopped_native_host", lambda _: nullcontext())
    monkeypatch.setattr(pins, "native_migration_ready", lambda _: True)
    monkeypatch.setattr(activation, "native_migration_ready", lambda _: True)
    monkeypatch.setattr(activation, "native_revision_allowed", lambda p, sha: True)
    monkeypatch.setattr(native_update, "stopped_native_host", lambda _: nullcontext())
    monkeypatch.setattr(native_update, "device_occupied", lambda _: False)
    monkeypatch.setattr(native_update, "native_revision_allowed", lambda p, sha: sha != "c" * 40)
    old = native.publish_native_candidate(prefix, source, _SHA, _JOB)
    binding = pins.prepare_native_instance(prefix, "trial", old, _SHA, _JOB)
    pins.select_native_instance(prefix, "trial", binding, None)
    return HostUpdate(prefix, "trial"), binding


def test_rpc_rejects_untrusted_commit_before_download(migrated):
    host, pin = migrated
    current = host.execute({"op": "inspect"})
    assert "not authorized" in host.execute({"op": "inspect", "sha": "c" * 40})["blocked"]
    job = "e" * 32
    with pytest.raises(ValueError, match="not authorized"):
        host.execute(dict(op="prepare", job=job, sha="c" * 40, uuid=current["uuid"],
                          fingerprint=current["fingerprint"]))
    assert not (host.jobs / job).exists()


def test_rpc_select_and_compensating_restore(migrated, site):
    host, pin = migrated
    prefix, source = site
    sha = "b" * 40
    key = native.publish_native_candidate(prefix, source, sha, _JOB)
    current = host.execute({"op": "inspect"})
    assert current["revision"] == "git-" + _SHA
    base = dict(job="d" * 32, sha=sha, uuid=current["uuid"], fingerprint=current["fingerprint"])
    assert host.execute(dict(base, op="prepare", reuse=key))["key"] == key
    assert host.execute(dict(base, op="inspect")) == current
    assert host.execute(dict(base, op="lock", key=key))["locked"] == base["job"]
    assert host.execute(dict(base, op="select"))["key"] == key
    assert host.execute(dict(base, op="select"))["key"] == key
    with pytest.raises(ValueError, match="conflicting"):
        host.execute(dict(base, op="unlock", job="c" * 32))
    assert host.execute(dict(base, op="restore"))["key"] == pin["key"]
    assert host.execute(dict(base, op="unlock"))["released"]
    assert host.execute({"op": "inspect"}) == current


def test_launcher_keeps_both_locks_and_checks_ticket(migrated, monkeypatch):
    import os
    from contextlib import contextmanager
    import pwd
    import types

    host, pin = migrated
    fds = []

    @contextmanager
    def acquire(path, how):
        with open(os.devnull, "rb") as file:
            fds.append(file.fileno())
            yield file.fileno()

    class Executed(Exception):
        pass

    def execute(path, argv, env):
        assert path == "/bin/bash"
        assert argv[-2].endswith("/" + pin["key"] + "/venv/bin/elesim-robot")
        assert argv[-1].endswith("/" + pin["job_id"] + "/installed.yaml")
        assert env["ROS_DOMAIN_ID"] == str(_DDS.domain_id)
        assert len(fds) == 2 and all(os.get_inheritable(fd) for fd in fds)
        raise Executed

    token = dict(system="trial", binding=native._digest(pin), key=pin["key"])
    monkeypatch.setattr(activation, "_ticket", lambda _: token)
    assert host.execute({"op": "check-start"})["key"] == pin["key"]
    monkeypatch.setattr(activation, "_lifetime_fd", acquire)
    monkeypatch.setattr(pwd, "getpwnam", lambda user: types.SimpleNamespace(pw_uid=os.geteuid()))
    monkeypatch.setattr(activation.os, "execve", execute)
    with pytest.raises(Executed):
        activation.launch_native(host.prefix, "robot")
    token["binding"] = "wrong"
    with pytest.raises(ValueError, match="ticket"):
        host.execute({"op": "check-start"})
    with pytest.raises(ValueError, match="ticket"):
        activation.launch_native(host.prefix, "robot")


def test_bridge_does_not_inherit_operator_dds_credentials(monkeypatch):
    monkeypatch.setenv("ROS_SECURITY_KEYSTORE", "operator")
    monkeypatch.setenv("CYCLONEDDS_URI", "operator")
    monkeypatch.setenv("NOTIFY_SOCKET", "/run/test")
    env = activation._launch_environment("unitree-bridge", {})
    assert not any(name in env for name in ("ROS_SECURITY_KEYSTORE", "CYCLONEDDS_URI"))
    assert env["NOTIFY_SOCKET"] == "/run/test"


def test_scoped_security_rebind_copies_only_robot_view_and_preserves_hardware(site):
    from elesim_setup._security_storage import (
        EnclaveIdentity, atomic_json, file_sha256, harden_tree,
    )

    prefix, source = site
    profile = prefix / "apps/robot/config/installed.yaml"
    previous = yaml.safe_load(profile.read_text())
    previous["arm"]["motor_direction"] = [1, 1, 1, -1]
    profile.write_text(yaml.safe_dump(previous))
    bundle = source.parent / "security"
    identity = EnclaveIdentity("trial", "robot", "robot-go2")
    for keystore in (bundle / "keystore", bundle / "apps/robot/keystore"):
        public = keystore / "public"
        public.mkdir(parents=True)
        (public / "ca.pem").write_text("fixture public")
        enclave = keystore / "enclaves" / identity.relative_enclave
        enclave.mkdir(parents=True)
        (enclave / "cert.pem").write_text("fixture cert")
    files = {str(p.relative_to(bundle)): file_sha256(p) for p in bundle.rglob("*") if p.is_file()}
    atomic_json(bundle / "manifest.json", {
        "schema_version": 2, "system_id": "trial", "generation": "g-before", "host_id": "fixture",
        "created_at": "2026-01-01", "enclaves": [identity.to_dict()], "files": files,
    })
    harden_tree(bundle)
    dds = replace(_DDS, security_profile="sros2", security_provisioning="managed",
                  security_generation="g-before", security_bundle=str(bundle), keystore=str(bundle),
                  enclave="/elesim/trial")
    key = native.publish_native_candidate(prefix, source, _SHA, _JOB)
    original = pins.prepare_native_instance(prefix, "trial", key, _SHA, _JOB, dds=dds)
    with pytest.raises(ValueError, match="different inputs"):
        pins.prepare_native_instance(prefix, "trial", key, _SHA, _JOB, dds=replace(dds, domain_id=42))
    new_key = native.publish_native_candidate(prefix, source, "b" * 40, _JOB)
    candidate = pins.restage_native_binding(prefix, "trial", new_key, "b" * 40, "redeploy", original)
    assert candidate["generation"] == "g-redeploy"
    root = prefix / "native/instances/trial/generations"
    assert pins._files(root / _JOB / "keystore") == pins._files(root / "redeploy/keystore")
    assert not (root / "redeploy/keystore/private").exists()
    data = yaml.safe_load((root / "redeploy/installed.yaml").read_text())
    assert data["dds"]["security_generation"] == "g-redeploy"
    env = activation._launch_environment("robot", data)
    assert env["ROS_SECURITY_STRATEGY"] == "Enforce"
    assert env["ROS_SECURITY_KEYSTORE"] == str(root / "redeploy/keystore")
    assert data["arm"]["baudrate"] == 57600
    mounted = pins.restage_native_binding(prefix, "trial", new_key, "b" * 40, "mounted",
                                          candidate, adopt_inverted_bends=True)
    assert mounted["generation"] == candidate["generation"]
    assert mounted["config"] != candidate["config"]
    assert pins.binding_identity(prefix, "trial", mounted)["dds"]["system_id"] == "trial"


def test_lock_contention_refuses_registration(site, monkeypatch, tmp_path):
    from contextlib import contextmanager
    import fcntl

    prefix, _ = site
    path = tmp_path / "test-lock"
    path.touch()

    @contextmanager
    def lockfile(p, how):
        with p.open("rb") as stream:
            fcntl.flock(stream.fileno(), how | fcntl.LOCK_NB)
            yield stream.fileno()

    monkeypatch.setattr(activation, "_LOCK", path)
    monkeypatch.setattr(activation, "_lifetime_fd", lockfile)
    monkeypatch.setattr(activation, "native_migration_ready", lambda _: True)
    with lockfile(path, fcntl.LOCK_SH):
        assert activation.device_occupied(prefix)
        with pytest.raises(RuntimeError, match="owned"), activation.stopped_native_host(prefix):
            pytest.fail("device reacquired while occupied")
    assert not activation.device_occupied(prefix)


def test_same_revision_does_not_issue_another_config(migrated, monkeypatch):
    from elesim_setup import native_update

    host, pin = migrated
    row = host.execute({"op": "inspect"})
    monkeypatch.setattr(native_update, "restage_native_binding",
                        lambda *_: pytest.fail("unchanged revision should retain its credentials"))
    job = "1" * 32
    request = dict(op="prepare", job=job, sha=_SHA, uuid=row["uuid"], fingerprint=row["fingerprint"])
    assert host.execute(request)["key"] == pin["key"]
    assert host.execute(request)["key"] == pin["key"]
    assert not (host.prefix / "native/instances/trial/generations" / job).exists()


def test_checkout_is_private_and_removable_after_preparation(migrated, site, monkeypatch):
    from elesim_setup import native_update

    host, pin = migrated
    _, previous_source = site
    row = host.execute({"op": "inspect"})
    inputs = []

    def stage(repo, sha, dest):
        inputs.append(sha)
        shutil.copytree(previous_source, dest)

    monkeypatch.setattr(native_update, "checkout_source", stage)
    job = "2" * 32
    request = dict(op="prepare", job=job, sha="f" * 40, uuid=row["uuid"], fingerprint=row["fingerprint"])
    target = host.execute(request)
    assert target["key"] != pin["key"]
    assert not (host.jobs / job / "source").exists()
    assert target == host.execute(request)
    assert inputs == ["f" * 40]
    assert host.execute({"op": "inspect"}) == row


def test_initial_staging_receipt_pin_and_ticket(site, monkeypatch, capsys):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from elesim_setup import source_target
    from elesim_setup.installer import Installer

    prefix, source = site
    job = "offline"
    monkeypatch.setattr(source_target, "checkout_source", lambda path, sha, dst: shutil.copytree(path, dst))
    monkeypatch.setattr(activation, "_host_file", lambda path: path)
    monkeypatch.setattr(activation, "_LOCK", prefix / "elesim-robot.lock")
    monkeypatch.setattr(activation, "_lifetime_fd", lambda *args: nullcontext())
    monkeypatch.setattr(activation, "require_inactive_units", lambda: None)
    cmd = ["--prefix", str(prefix), "--system", "trial"]
    pins.main([*cmd, "stage", "--job", job, "--repository", str(source),
               "--wheelhouse", str(prefix), "--sha", _SHA])
    result = json.loads(capsys.readouterr().out)
    draft = Path(result["migration"])
    assert (draft / "elesim-native.conf").read_text().count("0644 root root") == 4
    assert not pins.native_status(prefix, "trial")["selected"]
    with pytest.raises(ValueError, match="migration"):
        pins.initialize_native(prefix, "trial", job)
    for name in activation._UNITS:
        directory = name + ".d"
        shutil.copytree(draft / directory, activation._UNIT_DIR / directory)
        assert "elesim_setup.native_activation" in (draft / directory / activation._DROPIN).read_text()
        (prefix / name.replace(".service", ".role.lock")).touch()
    activation._LOCK.touch()
    (prefix / "elesim-lifecycle.lock").touch()
    shutil.copyfile(draft / "native-activation.json", activation._RECEIPT)
    assert activation.native_migration_ready(prefix)
    assert pins.initialize_native(prefix, "trial", job)["key"] == result["key"]
    pins.main([*cmd, "ticket"])
    assert json.loads(capsys.readouterr().out)["binding"] == result["binding"]
    with pytest.raises(ValueError, match="refresh refused"):
        Installer.run(SimpleNamespace(dry_run=False, state=SimpleNamespace(prefix_path=prefix)))
    (activation._UNIT_DIR / directory / activation._DROPIN).write_text("unexpected")
    assert not activation.native_migration_ready(prefix)


def test_untouched_running_participant_can_acknowledge_abort(migrated, monkeypatch):
    from elesim_setup import native_update

    host, _ = migrated
    row = host.execute({"op": "inspect"})
    monkeypatch.setattr(native_update, "device_occupied", lambda _: True)
    monkeypatch.setattr(commands, "lifecycle", lambda *args: dict(owner="trial", state="running"))
    monkeypatch.setattr(native_update, "stopped_native_host", lambda _: pytest.fail("not ours to lock"))
    req = dict(sha=_SHA, job="5" * 32, uuid=row["uuid"], fingerprint=row["fingerprint"])
    assert host.execute(dict(req, op="restore"))["restored"]
    assert host.execute(dict(req, op="unlock"))["released"]


def test_registration_detects_rewritten_release_manifest(migrated):
    host, pin = migrated
    root = host.prefix / "native/releases" / pin["key"]
    (root / "native/libelesim_arm.so").write_bytes(b"unregistered")
    manifest = root / "manifest.json"
    receipt = json.loads(manifest.read_text())
    receipt["files"] = native._inventory(root)
    manifest.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="after registration"):
        pins.launch_pin(host.prefix, "trial", "robot")


@pytest.fixture
def legacy(site, monkeypatch):
    from elesim_setup import native_migration as migration
    prefix, _ = site
    state, original = native.native_installation(prefix)
    (prefix / "tools").mkdir()
    (prefix / "ros").mkdir()
    (prefix / "ros/legacy").write_bytes(b"ros")
    (prefix / "tools/legacy").write_bytes(b"tools")
    paths = []
    for name in ("elesim", "elesim-update", "elesim-robot", "elesim-unitree-bridge", "elesim-net"):
        target = state.bin_path / name
        target.write_bytes(b"#!/usr/bin/env bash\necho legacy\n")
        target.chmod(0o755)
        paths.append(target)
    original.path.unlink()
    write_ownership_manifest(
        prefix=prefix, bin_dir=state.bin_path, edition="general", inventory_roots=(prefix / "apps",),
        managed_roots=(prefix / "apps",), created_roots=(), wrapper_paths=tuple(paths),
        manifest_path=original.path, systemd_units=original.systemd_units,
        install_uuid=original.install_uuid,
    )
    monkeypatch.setattr(migration, "_host", lambda: {})
    monkeypatch.setattr(migration, "require_inactive_units", lambda: None)
    monkeypatch.setattr(activation, "_host_file", lambda path: path)
    monkeypatch.setattr(migration, "checkout_source", lambda *args: None)

    def build(root, *_):
        target = root / "venv/bin/python"
        target.parent.mkdir(parents=True)
        target.touch()
    monkeypatch.setattr(migration, "_build_tools", build)
    return migration, state, prefix


def test_management_only_switch_preserves_legacy_and_roundtrips(legacy):
    migration, state, prefix = legacy
    before = {p.name: p.read_bytes() for p in state.bin_path.iterdir()}
    previous = (prefix / "install-ownership.json").read_bytes()
    legacy_files = migration._fingerprint(prefix)
    result = migration.migrate_tools(prefix, "new", prefix, _SHA, prefix)
    assert result["legacy"] == native._digest(legacy_files)
    assert activation.control_python(prefix) == Path(result["management"])
    assert (state.bin_path / "elesim-native").exists()
    assert "_version-host" in (state.bin_path / "elesim").read_text()
    assert migration._fingerprint(prefix) == legacy_files
    assert not (prefix / "native/instances").exists()
    with pytest.raises(ValueError, match="refresh refused"):
        activation.refuse_legacy_refresh(prefix)
    migration.restore_tools(prefix, "new")
    assert before == {p.name: p.read_bytes() for p in state.bin_path.iterdir()}
    assert previous == (prefix / "install-ownership.json").read_bytes()
    assert not (prefix / "native/control.json").exists()


def test_management_switch_refuses_unknown_wrapper_and_restores_interrupted_publication(legacy, monkeypatch):
    migration, state, prefix = legacy
    wrapper = state.bin_path / "elesim"
    before = wrapper.read_bytes()
    wrapper.write_text("unmanaged")
    with pytest.raises(ValueError, match="wrapper changed"):
        migration.migrate_tools(prefix, "unknown", prefix, _SHA, prefix)
    assert not (prefix / "native").exists()
    wrapper.write_bytes(before)
    publish = migration._replace
    def interrupt(path, content, mode):
        if path.name == "elesim-update" and content != before:
            raise OSError("disk")
        publish(path, content, mode)
    monkeypatch.setattr(migration, "_replace", interrupt)
    with pytest.raises(RuntimeError, match="disk"):
        migration.migrate_tools(prefix, "interrupted", prefix, _SHA, prefix)
    assert wrapper.read_bytes() == before
    assert not (prefix / "native/control.json").exists()
    assert not (state.bin_path / "elesim-native").exists()


def test_secondary_enrollment_preserves_first_pin_and_hardware(migrated):
    host, first = migrated
    old = (host.prefix / "native/instances/trial/state.json").read_bytes()
    args = [host.prefix, "secondary", "secondary-1", first["key"], first["sha"]]
    with pytest.raises(ValueError, match="Unitree"):
        pins.enroll_native(*args, 69, "robot-second", "eno1", (), None)
    with pytest.raises(ValueError, match="separate"):
        pins.enroll_native(*args, _DDS.domain_id, "robot-second", "tailscale0", (), None)
    result = pins.enroll_native(*args, 69, "robot-second", "tailscale0", ("100.64.0.2",), None)
    assert result["key"] == first["key"]
    assert (host.prefix / "native/instances/trial/state.json").read_bytes() == old
    root = host.prefix / "native/instances/secondary/generations/secondary-1"
    settings = yaml.safe_load((root / "installed.yaml").read_text())
    assert settings["dds"]["system_id"] == "secondary" and settings["dds"]["domain_id"] == 69
    assert settings["runtime"]["endpoint_id"] == "robot-second"
    assert settings["go2"]["network_interface"] == "eno1" and settings["arm"]["baudrate"] == 57600
    with pytest.raises(ValueError, match="already exists"):
        pins.enroll_native(*args, 69, "robot-second", "tailscale0", (), None)


@pytest.mark.parametrize("managed", [False, True])
def test_operator_export_to_nonactivating_secondary_robot(migrated, tmp_path, managed, capsys):
    from elesim_connections.connection_manager import (
        ConnectionTopology, DdsEndpoint, DdsGraphSettings, DeploymentUnit, ManagedHost, RoleAssignment,
    )
    from elesim_connections.security_authority import Sros2Authority
    from elesim_setup.instance_update import HostUpdate
    from test_security_authority import FakeRos2SecurityRunner
    from test_secure_deployment import _ssh

    host, first = migrated
    prefix, operator = host.prefix, tmp_path / "operator"
    original = prefix / "native/instances/trial/state.json"
    before = original.read_bytes()
    topology = ConnectionTopology("secondary", "sros2" if managed else "trusted-network", (
        ManagedHost("operator", True, DdsEndpoint("100.64.0.1", "tailscale0"), None,
                    (RoleAssignment("ui", "ui-main"),)),
        ManagedHost("jetson", False, DdsEndpoint("100.64.0.2", "tailscale0"), _ssh(), jetson=True,
                    units=(DeploymentUnit("runtime", (RoleAssignment("pilot", "pilot-main"),)),
                           DeploymentUnit("robot-native", (RoleAssignment("robot", "robot-second"),),
                                          install_mode="native", lifecycle="systemd", install_root=str(prefix),
                                          bin_dir=str(host.state.bin_path), install_uuid=host.owner.install_uuid))),
    ), dds_graph=DdsGraphSettings(domain_id=69, discovery_mode="static"))
    topology.save(operator / "connections/secondary/topology.json")
    output = tmp_path / "handoff"
    export = ["--prefix", str(operator), "--system", "secondary", "export-enrollment",
              "--host-id", "jetson", "--output", str(output)]
    onboard = ["--prefix", str(prefix), "--system", "secondary", "enroll-plan",
               "--key", first["key"], "--sha", first["sha"], "--job", "new-robot",
               "--plan", str(output / "enrollment.json"), "--plan-sha256"]
    if managed:
        # The existing fixture emits text placeholders only, with no ROS or keys.
        runner = FakeRos2SecurityRunner()
        def simulate(command):
            assert command[1] == "ROS_DOMAIN_ID=69"
            runner(("env", "ROS_DOMAIN_ID=0", *command[2:]))
        authority = Sros2Authority(operator / "authority/secondary", runner=simulate)
        generation = authority.begin_generation("secondary", generation="g-second", domain_id=69)
        identities = tuple(generation.create_enclave(a.role, a.endpoint_id)
                           for a in topology.host("jetson").assignments)
        generation.stage_host_bundle("jetson", identities)
        mixed = generation.publish() / "bundles/jetson"
        export += ["--generation", "g-second"]
        with pytest.raises(ValueError, match="Robot-only"):
            pins.enroll_native(prefix, "secondary", "new-robot", first["key"], first["sha"],
                               69, "robot-second", "tailscale0", (), mixed)
        assert not (prefix / "maintenance/updates/new-robot").exists()
    assert pins.main(export) == 0
    result = json.loads(capsys.readouterr().out)
    assert not (prefix / "native/instances/secondary").exists()
    assert not any("pilot" in str(p.relative_to(output)) or p.name == "private" for p in output.rglob("*"))
    assert "operator@" not in json.dumps(result) and "identity" not in json.dumps(result)
    with pytest.raises(ValueError, match="digest mismatch"):
        pins.main([*onboard, "0" * 64])
    plan = output / "enrollment.json"
    reviewed = plan.read_bytes()
    plan.write_text(json.dumps(dict(json.loads(reviewed), install_uuid="different-installation")))
    with pytest.raises(ValueError, match="installation or system mismatch"):
        pins.main([*onboard, native.file_sha256(plan)])
    plan.write_bytes(reviewed)
    if managed:
        assert authority.active() is None
        cert = output / "security/keystore/public/identity_ca.cert.pem"
        contents = cert.read_bytes()
        cert.write_text("tampered")
        with pytest.raises(SecurityAuthorityError, match="digest"):
            pins.main([*onboard, result["sha256"]])
        cert.write_bytes(contents)
    assert not (prefix / "native/instances/secondary").exists()
    assert pins.main([*onboard, result["sha256"]]) == 0
    enrolled = HostUpdate(prefix, "secondary").execute({"op": "inspect"})
    assert enrolled["active"] is False and enrolled["endpoints"] == {"robot": "robot-second"}
    assert enrolled["dds"]["static_peers"] == list(topology.discovery_peers("jetson"))
    assert enrolled["security"] == topology.security_profile and enrolled["dds"]["domain_id"] == 69
    assert original.read_bytes() == before
    if managed:
        assert authority.active() is None and enrolled["generation"] == "g-second"
    with pytest.raises(ValueError, match="already exists"):
        pins.main([*onboard, result["sha256"]])


def test_check_start_requires_exact_enrollment_and_reusable_artifact(migrated, monkeypatch):
    host, pin = migrated
    current = host.execute(dict(op="inspect", sha=pin["sha"], reuse=pin["key"]))
    assert "blocked" not in current
    assert "rollback" in host.execute(dict(op="inspect", sha=pin["sha"], reuse="d" * 64))["blocked"]
    assert "endpoint" in host.execute(dict(op="inspect", robot_id="other"))["blocked"]
    token = dict(system="trial", binding=native._digest(pin), key=pin["key"])
    monkeypatch.setattr(activation, "_ticket", lambda _: token)
    request = dict(op="check-start", dds=current["dds"], robot_id="robot-go2")
    assert host.execute(request)["key"] == pin["key"]
    for field, value in (("domain_id", 33), ("interface", "eth8"), ("static_peers", ["a"])):
        with pytest.raises(ValueError, match="topology"):
            host.execute(dict(request, dds={**request["dds"], field: value}))


def test_prepublication_acl_failure_leaves_previous_pin(migrated, site, monkeypatch):
    host, first = migrated
    prefix, source = site
    key = native.publish_native_candidate(prefix, source, "f" * 40, _JOB)
    target = pins.restage_native_binding(prefix, "trial", key, "f" * 40, "acl-job", first)
    pointer = prefix / "native/instances/trial/state.json"
    old = pointer.read_bytes()
    def denied(base, system, binding, *, pointer, provision):
        assert pointer.name.startswith(".native-") and provision and binding == target
        raise ValueError("missing ACL")
    monkeypatch.setattr(pins, "check_access", denied)
    with pytest.raises(ValueError, match="missing ACL"):
        pins.select_native_instance(host.prefix, "trial", target, first)
    assert pointer.read_bytes() == old and not list(pointer.parent.glob(".native-*"))


@pytest.fixture
def fake_services(migrated, monkeypatch):
    from contextlib import nullcontext
    host, pin = migrated
    active = set()
    requests = []
    def show(name):
        running = name in active
        return dict(ActiveState="active" if running else "inactive", MainPID="42" if running else "0",
                    InvocationID="a" * 32)
    def request(action):
        requests.append(action)
        if action == "start":
            active.update(activation._UNITS)
        else:
            active.clear()
    ticket = dict(system="trial", binding=native._digest(pin), key=pin["key"],
                  install_uuid=pin["install_uuid"], deployment="d" * 32)
    monkeypatch.setattr(activation, "_lifetime_fd", lambda *args: nullcontext())
    monkeypatch.setattr(activation, "_ticket", lambda _: ticket)
    monkeypatch.setattr(commands, "_show", show)
    monkeypatch.setattr(commands, "_request", request)
    monkeypatch.setattr(commands, "_held", lambda name: name in active)
    return host, pin, active, requests, ticket


def test_owner_ticket_prevents_cross_instance_start_stop_and_logs(fake_services):
    host, pin, _, requests, _ = fake_services
    def action(system, op):
        return commands.lifecycle(host.prefix, system, pin["install_uuid"], op)
    assert action("trial", "status")["state"] == "inactive"
    assert action("trial", "start")["state"] == "running"
    assert action("trial", "status")["network"] == {"robot_id": "robot-go2"}
    seen = action("other", "status")
    assert seen["owner"] == "trial" and not seen["running_roles"]
    for op in ("stop", "start", "logs"):
        with pytest.raises(ValueError, match="does not own"):
            action("other", op)
    with pytest.raises(ValueError, match="occupied"):
        action("trial", "start")
    assert action("trial", "stop")["state"] == "inactive"
    assert requests == ["start", "stop"]


def test_drift_or_unmanaged_service_blocks_control(fake_services, monkeypatch):
    host, pin, active, requests, ticket = fake_services
    args = (host.prefix, "trial", pin["install_uuid"])
    with pytest.raises(ValueError, match="UUID"):
        commands.lifecycle(host.prefix, "trial", "other", "start")
    active.add(activation._UNITS[0])
    assert commands.lifecycle(*args, "status")["state"] == "degraded"
    ticket["binding"] = "unrelated"
    with pytest.raises(ValueError, match="owner"):
        commands.lifecycle(*args, "stop")
    monkeypatch.setattr(commands, "_held", lambda _: False)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        commands.lifecycle(*args, "stop")
    assert requests == []


def test_standalone_demo_is_rejected_before_any_native_build(site, monkeypatch):
    prefix, source = site
    (source / "installer/demo").mkdir(parents=True)
    monkeypatch.setattr(native, "_build", lambda *_: pytest.fail("standalone demo entered Robot build"))
    with pytest.raises(ValueError, match="standalone"):
        native.publish_native_candidate(prefix, source, _SHA, _JOB)
    assert not (prefix / "native").exists()


def test_posix_mask_and_named_user_precedence(tmp_path, monkeypatch):
    import os
    from elesim_setup import native_access as access

    path = tmp_path / "private"
    path.touch(mode=0o640)
    uid = os.geteuid() + 50
    reader = access.Account(uid, frozenset({os.getegid()}))
    monkeypatch.setattr(access, "_acl", lambda _: [(2, 7, uid), (4, 0, 0)])
    assert access._rights(path, path.stat(), reader) == 4
    monkeypatch.setattr(access, "_acl", lambda _: [(2, 0, uid), (4, 4, 0)])
    assert access._rights(path, path.stat(), reader) == 0


def test_bridge_acl_authorization_and_key_refusal(migrated, monkeypatch):
    import os
    from elesim_setup import native_access as access

    host, pin = migrated
    pin = dict(pin, generation="g-trial")
    root = host.prefix / "native/instances/trial/generations" / pin["job_id"]
    private = root / "keystore"
    private.mkdir(mode=0o700)
    overlay = host.prefix / "unitree/install"
    overlay.mkdir(parents=True)
    (overlay / "setup.bash").touch()
    config = yaml.safe_load((root / "installed.yaml").read_text())
    config["go2"].update(ros_workspace=str(overlay.parent), enabled=True)
    config["runtime"]["use_go2"] = True
    users = access.service_users(config)
    policy = {"service_users": users, "grant_native_acl": False}
    bridge = os.geteuid() + 50
    pointer = root / "binding.json"
    monkeypatch.setattr(access, "_read_yaml", lambda _: config)
    monkeypatch.setattr(access, "read_json_object", lambda _: policy)
    monkeypatch.setattr(activation, "_host_file", lambda p: p)
    monkeypatch.setattr(access.Account, "lookup", lambda user: access.Account(
        bridge if user == users["unitree-bridge"] else os.geteuid(), frozenset()))
    monkeypatch.setattr(access, "_paths", lambda *_: [(pointer, 4)])
    monkeypatch.setattr(access, "_acl", lambda _: [])
    granted = []
    def rights(path, info, account):
        if account.uid != bridge:
            return 7
        if path == pointer:
            return 4 if granted else 0
        if path == private:
            return 0 if len(granted) < 2 else 5
        return 5
    def grant(args, **options):
        assert args == ["/usr/bin/setfacl", "-m", f"u:{bridge}:r--", "--", pointer]
        granted.append(pointer)
    monkeypatch.setattr(access, "_rights", rights)
    monkeypatch.setattr(access.subprocess, "run", grant)
    with pytest.raises(ValueError, match="missing unitree-bridge"):
        access.check_access(host.prefix, "trial", pin, provision=True)
    policy["grant_native_acl"] = True
    access.check_access(host.prefix, "trial", pin, provision=True)
    access.check_access(host.prefix, "trial", pin)
    assert granted == [pointer]
    granted.append(private)
    with pytest.raises(ValueError, match="credentials"):
        access.check_access(host.prefix, "trial", pin)


def test_no_lock_does_not_prove_stopped(site, monkeypatch):
    from contextlib import nullcontext

    prefix, _ = site
    monkeypatch.setattr(activation, "native_migration_ready", lambda _: True)
    monkeypatch.setattr(activation, "_lifetime_fd", lambda *args: nullcontext())
    def busy():
        raise ValueError("legacy service still active")
    monkeypatch.setattr(activation, "require_inactive_units", busy)
    with pytest.raises(ValueError, match="legacy service"):
        activation.device_occupied(prefix)
    with pytest.raises(ValueError, match="legacy service"), activation.stopped_native_host(prefix):
        pytest.fail("unmanaged service accepted")


def test_inverted_bends_require_explicit_restage(site):
    prefix, source = site
    profile = prefix / "apps/robot/config/installed.yaml"
    old = yaml.safe_load(profile.read_text())
    old["arm"]["motor_direction"] = [1, 1, 1, -1]
    profile.write_text(yaml.safe_dump(old))
    key = native.publish_native_candidate(prefix, source, _SHA, _JOB)
    initial = pins.prepare_native_instance(prefix, "trial", key, _SHA, _JOB)
    generations = prefix / "native/instances/trial/generations"
    def read_arm(job):
        return yaml.safe_load((generations / job / "installed.yaml").read_text())["arm"]
    pins.restage_native_binding(prefix, "trial", key, _SHA, "preserved", initial)
    assert read_arm("preserved") == read_arm(_JOB)
    pins.restage_native_binding(prefix, "trial", key, _SHA, "inverted", initial,
                                adopt_inverted_bends=True)
    assert read_arm("inverted") == dict(read_arm(_JOB), motor_direction=[1, 1, -1, 1])
    with pytest.raises(ValueError, match="different arm settings"):
        pins.restage_native_binding(prefix, "trial", key, _SHA, "inverted", initial)
