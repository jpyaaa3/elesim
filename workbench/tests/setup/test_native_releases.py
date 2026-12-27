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
from elesim_setup._security_storage import SecurityAuthorityError
from elesim_setup.ownership import SystemdUnitOwnership, write_ownership_manifest
from elesim_setup.state import DdsSettings

_SHA = "a" * 40
_JOB = "test-123"
_DDS = DdsSettings(interface="tailscale0", system_id="trial")


@pytest.fixture
def site(local_state, monkeypatch):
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
        (units / name).write_text("legacy unit")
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
                                     dds=replace(_DDS, system_id="demo", domain_id=71))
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
    _, source = site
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

    token = dict(system="trial", binding=native._digest(pin))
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
    assert (draft / "elesim-native.conf").read_text().count("0644 root root") == 3
    assert not pins.native_status(prefix, "trial")["selected"]
    with pytest.raises(ValueError, match="migration"):
        pins.initialize_native(prefix, "trial", job)
    for name in activation._UNITS:
        directory = name + ".d"
        shutil.copytree(draft / directory, activation._UNIT_DIR / directory)
        assert "elesim_setup.native_activation" in (draft / directory / activation._DROPIN).read_text()
        (prefix / name.replace(".service", ".role.lock")).touch()
    activation._LOCK.touch()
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
