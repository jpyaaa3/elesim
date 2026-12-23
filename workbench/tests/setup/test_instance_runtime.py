from __future__ import annotations

import hashlib
import json
import shutil
import threading
import tempfile
import time
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from elesim_setup.configuration import generate_role_configs
from elesim_setup.container_installer import ContainerInstaller
from elesim_setup.instance_identity import container_name, image_reference, project_name, service_key
from elesim_setup.instance_runtime import InstanceRuntime
from elesim_setup.instance_security import SecurityAuthorityError, stage_instance_security
from elesim_setup.instances import InstanceEndpoint, InstanceState
from elesim_setup.releases import ReleaseManifest, publish_release, release_key, runtime_data_digest
from elesim_setup.state import ContainerNetworkSettings, DdsSettings


INSTALL = "01234567-89ab-cdef-0123-456789abcdef"


def _state(factory, **kwargs):
    kwargs.setdefault(
        "container_network",
        ContainerNetworkSettings(
            mode="direct-host", docker_context="default", docker_engine_id="engine"
        ),
    )
    return factory(**kwargs)


def _release(
    state,
    tmp_path: Path,
    *,
    tokens_text: str = "abc",
    large_sentinel: bool = False,
) -> ReleaseManifest:
    source = tmp_path / "release-data"
    (source / "config").mkdir(parents=True)
    (source / "data").mkdir()
    (source / "data" / "model.bin").write_bytes(tokens_text.encode())
    if large_sentinel:
        (source / "data" / "large-sentinel.bin").write_bytes(b"sentinel" * 131072)
    for role in state.roles:
        shutil.copytree(state.prefix_path / "apps" / role / "config", source / "config" / role)
    roles = ("pilot", "sim", "ui")
    tokens = {role: value for role, value in zip(roles, tokens_text)}
    fingerprints = {role: tokens[role] * 64 for role in roles}
    manifest = ReleaseManifest(
        INSTALL,
        "git-" + "a" * 40,
        "linux/amd64",
        {role: image_reference(INSTALL, role, fingerprints[role]) for role in roles},
        {role: "sha256:" + tokens[role] * 64 for role in roles},
        fingerprints,
        runtime_data_digest(source),
    )
    publish_release(state.prefix_path, manifest, source)
    return manifest


def _instance(system: str, release: ReleaseManifest, domain: int) -> InstanceState:
    return InstanceState(
        system,
        release_key(release),
        tuple(InstanceEndpoint(role, f"{system}-{role}") for role in ("pilot", "sim", "ui")),
        domain,
    )


@pytest.mark.parametrize("preflight", [True, False])
@pytest.mark.parametrize("probe_result", [0, 7])
@pytest.mark.parametrize("with_ui", [True, False])
def test_scoped_viewer_checks_before_up_and_cleans_failed_or_probe_grant(local_state, tmp_path, monkeypatch, preflight, probe_result, with_ui):
    state = _state(local_state, roles=("sim", "ui") if with_ui else ("sim",))
    runtime = InstanceRuntime(state, INSTALL)
    endpoints = (InstanceEndpoint("sim", "sim-one"),) + ((InstanceEndpoint("ui", "ui-one"),) if with_ui else ())
    instance = InstanceState("viewer", "a" * 64, endpoints, 0, viewer=True)
    target = tmp_path / "wrappers"
    events = tmp_path / "events"
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    docker = fake_bin / "docker"
    docker.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$*" >> "$TEST_EVENTS"\n'
        f'if [[ "$*" == *--elesim-viewer-preflight* ]]; then exit {probe_result}; fi\n'
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake_bin) + ":/usr/bin:/bin")
    monkeypatch.setenv("TEST_EVENTS", str(events))
    monkeypatch.setattr("elesim_setup.instance_runtime._docker_backend_guard", lambda *args: "")
    monkeypatch.setattr("elesim_setup.instance_runtime.compose_owner_guard", lambda *args, **kwargs: "")
    monkeypatch.setattr(runtime, "_with_operation_lock", lambda script, *args: script)
    monkeypatch.setattr("elesim_setup.instance_runtime._viewer_xhost_function", lambda *args, **kwargs:
        'viewer_xhost_cleanup_on_failure=1\nviewer_xhost_enable() { echo enable >> "$TEST_EVENTS"; }\n'
        'viewer_xhost_cleanup() { echo cleanup >> "$TEST_EVENTS"; }\n')
    runtime._write_wrappers(target, instance, tuple(service_key("viewer", endpoint.endpoint_id) for endpoint in endpoints))
    script = target / "bin/up"
    subprocess.run(["bash", "-n", str(script)], check=True)
    result = subprocess.run(["bash", str(script), "--preflight" if preflight else "--no-build"], check=False)
    assert result.returncode == probe_result
    lines = events.read_text().splitlines()
    assert lines[0] == "enable"
    assert "--elesim-viewer-preflight" in lines[1]
    assert " run --rm -T --no-deps " in lines[1]
    assert " run --rm -T --no-deps --no-build " not in lines[1]
    if with_ui and probe_result == 0:
        assert "--entrypoint python3" in lines[2]
        assert "elesim_ui.graphics" in lines[2]
    if preflight or probe_result:
        assert lines[-1] == "cleanup"
        assert not any(" up -d " in line for line in lines)
    else:
        assert " up -d --no-build " in lines[-1]


@pytest.mark.parametrize('image,expected', [('legacy', 0), ('current', 0), ('broken-graphics', 23)])
def test_ui_preflight_preserves_pinned_legacy_images_and_checks_supported_images(
    local_state, tmp_path, monkeypatch, image, expected,
):
    state = _state(local_state, roles=('ui',))
    runtime = InstanceRuntime(state, INSTALL)
    instance = InstanceState('pinned', 'a'*64, (InstanceEndpoint('ui', 'ui-one'),), 0)
    package_root = tmp_path/'ui-modules'
    package = package_root/'elesim_ui'
    package.mkdir(parents=True)
    (package/'__init__.py').write_text('')
    if image != 'legacy':
        (package/'graphics.py').write_text(
            'print("graphics probe executed")\n'+('raise SystemExit(23)\n' if expected else ''))
    events = tmp_path/'events'
    fake_bin = tmp_path/'fake-bin'
    fake_bin.mkdir()
    docker = fake_bin/'docker'
    docker.write_text(f'#!{sys.executable}\n'+'''
import os, subprocess, sys
args = sys.argv[1:]
with open(os.environ['TEST_EVENTS'], 'a') as handle:
    handle.write(' '.join(args)+'\\n')
if '--elesim-ui-preflight' in args:
    if os.environ['TEST_UI_IMAGE'] == 'legacy':
        print('unrecognized arguments: --elesim-ui-preflight', file=sys.stderr)
        sys.exit(2)
    # A fake container sees only its fixture package, including when this test
    # runs in the all-project development venv with editable role finders.
    sys.exit(subprocess.run([sys.executable, '-S', '-m', 'elesim_ui.graphics']).returncode)
if '--entrypoint' in args:
    index = args.index('--entrypoint')
    assert args[index+1] == 'python3'
    sys.exit(subprocess.run([sys.executable, '-S', *args[index+3:]]).returncode)
''')
    docker.chmod(0o755)
    monkeypatch.setenv('PATH', str(fake_bin)+':/usr/bin:/bin')
    monkeypatch.setenv('TEST_EVENTS', str(events))
    monkeypatch.setenv('TEST_UI_IMAGE', image)
    monkeypatch.setenv('PYTHONPATH', str(package_root))
    monkeypatch.setattr('elesim_setup.instance_runtime._docker_backend_guard', lambda *args: '')
    monkeypatch.setattr('elesim_setup.instance_runtime.compose_owner_guard', lambda *args, **kwargs: '')
    monkeypatch.setattr(runtime, '_with_operation_lock', lambda script, *args: script)
    monkeypatch.setattr('elesim_setup.instance_runtime._viewer_xhost_function', lambda *args, **kwargs:
        'viewer_xhost_cleanup_on_failure=1\nviewer_xhost_enable() { echo enable >> "$TEST_EVENTS"; }\n'
        'viewer_xhost_cleanup() { echo cleanup >> "$TEST_EVENTS"; }\n')
    target = tmp_path/'wrappers'
    runtime._write_wrappers(target, instance, (service_key('pinned', 'ui-one'),))
    result = subprocess.run(['bash', str(target/'bin/up'), '--no-build'], capture_output=True, text=True)
    assert result.returncode == expected, result.stderr
    lines = events.read_text().splitlines()
    assert any(' up -d --no-build ' in line for line in lines) == (expected == 0)
    if image != 'legacy':
        assert 'graphics probe executed' in result.stdout
    if expected:
        assert lines[-1] == 'cleanup'


def _write_sidecar_base_compose(state) -> None:
    """Publish the exact install-level sidecar used by scoped instances."""

    installer = ContainerInstaller(state, state_path=state.state_path, dry_run=True)
    installer._install_uuid = INSTALL
    installer._special_container_names["tailscale"] = container_name(INSTALL, "tailscale")
    compose = state.prefix_path / "containers" / "compose.yaml"
    compose.parent.mkdir(parents=True, exist_ok=True)
    compose.write_text(
        yaml.safe_dump(
            {"name": project_name(INSTALL), "services": {"tailscale": installer._tailscale_service()}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def test_instances_coexist_and_removal_preserves_other_system(local_state, tmp_path: Path, monkeypatch):
    state = _state(local_state, roles=("pilot", "sim", "ui"))
    state.prefix_path.mkdir(parents=True)
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role, state.prefix_path / "apps" / role / "config", dirs_exist_ok=True)
    generate_role_configs(state)
    release = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    # Model the tools container: only the install bind mount is writable.
    mkdtemp = tempfile.mkdtemp
    stages = []

    def scoped_mkdtemp(*args, **kwargs):
        if Path(kwargs["dir"]) != state.prefix_path:
            raise PermissionError("staging outside the writable install mount")
        stage = mkdtemp(*args, **kwargs)
        stages.append(Path(stage))
        return stage

    monkeypatch.setattr("elesim_setup.instance_runtime.tempfile.mkdtemp", scoped_mkdtemp)
    runtime.register(_instance("alpha", release, 11))
    compose_bytes = (state.prefix_path / "containers/compose.instances.yaml").read_bytes()
    assert str(state.prefix_path).encode() in compose_bytes and b".instance-" not in compose_bytes
    services = tuple(
        service_key("alpha", f"alpha-{role}") for role in ("pilot", "sim", "ui")
    )
    for wrapper_name in ("up", "down", "logs", "status"):
        wrapper = (state.prefix_path / "instances/alpha/bin" / wrapper_name).read_text()
        assert "expected_docker_context=default" in wrapper
        assert "expected_docker_engine_id=engine" in wrapper
        assert "expected_project=elesim-runtime-0123456789abcdef" in wrapper
        assert "expected_compose=" in wrapper
        for service in services:
            assert service in wrapper
            assert container_name(INSTALL, service) in wrapper
        assert "down --remove-orphans" not in wrapper
    down_wrapper = (state.prefix_path / "instances/alpha/bin/down").read_text()
    assert "--progress quiet stop" in down_wrapper
    status_wrapper = (state.prefix_path / "instances/alpha/bin/status").read_text()
    for role, service in zip(("pilot", "sim", "ui"), services):
        assert f"{service}) printf '%s\\n' {role}" in status_wrapper
    assert "unexpected instance service" in status_wrapper
    runtime.register(_instance("beta", release, 11))
    registered = runtime._read_instances()
    assert registered["alpha"].domain_id == registered["beta"].domain_id
    alpha_runtime_path = (
        state.prefix_path
        / "instances/alpha/endpoints/alpha-pilot/config/runtime.installed.yaml"
    )
    beta_runtime_path = (
        state.prefix_path
        / "instances/beta/endpoints/beta-pilot/config/runtime.installed.yaml"
    )
    alpha_runtime = yaml.safe_load(alpha_runtime_path.read_text())
    beta_runtime = yaml.safe_load(beta_runtime_path.read_text())
    assert alpha_runtime["dds"]["system_id"] == "alpha"
    assert beta_runtime["dds"]["system_id"] == "beta"
    assert alpha_runtime["dds"]["domain_id"] == beta_runtime["dds"]["domain_id"] == 11
    beta_before = {
        path.relative_to(state.prefix_path / "instances/beta").as_posix(): path.read_bytes()
        for path in (state.prefix_path / "instances/beta").rglob("*")
        if path.is_file()
    }
    release_before = (state.prefix_path / "releases" / release_key(release) / "manifest.json").read_bytes()
    runtime.remove("alpha", verifier=lambda compose, project, services: {service: False for service in services})
    assert not (state.prefix_path / "instances/alpha").exists()
    assert beta_before == {
        path.relative_to(state.prefix_path / "instances/beta").as_posix(): path.read_bytes()
        for path in (state.prefix_path / "instances/beta").rglob("*")
        if path.is_file()
    }
    assert release_before == (state.prefix_path / "releases" / release_key(release) / "manifest.json").read_bytes()
    assert len(stages) == 3
    assert all(not stage.exists() for stage in stages)


def test_large_release_data_is_read_only_and_not_staged(local_state, tmp_path: Path):
    state = _state(local_state, roles=("pilot",))
    state.prefix_path.mkdir(parents=True)
    shutil.copytree(state.source_path / "payload/config/pilot", state.prefix_path / "apps/pilot/config")
    generate_role_configs(state)
    release = _release(state, tmp_path, large_sentinel=True)
    runtime = InstanceRuntime(state, INSTALL)
    instance = InstanceState(
        "alpha", release_key(release), (InstanceEndpoint("pilot", "alpha-pilot"),), 11
    )
    observed: list[Path] = []

    def inject(step: str) -> None:
        if step == "before-commit":
            observed.extend(state.prefix_path.glob(".instance-alpha-*"))
            assert len(observed) == 1
            stage = observed[0]
            assert not (stage / "releases").exists()
            assert not list(stage.rglob("large-sentinel.bin"))
            raise RuntimeError(step)

    with pytest.raises(RuntimeError, match="before-commit"):
        runtime.register(instance, fail=inject)
    assert all(not stage.exists() for stage in observed)
    assert (state.prefix_path / "releases" / release_key(release) / "data" / "data" / "large-sentinel.bin").is_file()


def test_other_system_active_security_link_is_not_traversed(local_state, tmp_path: Path):
    state = _state(local_state, roles=("pilot", "sim", "ui"))
    state.prefix_path.mkdir(parents=True)
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role, state.prefix_path / "apps" / role / "config", dirs_exist_ok=True)
    generate_role_configs(state)
    release = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    runtime.register(_instance("beta", release, 12))
    outside = tmp_path / "authority"
    outside.mkdir()
    current = state.prefix_path / "instances/beta/security/current"
    current.parent.mkdir(parents=True)
    current.symlink_to(outside, target_is_directory=True)
    inode = current.lstat().st_ino
    runtime.register(_instance("alpha", release, 11))
    assert current.is_symlink() and current.lstat().st_ino == inode
    assert not any(outside.iterdir())


def test_same_release_replace_preserves_target_security_link(local_state, tmp_path: Path):
    state = _state(local_state, roles=("pilot", "sim", "ui"))
    state.prefix_path.mkdir(parents=True)
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role, state.prefix_path / "apps" / role / "config", dirs_exist_ok=True)
    generate_role_configs(state)
    release = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    original = _instance("alpha", release, 11)
    runtime.register(original)
    outside = tmp_path / "authority"
    outside.mkdir()
    current = state.prefix_path / "instances/alpha/security/current"
    current.parent.mkdir(parents=True)
    current.symlink_to(outside, target_is_directory=True)
    inode = current.lstat().st_ino
    runtime.replace(InstanceState("alpha", release_key(release), original.endpoints, 12))
    assert current.is_symlink() and current.lstat().st_ino == inode


def test_different_release_replace_refuses_active_security(local_state, tmp_path: Path):
    state = _state(local_state, roles=("pilot", "sim", "ui"))
    state.prefix_path.mkdir(parents=True)
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role, state.prefix_path / "apps" / role / "config", dirs_exist_ok=True)
    generate_role_configs(state)
    first = _release(state, tmp_path / "first")
    second = _release(state, tmp_path / "second", tokens_text="def")
    runtime = InstanceRuntime(state, INSTALL)
    original = _instance("alpha", first, 11)
    runtime.register(original)
    outside = tmp_path / "authority"
    outside.mkdir()
    current = state.prefix_path / "instances/alpha/security/current"
    current.parent.mkdir(parents=True)
    current.symlink_to(outside, target_is_directory=True)
    state_before = (state.prefix_path / "instances/alpha/state.json").read_bytes()
    changed = InstanceState("alpha", release_key(second), original.endpoints, 12)
    with pytest.raises(ValueError, match="security"):
        runtime.replace(changed)
    assert state_before == (state.prefix_path / "instances/alpha/state.json").read_bytes()
    assert current.is_symlink()


def test_sros2_register_publishes_external_security_result_atomically(local_state, tmp_path: Path):
    state, runtime, _, make = _managed_runtime(local_state, tmp_path)
    instance, result = make("alpha", 11, "g1")
    runtime.register(instance, security_result=result)
    current = state.prefix_path / "instances/alpha/security/current"
    assert current.is_symlink() and current.readlink() == Path("generations/g1")
    assert (state.prefix_path / "instances/alpha/endpoints/alpha-pilot/config/runtime.installed.yaml").is_file()


def test_sros2_register_revalidates_external_generation_contents(local_state, tmp_path: Path):
    state, runtime, _, make = _managed_runtime(local_state, tmp_path)
    instance, result = make("alpha", 11, "g1")
    private = result.root / "apps/pilot/keystore/public/ca.key.pem"
    private.write_text("authority-private")
    payload = json.loads(result.manifest.read_text(encoding="utf-8"))
    relative = private.relative_to(result.root).as_posix()
    payload["files"][relative] = hashlib.sha256(private.read_bytes()).hexdigest()
    result.manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SecurityAuthorityError, match="private material"):
        runtime.register(instance, security_result=result)
    assert not (state.prefix_path / "instances/alpha/state.json").exists()


def test_same_process_install_lock_serializes_threads(local_state):
    state = _state(local_state, roles=("pilot",))
    state.prefix_path.mkdir(parents=True)
    runtime = InstanceRuntime(state, INSTALL)
    entered = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()

    def first():
        with runtime._lock_file(runtime.install_lock):
            entered.set()
            release.wait(2)

    def second():
        with runtime._lock_file(runtime.install_lock):
            second_entered.set()

    first_thread = threading.Thread(target=first)
    second_thread = threading.Thread(target=second)
    first_thread.start()
    assert entered.wait(1)
    second_thread.start()
    time.sleep(0.05)
    assert not second_entered.is_set()
    release.set()
    first_thread.join(2)
    second_thread.join(2)
    assert second_entered.is_set()


def test_tailscale_sidecar_aggregate_fails_closed(local_state, tmp_path: Path):
    state = _state(local_state,
        roles=("pilot",),
        container_network=ContainerNetworkSettings(
            mode="tailscale-sidecar",
            docker_context="default",
            docker_engine_id="engine",
            tailscale_hostname="node",
                tailscale_state_dir=str(tmp_path / "install" / "secrets" / "tailscale"),
        ),
    )
    with pytest.raises(ValueError, match="B5|tailscale-sidecar|Tailscale sidecar"):
        InstanceRuntime(state, INSTALL)


def test_two_instances_share_one_sidecar_and_instance_stop_remove_is_scoped(
    local_state, tmp_path: Path
):
    state = _state(
        local_state,
        roles=("pilot",),
        container_network=ContainerNetworkSettings(
            mode="tailscale-sidecar",
            docker_context="default",
            docker_engine_id="engine",
            tailscale_hostname="node",
            tailscale_state_dir=str(tmp_path / "install" / "secrets" / "tailscale"),
        ),
    )
    state.prefix_path.mkdir(parents=True)
    shutil.copytree(state.source_path / "payload/config/pilot", state.prefix_path / "apps/pilot/config")
    generate_role_configs(state)
    release = _release(state, tmp_path)
    _write_sidecar_base_compose(state)

    runtime = InstanceRuntime(state, INSTALL)
    alpha = InstanceState(
        "alpha", release_key(release), (InstanceEndpoint("pilot", "alpha-pilot"),), 11
    )
    beta = InstanceState(
        "beta", release_key(release), (InstanceEndpoint("pilot", "beta-pilot"),), 12
    )
    runtime.register(alpha, release)
    runtime.register(beta, release)
    payload = yaml.safe_load(
        (state.prefix_path / "containers/compose.instances.yaml").read_text(encoding="utf-8")
    )
    services = payload["services"]
    assert tuple(key for key in services if key == "tailscale") == ("tailscale",)
    assert services["tailscale"]["container_name"] == container_name(INSTALL, "tailscale")
    alpha_key = service_key("alpha", "alpha-pilot")
    beta_key = service_key("beta", "beta-pilot")
    assert services[alpha_key]["network_mode"] == "service:tailscale"
    assert services[beta_key]["network_mode"] == "service:tailscale"
    assert services[alpha_key]["depends_on"] == {"tailscale": {"condition": "service_healthy"}}
    assert services[beta_key]["depends_on"] == {"tailscale": {"condition": "service_healthy"}}

    down = (state.prefix_path / "instances/alpha/bin/down").read_text(encoding="utf-8")
    assert f"stop {alpha_key}" in down
    assert f"rm -f -s {alpha_key}" in down
    assert "stop tailscale" not in down
    assert "rm -f -s tailscale" not in down
    assert container_name(INSTALL, "tailscale") in down  # ownership guard only

    checked: list[tuple[str, ...]] = []
    runtime.remove(
        "alpha",
        verifier=lambda compose, project, target: (
            checked.append(target) or {service: False for service in target}
        ),
    )
    assert checked == [(alpha_key,)]
    remaining = yaml.safe_load(
        (state.prefix_path / "containers/compose.instances.yaml").read_text(encoding="utf-8")
    )["services"]
    assert "tailscale" in remaining
    assert beta_key in remaining
    assert alpha_key not in remaining


def test_unpinned_docker_backend_is_rejected(local_state):
    state = local_state(roles=("pilot",))
    with pytest.raises(ValueError, match="pinned Docker context"):
        InstanceRuntime(state, INSTALL)


@pytest.mark.parametrize("failure", [None, "after-instance", "after-compose"], ids=["success", "after-instance", "after-compose"])
def test_release_replacement_preserves_endpoint_cache_inodes(local_state, tmp_path, failure):
    state = _state(local_state, roles=("pilot", "sim", "ui"))
    state.prefix_path.mkdir(parents=True)
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role,
                        state.prefix_path / "apps" / role / "config", dirs_exist_ok=True)
    generate_role_configs(state)
    release = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    original = _instance("alpha", release, 11)
    runtime.register(original)
    caches = []
    for endpoint in original.endpoints:
        cache = state.prefix_path / "instances/alpha/endpoints" / endpoint.endpoint_id / "cache"
        if endpoint.role == "pilot":
            paths = cache.parent / "pilot-state"
            paths.mkdir(exist_ok=True)
            record = paths / "path.json"
            record.write_bytes(b"saved path")
            saved_inode = record.stat().st_ino
        kernel = cache / "compiled-kernel.bin"
        kernel.write_bytes(b"cached kernel must survive")
        caches.append((cache, cache.stat().st_ino, kernel, kernel.stat()))
    next_root = tmp_path / "next"
    next_root.mkdir()
    next_release = _release(state, next_root, tokens_text="def")
    changed = replace(original, release_key=release_key(next_release), domain_id=12)
    assert changed.release_key != original.release_key
    assert runtime._read_instances()["alpha"].release_key == original.release_key, (
        "Publishing a release must preserve the registered pin until explicit replacement"
    )

    def inject(step):
        if step == failure:
            raise RuntimeError(step)

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            runtime.replace(changed, fail=inject)
    else:
        runtime.replace(changed)
    expected = original if failure else changed
    registered = runtime._read_instances()["alpha"]
    assert registered.release_key == expected.release_key, (
        f"alpha after {failure or 'successful replacement'}: expected pin "
        f"{expected.release_key}, got {registered.release_key}"
    )
    assert record.read_bytes() == b"saved path" and record.stat().st_ino == saved_inode
    for cache, inode, kernel, before in caches:
        assert cache.stat().st_ino == inode
        assert kernel.read_bytes() == b"cached kernel must survive"
        assert kernel.stat().st_ino == before.st_ino
        assert kernel.stat().st_mtime_ns == before.st_mtime_ns


def test_endpoint_changes_keep_matching_cache_and_remove_retired_endpoint(local_state, tmp_path):
    state = _state(local_state, roles=("pilot", "sim", "ui"))
    state.prefix_path.mkdir(parents=True)
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role,
                        state.prefix_path / "apps" / role / "config", dirs_exist_ok=True)
    generate_role_configs(state)
    release = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    original = _instance("alpha", release, 11)
    runtime.register(original)
    endpoints = state.prefix_path / "instances/alpha/endpoints"
    preserved = endpoints / "alpha-pilot/cache/kernel.bin"
    preserved.write_bytes(b"hot")
    inode = preserved.stat().st_ino
    notes = endpoints / "operator-notes.txt"
    notes.write_text("retain unrelated entries")
    runtime.replace(replace(original, sim_id="new-sim", endpoints=(
        InstanceEndpoint("pilot", "alpha-pilot"), InstanceEndpoint("sim", "new-sim"),
    )))
    assert preserved.read_bytes() == b"hot" and preserved.stat().st_ino == inode
    assert (endpoints / "new-sim/cache").is_dir()
    assert not (endpoints / "alpha-sim").exists()
    assert not (endpoints / "alpha-ui").exists()
    assert notes.read_text() == "retain unrelated entries"


def test_failed_replace_restores_target_and_aggregate(local_state, tmp_path: Path):
    state = _state(local_state, roles=("pilot", "sim", "ui"))
    state.prefix_path.mkdir(parents=True)
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role, state.prefix_path / "apps" / role / "config", dirs_exist_ok=True)
    generate_role_configs(state)
    release = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    original = _instance("alpha", release, 11)
    runtime.register(original)
    compose_before = (state.prefix_path / "containers/compose.instances.yaml").read_bytes()
    state_before = (state.prefix_path / "instances/alpha/state.json").read_bytes()
    changed = InstanceState("alpha", release_key(release), original.endpoints, 12)

    def fail_after_compose(step: str) -> None:
        if step == "after-compose":
            raise RuntimeError(step)

    with pytest.raises(RuntimeError, match="after-compose"):
        runtime.replace(changed, fail=fail_after_compose)
    assert compose_before == (state.prefix_path / "containers/compose.instances.yaml").read_bytes()
    assert state_before == (state.prefix_path / "instances/alpha/state.json").read_bytes()


def test_failed_replace_preserves_race_winner_inside_wrapper_tree(local_state, tmp_path: Path):
    state = _state(local_state, roles=("pilot",))
    state.prefix_path.mkdir(parents=True)
    shutil.copytree(state.source_path / "payload/config/pilot", state.prefix_path / "apps/pilot/config")
    generate_role_configs(state)
    release = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    original = InstanceState(
        "alpha", release_key(release), (InstanceEndpoint("pilot", "alpha-pilot"),), 11
    )
    runtime.register(original)
    original_up = (state.prefix_path / "instances/alpha/bin/up").read_bytes()

    def inject(step: str) -> None:
        if step == "after-instance":
            (state.prefix_path / "instances/alpha/bin/foreign").write_bytes(b"winner")
            raise RuntimeError(step)

    with pytest.raises(RuntimeError, match="after-instance"):
        runtime.replace(InstanceState("alpha", release_key(release), original.endpoints, 12), fail=inject)
    assert (state.prefix_path / "instances/alpha/bin/foreign").read_bytes() == b"winner"
    assert (state.prefix_path / "instances/alpha/bin/up").read_bytes() == original_up


@pytest.mark.parametrize("invalid", ["missing-release", "symlink-registry"])
def test_invalid_release_and_symlink_fail_before_registry_mutation(local_state, tmp_path: Path, invalid):
    state = _state(local_state, roles=("pilot",))
    state.prefix_path.mkdir(parents=True)
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role, state.prefix_path / "apps" / role / "config", dirs_exist_ok=True)
    generate_role_configs(state)
    runtime = InstanceRuntime(state, INSTALL)
    instances = state.prefix_path / "instances"
    if invalid == "missing-release":
        missing = InstanceState("alpha", "f" * 64, (InstanceEndpoint("pilot", "alpha-p"),), 1)
        with pytest.raises(FileNotFoundError) as error:
            runtime.register(missing)
        assert error.value.args == (state.prefix_path / "releases" / missing.release_key,)
        assert {path.name for path in instances.iterdir()} == {".locks"}
    else:
        release = _release(state, tmp_path)
        outside = tmp_path / "outside"
        outside.mkdir()
        instances.symlink_to(outside, target_is_directory=True)
        with pytest.raises(ValueError, match="symlink|real directory") as error:
            runtime.register(InstanceState("alpha", release_key(release), (InstanceEndpoint("pilot", "alpha-p"),), 1))
        assert str(instances) in str(error.value)
        assert not any(outside.iterdir())
    assert not (instances / "alpha").exists()
    assert not (state.prefix_path / "containers/compose.instances.yaml").exists()


def test_remove_requires_exact_read_only_stop_verifier(local_state, tmp_path: Path):
    state = _state(local_state, roles=("pilot",))
    state.prefix_path.mkdir(parents=True)
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role, state.prefix_path / "apps" / role / "config", dirs_exist_ok=True)
    generate_role_configs(state)
    release = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    runtime.register(InstanceState("alpha", release_key(release), (InstanceEndpoint("pilot", "alpha-p"),), 1))
    rejected = (
        lambda compose, project, services: True,
        lambda services: {},
        lambda compose, project, services: {},
        lambda compose, project, services: {**{service: False for service in services}, "foreign": False},
        lambda compose, project, services: {service: "stopped" for service in services},
        lambda compose, project, services: {service: True for service in services},
    )
    for verifier in rejected:
        with pytest.raises(PermissionError):
            runtime.remove("alpha", verifier=verifier)
    checked = []
    runtime.remove(
        "alpha",
        verifier=lambda compose, project, services: (
            checked.append(tuple(services))
            or {service: False for service in services}
        ),
    )
    assert checked == [(service_key("alpha", "alpha-p"),)]


def _instance_security_result(tmp_path: Path, instance: InstanceState, generation: str, marker: str):
    """Create a small validated external generation for rotation tests."""
    source = tmp_path / f"security-{instance.system_id}-{generation}"
    views = {}
    for endpoint in instance.endpoints:
        view = source / endpoint.role / "keystore"
        (view / "public").mkdir(parents=True)
        (view / "public" / "identity_ca.cert.pem").write_text("public")
        enclave = (
            view / "enclaves" / "elesim" / instance.system_id
            / endpoint.role / endpoint.endpoint_id.replace("-", "_")
        )
        enclave.mkdir(parents=True)
        (enclave / "cert.pem").write_text(f"{marker}-cert")
        (enclave / "key.pem").write_text(f"{marker}-key")
        views[endpoint.role] = view
    return stage_instance_security(
        tmp_path / f"published-{instance.system_id}-{generation}",
        INSTALL,
        instance,
        generation,
        views,
    )


def _managed_runtime(local_state, tmp_path: Path):
    state = _state(
        local_state,
        roles=("pilot", "sim", "ui"),
        dds=DdsSettings(security_profile="sros2", security_provisioning="managed"),
    )
    state.prefix_path.mkdir(parents=True)
    for role in state.roles:
        shutil.copytree(
            state.source_path / f"payload/config/{role}",
            state.prefix_path / f"apps/{role}/config",
            dirs_exist_ok=True,
        )
    generate_role_configs(state)
    release = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    def make(system: str, domain: int, generation: str):
        base = replace(_instance(system, release, domain), security_profile="sros2", security_generation=generation)
        return base, _instance_security_result(tmp_path, base, generation, generation)
    return state, runtime, release, make


def test_security_rotation_isolated_per_system(local_state, tmp_path: Path):
    state, runtime, release, make = _managed_runtime(local_state, tmp_path)
    alpha, alpha_first = make("alpha", 11, "g1")
    beta, beta_first = make("beta", 12, "g1")
    runtime.register(alpha, release, security_result=alpha_first)
    runtime.register(beta, release, security_result=beta_first)
    beta_state = (state.prefix_path / "instances/beta/state.json").read_bytes()
    beta_link = (state.prefix_path / "instances/beta/security/current").readlink()

    alpha_next = replace(alpha, security_generation="g2")
    alpha_second = _instance_security_result(tmp_path, alpha_next, "g2", "rotated")
    runtime.rotate_security(alpha_next, alpha_second)
    from elesim_setup.instance_compose import instance_digest
    assert instance_digest(alpha) == instance_digest(alpha_next)
    assert instance_digest(alpha) != instance_digest(replace(alpha, domain_id=32))

    assert json.loads((state.prefix_path / "instances/alpha/state.json").read_text())["security_generation"] == "g2"
    assert (state.prefix_path / "instances/alpha/security/current").readlink() == Path("generations/g2")
    assert (state.prefix_path / "instances/beta/state.json").read_bytes() == beta_state
    assert (state.prefix_path / "instances/beta/security/current").readlink() == beta_link
    assert (state.prefix_path / "instances/beta/security/generations/g1").is_dir()


def test_failed_security_rotation_restores_prior_state_and_generation(local_state, tmp_path: Path):
    state, runtime, release, make = _managed_runtime(local_state, tmp_path)
    alpha, alpha_first = make("alpha", 11, "g1")
    runtime.register(alpha, release, security_result=alpha_first)
    state_before = (state.prefix_path / "instances/alpha/state.json").read_bytes()
    link_before = (state.prefix_path / "instances/alpha/security/current").readlink()
    alpha_next = replace(alpha, security_generation="g2")
    alpha_second = _instance_security_result(tmp_path, alpha_next, "g2", "failed")

    def fail(step: str) -> None:
        if step == "after-state":
            raise RuntimeError(step)

    with pytest.raises(RuntimeError, match="after-state"):
        runtime.rotate_security(alpha_next, alpha_second, fail=fail)
    assert (state.prefix_path / "instances/alpha/state.json").read_bytes() == state_before
    assert (state.prefix_path / "instances/alpha/security/current").readlink() == link_before
    assert not (state.prefix_path / "instances/alpha/security/generations/g2").exists()
    assert (state.prefix_path / "instances/alpha/security/generations/g1").is_dir()


def test_sros2_replace_retains_previous_generation_for_atomic_restore(
    local_state, tmp_path: Path
) -> None:
    state, runtime, release, make = _managed_runtime(local_state, tmp_path)
    alpha, alpha_first = make("alpha", 11, "g1")
    runtime.register(alpha, release, security_result=alpha_first)

    alpha_next = replace(alpha, domain_id=12, security_generation="g2")
    alpha_second = _instance_security_result(
        tmp_path, alpha_next, "g2", "replacement"
    )
    runtime.replace(alpha_next, release, security_result=alpha_second)

    security = state.prefix_path / "instances/alpha/security"
    assert security.joinpath("current").readlink() == Path("generations/g2")
    assert security.joinpath("generations/g1").is_dir()
    assert security.joinpath("generations/g2").is_dir()
    assert json.loads(
        (state.prefix_path / "instances/alpha/state.json").read_text()
    )["domain_id"] == 12

    # A later-host failure can compensate with the exact prior state and its
    # already retained generation; no Authority-private material is needed.
    runtime.replace(
        alpha,
        release,
        security_result=security / "generations/g1",
    )
    assert security.joinpath("current").readlink() == Path("generations/g1")
    assert security.joinpath("generations/g1").is_dir()
    assert security.joinpath("generations/g2").is_dir()
    assert json.loads(
        (state.prefix_path / "instances/alpha/state.json").read_text()
    )["domain_id"] == 11


def test_failed_sros2_replace_restores_security_state_and_compose(
    local_state, tmp_path: Path
) -> None:
    state, runtime, release, make = _managed_runtime(local_state, tmp_path)
    alpha, alpha_first = make("alpha", 11, "g1")
    runtime.register(alpha, release, security_result=alpha_first)
    state_before = (state.prefix_path / "instances/alpha/state.json").read_bytes()
    compose_before = (state.prefix_path / "containers/compose.instances.yaml").read_bytes()

    alpha_next = replace(alpha, domain_id=12, security_generation="g2")
    alpha_second = _instance_security_result(tmp_path, alpha_next, "g2", "failed")

    def fail(step: str) -> None:
        if step == "after-compose":
            raise RuntimeError(step)

    with pytest.raises(RuntimeError, match="after-compose"):
        runtime.replace(
            alpha_next,
            release,
            security_result=alpha_second,
            fail=fail,
        )

    security = state.prefix_path / "instances/alpha/security"
    assert security.joinpath("current").readlink() == Path("generations/g1")
    assert security.joinpath("generations/g1").is_dir()
    assert not security.joinpath("generations/g2").exists()
    assert (state.prefix_path / "instances/alpha/state.json").read_bytes() == state_before
    assert (state.prefix_path / "containers/compose.instances.yaml").read_bytes() == compose_before


def test_role_operations_use_exact_existing_registration(local_state, tmp_path, monkeypatch):
    from elesim_setup import operation_lock
    from elesim_setup.container_installer import _scoped_instance_dispatcher

    monkeypatch.setenv("ELESIM_HOST_WSLG", "0")
    state = _state(local_state, roles=("pilot", "sim", "ui"))
    prefix = state.prefix_path
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role, prefix / "apps" / role / "config")
    generate_role_configs(state)
    release = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    for system, domain in (("alpha", 11), ("beta", 12)):
        runtime.register(_instance(system, release, domain), release)
    services = yaml.safe_load(runtime.compose.read_text())["services"]
    other = prefix / "instances/beta/state.json"
    unchanged = other.read_bytes()
    maintenance = prefix / "maintenance/elesim_setup"
    maintenance.mkdir(parents=True)
    shutil.copy(operation_lock.__file__, maintenance)
    dispatcher = tmp_path / "elesim-instance"
    dispatcher.write_text(_scoped_instance_dispatcher(prefix=prefix))
    dispatcher.chmod(0o755)
    gpu = tmp_path / "nvidia-smi"
    gpu.write_text('#!/bin/bash\nexit "${PROBE:-0}"\n')
    gpu.chmod(0o755)
    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/bash
set -eu
[[ $DOCKER_CONTEXT == default ]]
echo "$*" >> "$CALLS"
case "$1 $2" in
  "info --format") echo "$ENGINE" ;;
  "container inspect") [[ "$5" == "$NAME" ]]; echo "$INFO" ;;
  "container logs"|"container restart"|"container start") exit "$RESULT" ;;
  *) exit 99 ;;
esac
""")
    docker.chmod(0o755)
    calls = tmp_path / "calls"
    cid = "f"*64
    def run(role, action, *, status="running", code=0, engine="engine", corrupt=None, result=0, probe=0):
        key = service_key("alpha", "alpha-" + role)
        service = services[key]
        name = service["container_name"]
        labels = service["labels"]
        columns = [cid, status, str(code), "/" + name, service["image"], runtime.project,
                   str(runtime.compose), key, INSTALL, "alpha", "alpha-" + role, role,
                   labels["io.elesim.instance_digest"]]
        if corrupt is not None:
            columns[corrupt] = "foreign"
        calls.write_text("")
        proc = subprocess.run([dispatcher, "alpha", "role", role, action],
                              env=dict(PATH=f"{tmp_path}:/usr/bin:/bin", NAME=name, INFO="|".join(columns),
                                       CALLS=str(calls), ENGINE=engine, RESULT=str(result), PROBE=str(probe)),
                              capture_output=True, text=True, timeout=5)
        lines = calls.read_text().splitlines()
        assert all("beta" not in line and "compose -p" not in line for line in lines)
        assert other.read_bytes() == unchanged
        return proc.returncode, [line for line in lines if not line.startswith(("info ", "container inspect "))]
    for role in state.roles:
        assert run(role, "logs") == (0, [f"container logs --tail 200 {cid}"])
        assert run(role, "restart") == (0, [f"container restart {cid}"])
        assert run(role, "recover", status="exited", code=1) == (0, [f"container start {cid}"])
    for column in (0, *range(3,13)):
        assert run("pilot", "restart", corrupt=column) == (73, [])
    assert run("pilot", "restart", engine="another") == (78, [])
    assert run("pilot", "restart", probe=1) == (1, [])
    assert run("pilot", "logs", probe=1) == (0, [f"container logs --tail 200 {cid}"])
    assert run("pilot", "restart", result=17) == (17, [f"container restart {cid}"])
    assert run("pilot", "recover", status="exited") == (3, [])
    assert run("pilot", "restart", status="paused") == (3, [])
    assert run("pilot", "restart", status="exited") == (3, [])
    assert run("pilot", "recover") == (3, [])
    assert run("pilot", "up") == (64, [])
    for args in (("robot","restart"), ("coturn","logs"), ("../beta","logs"),
                 ("pilot","restart","beta"), ("--all","restart")):
        assert subprocess.run([dispatcher,"alpha","role",*args], capture_output=True).returncode == 64


def test_pilot_image_update_and_rollback_leave_other_instance_pinned(local_state, tmp_path, monkeypatch):
    monkeypatch.setenv("ELESIM_HOST_WSLG", "0")
    state = _state(local_state, roles=("pilot", "sim", "ui"))
    prefix = state.prefix_path
    for role in state.roles:
        shutil.copytree(state.source_path / "payload/config" / role, prefix / "apps" / role / "config")
    generate_role_configs(state)
    first = _release(state, tmp_path)
    runtime = InstanceRuntime(state, INSTALL)
    alpha = _instance("alpha", first, 11)
    beta = _instance("beta", first, 12)
    runtime.register(alpha)
    runtime.register(beta)

    def registered_files(system):
        root = prefix/"instances"/system
        return {path.relative_to(root): path.read_bytes()
                for path in [root/"state.json", *(root/"bin").iterdir()]}

    def definitions():
        return yaml.safe_load(runtime.compose.read_text())["services"]

    initial = definitions()
    original = registered_files("alpha")
    other = registered_files("beta")
    next_root = tmp_path/"next"
    next_root.mkdir()
    # Only Pilot changes in the published set. Sim and UI retain their images.
    second = _release(state, next_root, tokens_text="dbc")
    changed = replace(alpha, release_key=release_key(second))
    assert definitions() == initial and registered_files("alpha") == original
    assert registered_files("beta") == other

    def inject(step):
        if step == "after-compose":
            raise RuntimeError("publication interrupted")

    with pytest.raises(RuntimeError, match="publication interrupted"):
        runtime.replace(changed, fail=inject)
    assert definitions() == initial and registered_files("alpha") == original
    assert registered_files("beta") == other

    runtime.replace(changed)
    updated = definitions()
    assert {key for key in initial if initial[key]["image"] != updated[key]["image"]} == {
        service_key("alpha", "alpha-pilot")}
    for endpoint in beta.endpoints:
        key = service_key("beta", endpoint.endpoint_id)
        assert updated[key] == initial[key]
    assert registered_files("beta") == other
    assert second.image_ids["pilot"].encode() in registered_files("alpha")[Path("bin/role")]
    runtime.replace(alpha)
    assert registered_files("alpha") == original and definitions() == initial
    assert registered_files("beta") == other
