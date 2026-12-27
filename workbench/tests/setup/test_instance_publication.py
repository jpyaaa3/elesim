"""Instance builds share the host registry, never mutable installation inputs."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from elesim_setup import instance_publication as pub
from elesim_setup.container_installer import ContainerInstaller
from elesim_setup.image_cleanup import recorded_available_releases
from elesim_setup.release_publication import publish_from_evidence
from elesim_setup.releases import load_release, runtime_data_digest
from elesim_setup.state import ContainerNetworkSettings


JOB = "a" * 32
SHA = "b" * 40


@pytest.fixture
def host(local_state, monkeypatch):
    state = local_state(
        roles=("ui",),
        container_network=ContainerNetworkSettings(docker_context="test-context", docker_engine_id="engine-a"),
    )
    prefix = state.prefix_path
    monkeypatch.setenv("ELESIM_SOURCE_REVISION", "git-" + "9" * 40)
    monkeypatch.setenv("ELESIM_HOST_WSLG", "0")
    ContainerInstaller(state, shell_bashrc=prefix.parent / ".bashrc").run()
    owner = pub._owner(prefix)
    job = prefix / "maintenance/updates" / JOB
    source = job / "source"
    for relative in ("payload/runtime/docker/ui", "payload/runtime/common", "payload/runtime/docker/shared",
                     "payload/config/ui"):
        shutil.copytree(state.source_path / relative, source / relative)
    for name in ("app/pyproject.toml", "Dockerfile", "tools-entrypoint"):
        relative = Path("payload/runtime/docker/setup") / name
        (source / relative).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(state.source_path / relative, source / relative)
    pub.write_release_index(job / "checkout.json", {"sha": SHA, "digest": runtime_data_digest(source)})
    seen = {}
    builds = []

    def docker(context, *args):
        assert context == "test-context"
        if args[0] == "info":
            return "engine-a"
        assert args[:2] == ("image", "inspect")
        if args[2] not in seen:
            raise subprocess.CalledProcessError(1, "docker", stderr="No such image")
        return json.dumps([seen[args[2]]])

    def run(command, **kw):
        assert command[0] == str(state.bin_path / "elesim-compose")
        assert command[3:] == ["build", "ui"]
        assert kw["check"] and kw["cwd"].parent == job
        compose = json.loads(Path(command[2]).read_text())
        assert compose["name"] == owner.docker.project and list(compose["services"]) == ["ui"]
        service = compose["services"]["ui"]
        context = Path(service["build"]["context"])
        assert context.parent.parent == kw["cwd"]
        assert (context / "entrypoint").is_file()
        assert (context / "protocol/pyproject.toml").is_file()
        builds.append(service)
        seen[service["image"]] = {
            "Id": "sha256:" + str(len(builds)) * 64, "Os": "linux", "Architecture": "amd64",
            "Config": {"Labels": service["build"]["labels"]},
        }

    monkeypatch.setattr(pub, "_docker", docker)
    available = pub.available_releases
    monkeypatch.setattr(pub, "available_releases", lambda p: available(p, docker=docker))
    monkeypatch.setattr(pub.subprocess, "run", run)
    return prefix, source, builds, seen


def test_candidate_publication_is_isolated_and_reuses_authenticated_builds(host):
    prefix, source, builds, seen = host
    protected = [prefix / relative for relative in (
        "containers/compose.yaml", "containers/runtime-snapshot", "containers/build", "install-state.json",
    )]
    def digest(path):
        return runtime_data_digest(path) if path.is_dir() else path.read_bytes()
    before = [digest(path) for path in protected]
    key = pub.publish_candidate(prefix, source, SHA, JOB)
    assert len(builds) == 1
    assert pub.publish_candidate(prefix, source, SHA, JOB) == key
    assert len(builds) == 1
    assert not (prefix / "maintenance/latest-release.json").exists()
    assert [digest(path) for path in protected] == before
    assert not list(source.parent.glob("build-*"))
    [available] = recorded_available_releases(prefix)
    assert available.source_revision == "git-" + SHA
    assert pub.release_key(available) == key
    assert pub.retained_update_keys(prefix, pub._owner(prefix), {key}) == {key}
    pub.retain_releases(prefix, "demo", [key], job_id=JOB)
    assert not (source.parent / "retention.json").exists()
    assert pub.retained_update_keys(prefix, pub._owner(prefix), {key}) == {key}
    pub.retain_releases(prefix, "demo", [])
    assert pub.retained_update_keys(prefix, pub._owner(prefix), {key}) == set()
    next(iter(seen.values()))["Config"]["Labels"]["io.elesim.install_uuid"] = "someone-else"
    with pytest.raises(ValueError, match="ownership"):
        pub.publish_candidate(prefix, source, SHA, JOB)
    assert len(builds) == 1


def test_scoped_snapshot_rejects_foreign_source_and_symlink(host):
    prefix, source, builds, _ = host
    with pytest.raises(ValueError, match="invalid instance candidate"):
        pub.publish_candidate(prefix, prefix, SHA, JOB)
    with pytest.raises(ValueError, match="invalid instance update job"):
        pub.publish_candidate(prefix, source, SHA, "../demo")
    with pytest.raises(ValueError, match="invalid candidate build paths"):
        publish_from_evidence(
            pub.InstallState.load(prefix / "install-state.json"), pub._owner(prefix),
            source_revision="git-" + SHA, candidate_job=JOB,
            runtime_snapshot=prefix / "containers/runtime-snapshot", evidence_path=prefix / "other.json",
        )
    (source / "payload/config/ui/foreign").symlink_to(prefix / "install-state.json")
    with pytest.raises(ValueError, match="Symlinks"):
        pub.publish_candidate(prefix, source, SHA, JOB)
    assert not builds


def test_replace_does_not_depend_on_checkout_or_rebuild_for_config_only(host):
    prefix, source, builds, _ = host
    key = pub.publish_candidate(prefix, source, SHA, JOB)
    pub.retain_releases(prefix, "demo", [key], job_id=JOB)
    (source / "payload/config/ui/new.yaml").write_text("mode: test\n")
    with pytest.raises(ValueError, match="no longer matches"):
        pub.publish_candidate(prefix, source, SHA, JOB)
    pub.write_release_index(source.parent / "checkout.json",
                            {"sha": "c" * 40, "digest": runtime_data_digest(source)})
    key2 = pub.publish_candidate(prefix, source, "c" * 40, JOB)
    assert key2 != key and len(builds) == 1
    assert pub.retained_update_keys(prefix, pub._owner(prefix), {key, key2}) == {key, key2}
    with pytest.raises(ValueError, match="unknown instance"):
        pub.retain_releases(prefix, "demo", ["0" * 64], job_id=JOB)
    assert pub.retained_update_keys(prefix, pub._owner(prefix), {key, key2}) == {key, key2}
    shutil.rmtree(source)
    for k in (key, key2):
        root = prefix / "releases" / k
        assert load_release(root / "manifest.json").runtime_data_digest == runtime_data_digest(root / "data")


def test_update_fence_blocks_removal_before_docker(host, monkeypatch):
    from elesim_setup import instance_remove

    prefix, source, _, _ = host
    owner = pub._owner(prefix)
    key = pub.publish_candidate(prefix, source, SHA, JOB)
    pub.retain_job(prefix, JOB, [key])
    pub.retain_releases(prefix, "demo", [key], job_id=JOB)
    retention = prefix / "maintenance/instance-retention/demo/retention.json"
    fence = prefix / "instances/.locks/demo.update"
    fence.write_text("{}")
    state = prefix / "instances/demo/state.json"
    (prefix / "containers/compose.instances.yaml").write_text("services: {}\n")
    state.parent.mkdir()
    state.write_text(json.dumps({
        "system_id": "demo", "endpoints": [{"role": "ui", "endpoint_id": "ui1"}],
    }))
    request = dict(prefix=prefix, state=prefix / "install-state.json",
                   install_uuid=owner.install_uuid, system="demo", project=owner.docker.project,
                   compose=Path(owner.docker.compose_file), context="test-context", engine="engine-a")
    calls = []
    monkeypatch.setattr(instance_remove, "_verify_and_remove_containers", lambda **kw: calls.append(kw))
    monkeypatch.setattr(instance_remove, "_run", lambda cmd: state.unlink())
    with pytest.raises(instance_remove.InstanceRemovalError, match="update in progress"):
        instance_remove.remove_instance(**request)
    assert not calls and retention.exists()
    fence.unlink()
    with pytest.raises(instance_remove.InstanceRemovalError, match="--all-hosts"):
        instance_remove.remove_instance(**request)
    assert not calls and retention.exists() and state.exists()
    # Only untracked legacy registrations can use the single-host bridge.
    retention.unlink()
    instance_remove.remove_instance(**request)
    assert len(calls) == 1 and not retention.exists()


def test_candidate_engine_mismatch_prevents_build(host, monkeypatch):
    prefix, source, builds, _ = host
    monkeypatch.setattr(pub, "_docker", lambda *args: "foreign-engine")
    with pytest.raises(ValueError, match="Engine identity"):
        pub.publish_candidate(prefix, source, SHA, JOB)
    assert not builds


@pytest.mark.parametrize("relative,before,after,reason", [
    ("runtime/common/protocol/elesim_protocol/messages.py",
     "PROTOCOL_VERSION = 6", "PROTOCOL_VERSION = 7", "PROTOCOL_VERSION"),
    ("runtime/common/elesim_interfaces/msg/EndpointDescriptor.msg", "", "bool injected\n", "ROSIDL"),
    ("runtime/common/elesim_interfaces/CMakeLists.txt", '"msg/Telemetry.msg"', "", "ROSIDL"),
    ("config/ui/default.yaml", "schema_version: 2", "schema_version: 3", "schema"),
])
def test_incompatible_candidate_never_reaches_build(host, relative, before, after, reason):
    prefix, source, builds, _ = host
    path = source / "payload" / relative
    text = path.read_text()
    assert before in text
    path.write_text(text.replace(before, after, 1))
    pub.write_release_index(source.parent / "checkout.json", {"sha": SHA, "digest": runtime_data_digest(source)})
    with pytest.raises(ValueError, match=reason):
        pub.publish_candidate(prefix, source, SHA, JOB)
    assert not builds and not (source.parent / "retention.json").exists()


def test_standalone_demo_rejected_even_on_ui_host_before_any_build(host):
    prefix, source, builds, _ = host
    (source / "demo.example.yaml").touch()
    pub.write_release_index(source.parent / "checkout.json", {"sha": SHA, "digest": runtime_data_digest(source)})
    with pytest.raises(ValueError, match="standalone D100"):
        pub.publish_candidate(prefix, source, SHA, JOB)
    assert not builds


def test_no_warmup_during_live_instance(host, monkeypatch):
    prefix, _, builds, _ = host
    monkeypatch.setattr(pub, "_docker", lambda *args: "live-sim")
    pub._warm(pub._owner(prefix), "demo", prefix, {}, prefix)
    assert not builds


def test_corrupt_job_protection_aborts_release_retirement(host):
    prefix, source, _, _ = host
    key = pub.publish_candidate(prefix, source, SHA, JOB)
    marker = source.parent / "retention.json"
    record = json.loads(marker.read_text())
    record["install_uuid"] = "not-our-install"
    marker.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="invalid update retention"):
        pub.retain_releases(prefix, "demo", [key], job_id=JOB)
    assert marker.exists()

def test_pilot_model_bindings_and_rejection_of_old_planning_hash(tmp_path):
    root = Path(__file__).resolve().parents[3]
    pub.validate_hug_assets(root)
    assets = tmp_path / "payload/data"
    (assets / "policies/hug-d100").mkdir(parents=True)
    manifest = json.loads((root / "payload/data/policies/hug-d100/manifest.json").read_bytes())
    manifest["planning_urdf_sha256"] = "0"*64
    (assets / "policies/hug-d100/manifest.json").write_text(json.dumps(manifest))
    path = "models/planning/zed-mini/arm.urdf"
    (assets / path).parent.mkdir(parents=True)
    shutil.copyfile(root / "payload/data" / path, assets / path)
    with pytest.raises(ValueError, match="arm.urdf"):
        pub.validate_hug_assets(tmp_path)
