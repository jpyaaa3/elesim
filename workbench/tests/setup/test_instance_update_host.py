"""Installed instance update RPCs with a real local registry and fake Docker daemon."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import subprocess
from threading import Event
from types import SimpleNamespace

import pytest

from elesim_setup import instance_publication as pub, instance_remove as remove, instance_update as host
from elesim_setup.instance_identity import image_reference, instance_container_name, service_key
from elesim_setup.releases import publish_release, release_key
from test_instance_runtime import INSTALL, _managed_runtime

JOB = "c" * 32
SHA = "b" * 40


@pytest.fixture
def registry(tmp_path, local_state, monkeypatch):
    monkeypatch.setenv("ELESIM_HOST_WSLG", "0")
    state, runtime, source, make = _managed_runtime(local_state, tmp_path)
    for name, domain in [("alpha", 12), ("beta", 13)]:
        inst, security = make(name, domain, "first")
        runtime.register(inst, source, security_result=security)
    state.save()
    prefix = state.prefix_path
    (prefix / "maintenance").mkdir(exist_ok=True)
    images = dict(source.image_ids, sim="sha256:" + "f" * 64)
    candidate = replace(source, source_revision="git-" + SHA, image_ids=images,
                        role_images=dict(source.role_images, sim=image_reference(INSTALL, "sim", "f"*64)),
                        build_fingerprints=dict(source.build_fingerprints, sim="f" * 64))
    publish_release(prefix, candidate, tmp_path / "release-data")
    names = {role: instance_container_name(INSTALL, "alpha", role, "alpha-" + role) for role in images}
    boundary = SimpleNamespace(install_uuid=INSTALL, engine_id=state.container_network.docker_engine_id,
                               context=state.container_network.docker_context, project=runtime.project,
                               containers=list(names.values()))
    owner = SimpleNamespace(prefix_path=prefix, bin_dir=str(state.bin_path), install_uuid=INSTALL, docker=boundary)
    (prefix / "install-ownership.json").write_text(json.dumps({
        "install_uuid": INSTALL, "prefix": str(prefix), "docker": vars(boundary),
    }))
    monkeypatch.setattr(host.OwnershipManifest, "load", lambda path: owner)
    monkeypatch.setattr("elesim_setup.cli._load_instance_runtime", lambda path: (state, owner, runtime))
    local = host.HostUpdate(prefix, "alpha")
    daemon = SimpleNamespace(missing=set(), active="", containers={}, commands=[])
    def docker(*args):
        if args[0] == "info":
            return boundary.engine_id
        if args[0] == "ps":
            return daemon.active
        if args[0] == "container":
            return json.dumps([next(c for c in daemon.containers.values() if c["Id"] == args[-1])])
        assert args[:2] == ("image", "inspect")
        image = args[-1]
        if image in daemon.missing:
            raise subprocess.CalledProcessError(1, "docker", stderr="no such image")
        return json.dumps([{"Id":image, "Os":"linux", "Architecture":"amd64", "Config":{"Labels":{
            "io.elesim.install_uuid": INSTALL, "com.docker.compose.project": runtime.project,
            "io.elesim.build_fingerprint": image[7:],
        }}}])
    monkeypatch.setattr(local, "_docker", docker)
    def run(args):
        daemon.commands.append(args)
        if "rm" in args:
            assert "-f" not in args
            assert args[-1] == "d" * 64
            daemon.containers.clear()
        return SimpleNamespace(stdout=boundary.engine_id)
    monkeypatch.setattr(remove, "_run", run)
    monkeypatch.setattr(remove, "_inspect", lambda context, name: daemon.containers.get(name))
    daemon.containers[names["sim"]] = {
        "Name": "/" + names["sim"], "Id": "d" * 64, "Image": source.image_ids["sim"],
        "State": {"Status":"exited", "Running": False},
        "Config": {"Env":["DO_NOT_LEAK"], "Labels":{
            "com.docker.compose.project": runtime.project, "io.elesim.install_uuid": INSTALL,
            "io.elesim.system_id":"alpha", "io.elesim.role":"sim", "io.elesim.endpoint_id":"alpha-sim",
            "com.docker.compose.service": service_key("alpha", "alpha-sim"),
            "com.docker.compose.project.config_files": str(runtime.compose),
        }},
    }
    request = dict(uuid=INSTALL, key=release_key(source), job=JOB, fingerprint=local.snapshot()["fingerprint"])
    return SimpleNamespace(host=local, current=source, target=candidate, request=request,
                           rpc=local.execute, docker=daemon, container=daemon.containers[names["sim"]])


def test_inventory_and_readback_report_exact_live_ids_without_credentials(registry):
    r = registry
    inventory = r.rpc({"op":"inventory"})
    assert inventory["registrations"] == {"alpha":12, "beta":13}
    assert inventory["domains"] == [12,13] and inventory["instances"] == ["alpha","beta"]
    r.docker.active = "d" * 64 + "|running|alpha"
    row = r.rpc(dict(op="inspect", robot_id=""))
    assert "blocked" not in row and row["running"] == {"sim": r.current.image_ids["sim"]}
    assert row["platform"] == "linux/amd64" and row["images"] == r.current.image_ids
    assert row["active"] and row["domain"] == 12 and not row["viewer"] and not row["has_turn_urls"]
    assert row["compute"] == asdict(r.host.instance().compute)
    assert "DO_NOT_LEAK" not in json.dumps(row)
    r.container["Image"] = r.target.image_ids["sim"]
    row = r.rpc(dict(op="inspect"))
    assert row["running"]["sim"] == r.target.image_ids["sim"] and "active images" in row["blocked"]
    with pytest.raises(ValueError, match="running"):
        r.rpc(dict(r.request, op="remove-check"))


@pytest.mark.parametrize("state", ["paused", "restarting", "removing", "dead"])
def test_transitional_container_cannot_report_a_running_or_stopped_release(registry, state):
    registry.docker.active = "d"*64 + "|" + state + "|alpha"
    row = registry.rpc({"op":"inspect"})
    assert row["active"] is None and "stable" in row["blocked"]


def test_inventory_rejects_switched_context_even_before_a_docker_request(registry):
    registry.host.owner.docker.context = "other-context"
    with pytest.raises(ValueError, match="installation changed"):
        registry.rpc(dict(op="inventory"))
    assert "installation changed" in registry.rpc(dict(op="inspect"))["blocked"]


@pytest.mark.parametrize("which", ["current", "target"])
def test_verify_both_images_before_lock(registry, which):
    r = registry
    r.docker.missing.add(getattr(r, which).image_ids["sim"])
    key = release_key(r.target)
    row = r.rpc(dict(op="inspect", sha=SHA, reuse=key))
    assert ("rollback release" if which == "target" else "current release") in row["blocked"]
    with pytest.raises(ValueError, match="verify sim"):
        r.rpc(dict(r.request, op="lock", sha=SHA, key=key))
    assert not r.host.fence.exists() and r.host.instance().release_key == r.request["key"]


def test_inspection_detects_edited_configs_and_rollback_payload(registry):
    r = registry
    (r.host.root / "endpoints/alpha-pilot/config/custom.yaml").write_text("mode: site")
    assert "blocked" not in r.rpc(dict(op="inspect"))
    assert "preserve local edits" in r.rpc(dict(op="inspect", robot_id=""))["blocked"]
    key = release_key(r.target)
    (r.host.prefix / "releases" / key / "data/data/model.bin").write_bytes(b"replaced")
    assert "digest mismatch" in r.rpc(dict(op="inspect", sha=SHA, reuse=key))["blocked"]


def test_remove_preflight_preserves_caches_and_retries_ack(registry):
    r = registry
    root = r.host.root
    beta = root.parent / "beta/state.json"
    previous = beta.read_bytes()
    for kind in ("cache", "pilot-state"):
        folder = root / "endpoints/alpha-pilot" / kind
        folder.mkdir(exist_ok=True)
        (folder / "live").write_text(kind)
    assert r.rpc(dict(r.request, op="remove-check")) == {"ready":True}
    assert not any("rm" in c for c in r.docker.commands)
    # An external process has started the inspected container since preflight.
    r.container["State"] = {"Running":True, "Status":"running"}
    with pytest.raises(remove.InstanceRemovalError, match="not confirmed stopped"):
        r.rpc(dict(r.request, op="remove"))
    assert not any("rm" in c for c in r.docker.commands)
    r.container["State"] = {"Running":False, "Status":"exited"}
    for _ in range(2):
        assert r.rpc(dict(r.request, op="remove")) == {"removed":True}
    assert sum("rm" in c for c in r.docker.commands) == 1
    assert not (root / "state.json").exists() and beta.read_bytes() == previous
    archive, = (r.host.prefix / "cache/removed-instances/alpha").iterdir()
    assert {file.read_text() for file in archive.rglob("live")} == {"cache","pilot-state"}
    assert (root / "security/current").is_symlink()
    assert not (archive / "security").exists()
    assert (r.host.prefix / "releases" / r.request["key"]).is_dir()
    with pytest.raises(ValueError, match="receipt"):
        r.rpc(dict(r.request, op="remove", fingerprint="e"*64))


def test_remove_preflight_refuses_changed_unknown_or_unregistered_resources(registry):
    r = registry
    with pytest.raises(ValueError, match="changed"):
        r.rpc(dict(r.request, op="remove", fingerprint="f"*64))
    (r.host.root / "endpoints/alpha-pilot/cache/linked").symlink_to(r.host.prefix)
    with pytest.raises(ValueError, match="unsafe instance"):
        r.rpc(dict(r.request, op="remove-check"))
    assert not any("rm" in c for c in r.docker.commands)


def test_remove_restores_local_cache_on_registry_failure(registry, monkeypatch):
    r = registry
    def fail(*args, **kwargs):
        raise ValueError("registry error")
    monkeypatch.setattr(r.host.runtime, "remove", fail)
    cache = r.host.root / "endpoints/alpha-pilot/cache/live"
    cache.write_text("cache")
    with pytest.raises(ValueError, match="registry error"):
        r.rpc(dict(r.request, op="remove"))
    assert cache.read_text() == "cache" and (r.host.root / "state.json").exists()


@pytest.mark.parametrize("interruption", ["after_registry", "before_receipt"])
def test_removal_resume_after_registry_commit_never_deletes_a_replacement(registry, monkeypatch, interruption):
    r = registry
    retention = r.host.prefix / "maintenance/instance-retention/alpha/retention.json"
    host.write_release_index(retention, dict(schema_version=1, install_uuid=INSTALL,
                                            identity="alpha", release_keys=[r.request["key"]]))
    cache = r.host.root / "endpoints/alpha-pilot/cache/live"
    cache.write_text("cache")
    archive = r.host.prefix / "cache/removed-instances/alpha" / JOB / "alpha-pilot/cache"
    request = dict(r.request, op="remove")
    check = dict(request, op="remove-check")
    with monkeypatch.context() as partial:
        if interruption == "after_registry":
            unregister = r.host.runtime.remove
            def disconnected(*args, **kwargs):
                unregister(*args, **kwargs)
                raise ConnectionError("lost SSH")
            partial.setattr(r.host.runtime, "remove", disconnected)
        else:
            write = host.write_release_index
            def full(path, data):
                if "intent" not in data:
                    raise OSError("no space for receipt")
                write(path, data)
            partial.setattr(host, "write_release_index", full)
        with pytest.raises(OSError, match="lost SSH|no space"):
            r.rpc(request)
    assert not (r.host.root / "state.json").exists()
    assert retention.exists() == (interruption == "after_registry")
    assert (archive / "live").read_text() == "cache"
    with pytest.raises(ValueError, match="receipt"):
        r.rpc(dict(request, fingerprint="e" * 64))
    with pytest.raises(ValueError, match="cannot verify"):
        r.rpc(dict(request, job="d" * 32))
    r.docker.containers[r.container["Name"][1:]] = r.container
    with pytest.raises(remove.InstanceRemovalError, match="reappeared"):
        r.rpc(request)
    assert r.docker.containers
    r.docker.containers.clear()
    other = archive.with_name("elsewhere")
    archive.rename(other)
    with pytest.raises(ValueError, match="cache"):
        r.rpc(check)
    other.rename(archive)
    assert r.rpc(check) == {"ready": True}
    assert retention.exists() == (interruption == "after_registry")
    assert r.rpc(request) == {"removed": True}
    assert not retention.exists() and (archive / "live").read_text() == "cache"
    assert sum("rm" in c for c in r.docker.commands) == 1


def test_overlapping_ssh_prepare_reuses_one_job_and_late_retry_is_fenced(registry, monkeypatch):
    r = registry
    started, resume = Event(), Event()
    builds = []
    def checkout(repository, sha, source):
        source.mkdir()
        (source / "file").write_text(sha)
    def build(prefix, source, sha, job, **kwargs):
        assert kwargs["expected_uuid"] == INSTALL
        builds.append(sha)
        started.set()
        assert resume.wait(10)
        return release_key(r.target)
    monkeypatch.setattr(host, "checkout_source", checkout)
    monkeypatch.setattr(pub, "publish_candidate", build)
    monkeypatch.setattr(pub, "retain_job", lambda *args: None)
    monkeypatch.setattr(pub, "retain_releases", lambda *args, **kw: None)
    req = dict(r.request, op="prepare", sha=SHA)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(r.rpc, req)
        assert started.wait(10)
        second = pool.submit(r.rpc, req)
        resume.set()
        assert first.result() == second.result()
    assert builds == [SHA]
    with pytest.raises(remove.InstanceRemovalError, match="pending update"):
        r.rpc(dict(r.request, op="remove-check"))
    finish = dict(req, op="finish", keep=[req["key"]])
    assert r.rpc(finish) == r.rpc(finish)
    with pytest.raises(ValueError, match="already closed"):
        r.rpc(req)
