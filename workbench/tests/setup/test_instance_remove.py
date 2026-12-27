from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import elesim_setup.instance_remove as removal
from elesim_setup.instance_identity import container_name, project_name, service_key
from elesim_setup.instance_runtime import InstanceRuntime


INSTALL = "01234567-89ab-cdef-0123-456789abcdef"


@pytest.mark.parametrize("marker", ["connections/alpha/versions.json",
                                    "maintenance/instance-retention/alpha/retention.json"])
def test_local_removal_cannot_orphan_a_distributed_registration(tmp_path, marker):
    locks = tmp_path / "instances/.locks"
    locks.mkdir(parents=True)
    policy = tmp_path / marker
    policy.parent.mkdir(parents=True)
    policy.write_text("{}")
    with pytest.raises(removal.InstanceRemovalError, match="--all-hosts"):
        with removal._lease(tmp_path, "alpha", INSTALL):
            pytest.fail("uncoordinated removal was granted a lease")
    assert not (locks / "alpha.lease").exists()
    with removal._lease(tmp_path, "beta", INSTALL):
        assert (locks / "beta.lease").exists()
    with removal._lease(tmp_path, "alpha", INSTALL, rpc_job="a" * 64):
        assert (locks / "alpha.lease").exists()


def test_only_matching_in_process_rpc_can_recover_interrupted_lease(tmp_path):
    locks = tmp_path / "instances/.locks"
    locks.mkdir(parents=True)
    lease = locks / "alpha.lease"
    request = dict(prefix=tmp_path, system="alpha", install_uuid=INSTALL)
    job = "c" * 64
    with removal._lease(**request, rpc_job=job) as token:
        record = json.loads(lease.read_bytes())
    for stale in (dict(record, rpc_job="d" * 64),
                  {k: v for k, v in record.items() if k != "rpc_job"},
                  dict(record, system_id="beta")):
        lease.write_text(json.dumps(stale))
        lease.chmod(0o600)
        with pytest.raises(removal.InstanceRemovalError, match="already present"):
            with removal._lease(**request, rpc_job=job):
                pytest.fail("unexpected lease recovery")
        assert json.loads(lease.read_bytes()) == stale
    lease.write_text(json.dumps(record))
    with removal._lease(**request, rpc_job=job) as renewed:
        assert renewed != token
    assert not lease.exists()


def test_inspect_missing_container_requires_requested_name(monkeypatch) -> None:
    response = SimpleNamespace(returncode=1, stdout="\n", stderr="Error response from daemon: No such container: alpha\n")
    monkeypatch.setattr(removal.subprocess, "run", lambda *args, **kwargs: response)
    assert removal._inspect("default", "alpha") is None
    with pytest.raises(removal.InstanceRemovalError, match="inspection failed.*alpha"):
        removal._inspect("default", "beta")


def _manifest(prefix: Path, names: list[str], *, labels: dict[str, object] | None = None) -> None:
    prefix.mkdir(parents=True, exist_ok=True)
    payload = {
        "prefix": str(prefix),
        "install_uuid": INSTALL,
        "docker": {
            "install_uuid": INSTALL,
            "project": project_name(INSTALL),
            "context": "default",
            "engine_id": "engine",
            "containers": names,
        },
    }
    (prefix / "install-ownership.json").write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize(
    "foreign_label",
    [
        pytest.param(None, id="exact-owner"),
        "io.elesim.install_uuid",
        "com.docker.compose.project",
        "com.docker.compose.service",
        "io.elesim.system_id",
        "io.elesim.endpoint_id",
        "io.elesim.role",
        "com.docker.compose.project.config_files",
    ],
)
def test_host_bridge_removes_only_exact_owned_target(monkeypatch, tmp_path: Path, foreign_label) -> None:
    system = "alpha"
    service = service_key(system, "alpha-pilot")
    name = container_name(INSTALL, service)
    aggregate = tmp_path / "compose.instances.yaml"
    aggregate.write_text("services: {}\n", encoding="utf-8")
    _manifest(tmp_path, [name])
    inspected = {
        "Name": f"/{name}",
        "Config": {
            "Labels": {
                "io.elesim.install_uuid": INSTALL,
                "com.docker.compose.project": project_name(INSTALL),
                "com.docker.compose.service": service,
                "io.elesim.system_id": system,
                "io.elesim.endpoint_id": "alpha-pilot",
                "io.elesim.role": "pilot",
                "com.docker.compose.project.config_files": str(aggregate),
            }
        },
    }
    if foreign_label:
        inspected["Config"]["Labels"][foreign_label] = "foreign"
    calls: list[tuple[str, ...]] = []
    present = True

    def fake_run(command: tuple[str, ...]):
        nonlocal present
        calls.append(command)
        if command[-3:] == ("info", "--format", "{{.ID}}"):
            return SimpleNamespace(returncode=0, stdout="engine\n", stderr="")
        if "rm" in command:
            present = False
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_inspect(context: str, target: str):
        assert (context, target) == ("default", name)
        return inspected if present else None

    monkeypatch.setattr(removal, "_run", fake_run)
    monkeypatch.setattr(removal, "_inspect", fake_inspect)
    request = dict(
        prefix=tmp_path,
        system=system,
        install_uuid=INSTALL,
        project=project_name(INSTALL),
        context="default",
        engine="engine",
        compose=aggregate,
        target=({"service": service, "role": "pilot", "endpoint_id": "alpha-pilot"},),
    )
    expected = [("docker", "--context", "default", "info", "--format", "{{.ID}}")]
    if foreign_label:
        with pytest.raises(removal.InstanceRemovalError, match="foreign"):
            removal._verify_and_remove_containers(**request)
    else:
        removal._verify_and_remove_containers(**request)
        expected.append(("docker", "--context", "default", "container", "rm", "-f", name))
    assert calls == expected, f"Ownership mismatch: {foreign_label}, Docker calls: {calls}"


def test_managed_turn_adds_only_target_system_coturn(tmp_path: Path) -> None:
    instances = tmp_path / "instances" / "alpha"
    instances.mkdir(parents=True)
    (instances / "state.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "system_id": "alpha",
                "release_key": "a" * 64,
                "endpoints": [
                    {"role": "sim", "endpoint_id": "alpha-sim"},
                    {"role": "pilot", "endpoint_id": "alpha-pilot"},
                ],
                "turn": {"mode": "managed"},
            }
        ),
        encoding="utf-8",
    )
    target = removal._read_target(tmp_path, "alpha")
    assert {item["service"] for item in target} == {
        service_key("alpha", "alpha-sim"),
        service_key("alpha", "alpha-pilot"),
        service_key("alpha", "coturn"),
    }
    assert {item["endpoint_id"] for item in target} == {
        "alpha-sim", "alpha-pilot", "coturn"
    }


def test_runtime_rejects_arbitrary_or_unsafe_host_lease(tmp_path: Path) -> None:
    lock_root = tmp_path / "instances" / ".locks"
    lock_root.mkdir(parents=True)
    runtime = object.__new__(InstanceRuntime)
    runtime.lock_root = lock_root
    runtime.install_uuid = INSTALL
    token = "a" * 64
    with pytest.raises(PermissionError, match="lease is unavailable"):
        runtime._validate_host_lease("alpha", token)
    lease = lock_root / "alpha.lease"
    lease.write_text(
        json.dumps({"version": 1, "token": token, "system_id": "alpha", "install_uuid": INSTALL}),
        encoding="utf-8",
    )
    lease.chmod(0o644)
    with pytest.raises(PermissionError, match="unsafe metadata"):
        runtime._validate_host_lease("alpha", token)
