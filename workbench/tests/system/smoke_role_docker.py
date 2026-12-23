"""Opt-in Docker lifecycle smoke. Only the test's temporary registration is mutable."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import uuid

import yaml

from elesim_setup import operation_lock
from elesim_setup.configuration import generate_role_configs
from elesim_setup.container_installer import _scoped_instance_dispatcher
from elesim_setup.instance_identity import service_key
from elesim_setup.instance_runtime import InstanceRuntime
from elesim_setup.instances import InstanceEndpoint, InstanceState
from elesim_setup.ownership import OwnershipManifest
from elesim_setup.releases import list_releases, publish_release, release_key
from elesim_setup.shell import render_operator_wrapper, write_executable
from elesim_setup.state import ComputeSettings, ContainerNetworkSettings, InstallState


def exercise(prefix: Path, source: Path, root: Path, selected: str) -> None:
    if not __debug__:
        raise RuntimeError("Lifecycle verification requires assertions")
    owner = OwnershipManifest.load(prefix / "install-ownership.json")
    pinned = InstallState.load(prefix / "install-state.json").container_network
    assert owner.docker and pinned.docker_context and pinned.docker_engine_id
    os.environ["ELESIM_HOST_WSLG"] = "0"
    os.environ.pop("DOCKER_HOST", None)
    os.environ["DOCKER_CONTEXT"] = pinned.docker_context

    def run(*cmd):
        return subprocess.check_output(cmd, text=True, timeout=60).strip()

    def docker(*args):
        return run("docker", "--context", pinned.docker_context, *args)

    assert docker("info", "--format", "{{.ID}}") == pinned.docker_engine_id
    state = InstallState(
        profile="custom", roles=(selected,), compute=ComputeSettings("cpu"),
        prefix=str(root / "install"), bin_dir=str(root / "bin"), source_root=str(source),
        container_network=ContainerNetworkSettings(
            mode="direct-host", docker_context=pinned.docker_context,
            docker_engine_id=pinned.docker_engine_id,
        ),
    )
    shutil.copytree(source / "payload/config" / selected, state.prefix_path / "apps" / selected / "config")
    generate_role_configs(state)
    token = str(uuid.uuid4())
    runtime = InstanceRuntime(state, token)
    maintenance = state.prefix_path / "maintenance/elesim_setup"
    maintenance.mkdir(parents=True)
    shutil.copy(operation_lock.__file__, maintenance)
    operator = state.bin_path / "elesim"
    write_executable(operator, render_operator_wrapper(state.bin_path, scoped=True))
    write_executable(state.bin_path / "elesim-instance", _scoped_instance_dispatcher(prefix=state.prefix_path))

    # Reuse verified local bytes, never retag, pull, or edit the real installation.
    releases = {}
    latest = json.loads((prefix / "maintenance/latest-release.json").read_text())
    assert latest["install_uuid"] == owner.install_uuid
    installed = list_releases(prefix, install_uuid=owner.install_uuid)
    for manifest in sorted(installed, key=lambda m: release_key(m) != latest["release_key"]):
        if selected not in manifest.image_ids:
            continue
        image = manifest.image_ids[selected]
        info, = json.loads(docker("image", "inspect", image))
        labels = info["Config"]["Labels"]
        assert labels["io.elesim.install_uuid"] == owner.install_uuid
        assert labels["io.elesim.build_fingerprint"] == manifest.build_fingerprints[selected]
        assert not info["Config"].get("Volumes")
        releases.setdefault(image, manifest)
        if len(releases) == 2:
            break
    assert len(releases) == 2, "requires two distinct installed images for this role"

    def publish(original):
        release = replace(original, install_uuid=token)
        publish_release(state.prefix_path, release, prefix / "releases" / release_key(original) / "data")
        return release

    second, first = releases.values()
    assert release_key(second) == latest["release_key"]
    original = publish(first)
    print(selected, "releases", first.source_revision, "→", second.source_revision)

    def register(system, domain):
        return runtime.register(InstanceState(
            system, release_key(original), (InstanceEndpoint(selected, f"{system}-{selected}"),),
            domain, role_compute={selected: ComputeSettings("cpu")},
        ))

    alpha = register("alpha", 11)
    register("beta", 12)
    beta = state.prefix_path / "instances/beta"
    marker = "io.elesim.smoke"
    identities = yaml.safe_load(runtime.compose.read_text())["services"]
    systems = {service_key(s, f"{s}-{selected}"): s for s in ("alpha", "beta")}

    def owned():
        ids = docker("ps", "-aq", "--no-trunc", "--filter", f"label={marker}={token}").split()
        result = {}
        for cid in ids:
            info, = json.loads(docker("container", "inspect", cid))
            labels = info["Config"]["Labels"]
            service = labels["com.docker.compose.service"]
            assert labels["com.docker.compose.project"] == runtime.project
            assert labels["io.elesim.install_uuid"] == token
            assert labels["io.elesim.system_id"] == systems[service]
            assert labels["io.elesim.role"] == selected
            assert info["Name"] == "/" + identities[service]["container_name"]
            assert info["Image"] in releases
            assert labels["com.docker.compose.project.config_files"] == str(runtime.compose)
            assert labels[marker] == token and info["Id"] == cid
            assert info["HostConfig"]["NetworkMode"] == "none" and not info["Mounts"]
            result[systems[service]] = info
        return result

    def launch(*targets):
        # Keep the registration's path, labels, name and image. Never mount
        # operator data, connect DDS, or start the application in this probe.
        generated = runtime.compose.read_bytes()
        services = yaml.safe_load(generated)["services"]
        assert set(services) == set(systems)
        for key, service in services.items():
            services[key] = {
                "image": service["image"], "container_name": service["container_name"],
                "labels": {**service["labels"], marker: token},
                "network_mode": "none", "read_only": True, "cap_drop": ["ALL"],
                "user": "65534:65534", "security_opt": ["no-new-privileges:true"],
                "entrypoint": ["/bin/sh", "-c", f"echo smoke-{systems[key]}; exec sleep 600"],
            }
        try:
            runtime.compose.write_text(yaml.safe_dump({"services": services}))
            docker("compose", "-p", runtime.project, "-f", str(runtime.compose),
                   "up", "-d", "--no-deps", "--no-build", "--pull", "never",
                   *(key for key, system in systems.items() if system in targets))
        finally:
            runtime.compose.write_bytes(generated)

    def role(system, action):
        return run(operator, "role", system, selected, action)

    def witness():
        info = owned()["beta"]
        assert info["State"]["Running"]
        return (info["Id"], info["Image"], info["State"]["StartedAt"],
                (beta/"state.json").read_bytes(), (beta/"bin/role").read_bytes(),
                role("beta", "logs"))

    assert not docker("ps", "-aq", "--filter", f"label=com.docker.compose.project={runtime.project}")
    assert not owned()
    try:
        launch("alpha", "beta")
        before = witness()
        assert before[-1] == "smoke-beta"
        target = owned()["alpha"]
        assert role("alpha", "logs") == "smoke-alpha"
        role("alpha", "restart")
        restarted = owned()["alpha"]
        assert restarted["Id"] == target["Id"] and restarted["State"]["Running"]
        assert restarted["State"]["StartedAt"] != target["State"]["StartedAt"]
        assert witness() == before
        docker("container", "kill", restarted["Id"])
        assert int(docker("container", "wait", restarted["Id"])) != 0
        assert role("alpha", "logs").splitlines() == ["smoke-alpha"] * 2
        assert witness() == before
        role("alpha", "recover")
        recovered = owned()["alpha"]
        assert recovered["Id"] == target["Id"] and recovered["State"]["Running"]
        assert recovered["State"]["StartedAt"] != restarted["State"]["StartedAt"]
        assert witness() == before
        replacement = publish(second)
        assert witness() == before

        def interrupt(step):
            if step == "after-compose":
                raise RuntimeError("interrupted test registration")

        old_compose = runtime.compose.read_bytes()
        old_state = (state.prefix_path / "instances/alpha/state.json").read_bytes()
        try:
            runtime.replace(replace(alpha, release_key=release_key(replacement)), fail=interrupt)
        except RuntimeError as error:
            if str(error) != "interrupted test registration":
                raise
        else:
            raise AssertionError("injected registration failure did not occur")
        assert runtime.compose.read_bytes() == old_compose
        assert (state.prefix_path / "instances/alpha/state.json").read_bytes() == old_state
        assert role("alpha", "logs").splitlines() == ["smoke-alpha"] * 3
        assert witness() == before

        for release in (replacement, original):
            docker("container", "rm", "-f", owned()["alpha"]["Id"])
            runtime.replace(replace(alpha, release_key=release_key(release)))
            launch("alpha")
            assert owned()["alpha"]["Image"] == release.image_ids[selected]
            assert role("alpha", "logs") == "smoke-alpha"
            assert witness() == before
        print(selected, "logs, restart, recovery, interrupted replace, update and rollback isolated")
    finally:
        for info in owned().values():
            docker("container", "rm", "-f", info["Id"])
        assert not owned()
        print("Removed temporary containers", runtime.project)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--source-root", type=Path, default=Path.cwd())
    parser.add_argument("--role", required=True, choices=("ui", "pilot", "sim"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="elesim-role-smoke-") as tmp:
        exercise(args.prefix.resolve(strict=True), args.source_root.resolve(strict=True), Path(tmp), args.role)
