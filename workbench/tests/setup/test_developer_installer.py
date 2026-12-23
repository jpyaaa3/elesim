from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from conftest import ROOT
from elesim_setup.container_installer import ContainerInstaller
from elesim_setup.developer import (
    developer_wrapper,
    resolve_developer_username,
    validate_developer_workspace,
    write_developer_context,
)
from elesim_setup.instance_identity import installation_container_name, project_name
from elesim_setup.ownership import OwnershipManifest
from elesim_setup.state import ComputeSettings, DeveloperAttachmentSettings


def _attachment(workspace: Path, *, wslg: bool = False) -> DeveloperAttachmentSettings:
    return DeveloperAttachmentSettings(
        enabled=True,
        workspace=str(workspace),
        wslg=wslg,
    )


def test_developer_context_respects_attached_engine_recipe(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    docker = workspace / "payload/runtime/docker"
    dev = docker / "dev"
    dev.mkdir(parents=True)
    original = ROOT / "payload/runtime/docker"
    for role in ("shared", "pilot", "ui"):
        (docker / role).symlink_to(original / role)
    (docker.parent / "native").symlink_to(original.parent / "native")
    (docker / "sim").mkdir()
    for name in ("requirements.lock", "entrypoint", "Dockerfile.release"):
        (docker / "sim" / name).symlink_to(original / "sim" / name)
    for name in ("requirements.lock", "entrypoint.sh", "dev-env.sh"):
        (dev / name).symlink_to(original / "dev" / name)
    recipe = dev / "Dockerfile"
    recipe.write_text("FROM base\nCOPY runtime-contract/ /contract/\n")
    output = tmp_path / "older"
    write_developer_context(source_root=workspace, context=output)
    assert (output / "Dockerfile").read_bytes() == recipe.read_bytes()
    assert not (output / "engine").exists()
    assert not (output / "quadrants").exists()
    recipe.write_bytes((ROOT / "payload/runtime/docker/dev/Dockerfile").read_bytes())
    with pytest.raises(FileNotFoundError, match="Dockerfile.stage"):
        write_developer_context(source_root=workspace, context=output)
    assert (output / "Dockerfile").read_text().startswith("FROM base")


def test_developer_attachment_joins_the_canonical_runtime_project(local_state) -> None:
    state = local_state(
        roles=("pilot", "sim", "ui"),
        developer_attachment=_attachment(ROOT),
    )

    ContainerInstaller(state).run()

    compose = yaml.safe_load(
        (state.prefix_path / "containers/compose.yaml").read_text(encoding="utf-8")
    )
    manifest = OwnershipManifest.load(state.prefix_path / "install-ownership.json")
    assert manifest.docker is not None
    assert {str(p) for p in state.bin_path.iterdir() if p.is_file()} == {
        wrapper.path for wrapper in manifest.wrappers
    }
    install_name = manifest.docker.install_name
    assert compose["name"] == project_name(
        manifest.install_uuid, install_name=install_name
    )
    assert {"pilot", "sim", "ui", "dev"} <= set(compose["services"])
    dev = compose["services"]["dev"]
    assert dev["profiles"] == ["developer"]
    assert dev["init"] is True
    assert dev["image"].startswith(f"elesim/dev:{install_name}-")
    assert dev["container_name"] == installation_container_name(install_name, "dev")
    assert dev["privileged"] is True
    assert dev["working_dir"] == str(ROOT)
    assert f"{ROOT}:{ROOT}:rw" in dev["volumes"]
    assert dev["build"]["args"]["INSTALL_GO2_MPC"] == "1"
    assert dev["build"]["labels"]["com.docker.compose.project"] == compose["name"]
    assert "io.elesim.build_fingerprint" in dev["build"]["labels"]
    assert "io.elesim.build_fingerprint" not in dev["labels"]
    assert dev["environment"]["ELESIM_RUNTIME_ROLES"] == "pilot,sim,ui"
    assert dev["environment"]["ELESIM_GO2_MPC_ENABLED"] == "1"
    development_context = state.prefix_path / "containers/build/development"
    assert (development_context / "runtime-contract/sim/requirements.lock").is_file()
    assert (development_context / "runtime-contract/shared/Dockerfile.app").is_file()
    sim = ROOT / "payload/runtime/docker/sim"
    recipe = (development_context / "Dockerfile").read_bytes()
    assert recipe.startswith((sim / "quadrants/Dockerfile.stage").read_bytes())
    assert b"COPY --from=quadrants_builder /out/" in recipe
    for name in ("build.sh", "newton-args.patch", "whole-kernel-cse.patch", "scene-compile.patch"):
        assert (development_context / "quadrants" / name).read_bytes() == (sim / "quadrants" / name).read_bytes()
    assert b'python3 /tmp/elesim/engine/verify_engine.py "$COMPUTE_MODE" /tmp/qd-built' in recipe
    for name in ("stationary_joints.patch", "rigid_substeps.patch", "frozen_import.patch", "verify_engine.py"):
        original = sim / "app/elesim_sim/simulation/genesis" / name
        assert (development_context / "engine" / name).read_bytes() == original.read_bytes()

    # A development shell is tooling, not a runtime role or DDS identity.
    assert "ROS_DOMAIN_ID" not in dev["environment"]
    assert "RMW_IMPLEMENTATION" not in dev["environment"]
    assert "ROS_SECURITY_KEYSTORE" not in dev["environment"]
    assert not any("security/apps" in value for value in dev["volumes"])

    wrapper = (state.bin_path / "elesim-dev").read_text(encoding="utf-8")
    assert "-d --build dev" in wrapper
    assert "exec dev /usr/local/bin/elesim-dev-env" in wrapper
    assert "runtime-parity" in wrapper
    assert "--remove-orphans" not in wrapper
    assert subprocess.run(
        ("bash", "-n"),
        input=wrapper,
        text=True,
        capture_output=True,
        check=False,
    ).returncode == 0

    assert manifest.docker.project == compose["name"]
    assert installation_container_name(install_name, "dev") in manifest.docker.containers
    assert dev["image"] in manifest.docker.local_images
    assert not (state.prefix_path / ".elesim/development").exists()


@pytest.mark.parametrize("gpu_mode", ("inherit", "specific"))
def test_developer_image_build_does_not_split_runtime_gpu_policies(
    local_state, monkeypatch, gpu_mode: str
) -> None:
    monkeypatch.setenv("ELESIM_HOST_WSLG", "0")  # Synthetic native GPU inventory.
    state = local_state(
        roles=("sim",),
        compute=ComputeSettings(
            gpu_mode=gpu_mode,
            gpu_device="GPU-test" if gpu_mode == "specific" else "",
        ),
        developer_attachment=_attachment(ROOT),
    )

    ContainerInstaller(state).run()

    compose = yaml.safe_load(
        (state.prefix_path / "containers/compose.yaml").read_text(encoding="utf-8")
    )
    assert compose["services"]["dev"]["build"]["args"]["COMPUTE_MODE"] == "cuda"
    assert compose["services"]["dev"]["build"]["args"]["INSTALL_GO2_MPC"] == "1"


def test_developer_mpc_build_policy_matches_runtime_state(local_state) -> None:
    state = replace(
        local_state(
            roles=("sim",),
            developer_attachment=_attachment(ROOT),
        ),
        install_go2_mpc=False,
    )

    ContainerInstaller(state).run()

    compose = yaml.safe_load(
        (state.prefix_path / "containers/compose.yaml").read_text(encoding="utf-8")
    )
    assert compose["services"]["dev"]["build"]["args"]["INSTALL_GO2_MPC"] == "0"
    assert compose["services"]["dev"]["environment"]["ELESIM_GO2_MPC_ENABLED"] == "0"


def test_attachment_workspace_must_be_an_existing_complete_checkout(
    local_state,
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "incomplete"
    (workspace / ".git").mkdir(parents=True)
    state = local_state(developer_attachment=_attachment(workspace))

    with pytest.raises(ValueError, match="complete EleSim Git checkout"):
        ContainerInstaller(state).run()

    assert not state.prefix_path.exists()


def test_workspace_validator_accepts_the_payload_checkout() -> None:
    validate_developer_workspace(ROOT)


def test_developer_username_has_a_safe_fallback(monkeypatch) -> None:
    for variable in ("ELESIM_HOST_USER", "USER", "LOGNAME"):
        monkeypatch.setenv(variable, "invalid user!")
    assert resolve_developer_username() == "dev"


@pytest.mark.parametrize(
    "overrides,action,expected_status",
    [
        # The container's original image ID is unavailable; its immutable labels survive.
        ({}, "exec", 0),
        ({"state": "exited", "tag_id": ""}, "start", 0),
        ({"container_id": ""}, "--no-build", 0),
        ({"config_hash": "old-mounts"}, "--no-build", 0),
        ({"original_ref": "elesim/dev:obsolete"}, "--no-build", 0),
        ({"active_fp": "outdated"}, "--no-build", 0),
        ({"active_fp": ""}, "--no-build", 0),
        ({"active_fp": "outdated", "tag_fp": "outdated"}, "--build", 0),
        ({"container_id": "", "tag_id": ""}, "--build", 0),
        ({"container_owner": "another-install"}, "", 73),
        ({"state": "paused"}, "", 75),
        ({"state": "restarting"}, "", 75),
        ({"state": "removing"}, "", 75),
        ({"service": "pilot"}, "", 73),
        ({"active_project": "another-project"}, "", 73),
        ({"container_id": "", "tag_owner": "another-install"}, "", 73),
        ({"container_id": "", "tag_service": "pilot"}, "", 73),
        ({"container_id": "", "image_list_error": True}, "", 1),
    ],
)
def test_dev_wrapper_uses_the_actual_installed_image(
    tmp_path: Path, overrides, action: str, expected_status: int,
) -> None:
    state = {
        "container_id": "cid", "container_owner": "ours", "service": "dev",
        "state": "running", "active_fp": "wanted", "active_project": "test",
        "original_ref": "elesim/dev:test",
        "config_hash": "effective-config", "tag_id": "other-id",
        "tag_owner": "ours", "tag_service": "dev", "tag_fp": "wanted", **overrides,
    }
    docker = tmp_path / "docker"
    docker.write_text(
        f"#!{sys.executable}\n" + """
import json, os, sys
args = sys.argv[1:]
state = json.loads(os.environ["FAKE_STATE"])
with open(os.environ["CALLS"], "a") as log:
    log.write(json.dumps(args) + "\\n")
if args[:2] == ["container", "ls"]:
    assert args[-1] == "name=^/test-dev$"
    print(state["container_id"])
elif args[:2] == ["container", "inspect"] and args[-1] == "cid":
    assert "io.elesim.build_fingerprint" in args[3] and ".Config.Image" in args[3]
    print("|".join((state["container_owner"], state["service"], state["active_project"],
                    state["state"], state["original_ref"], state["config_hash"],
                    state["active_fp"])))
elif args[:2] == ["image", "inspect"] and args[-1] == "active-id":
    sys.exit("No such image: active-id")
elif args[:2] == ["image", "inspect"] and args[-1] == "other-id":
    print("|".join((state["tag_owner"], "test", state["tag_service"], state["tag_fp"])))
elif args[:2] == ["image", "ls"] and args[-1] == "elesim/dev:test":
    if state.get("image_list_error"):
        sys.exit(1)
    print(state["tag_id"])
elif args == ["compose", "--profile", "developer", "config", "--hash", "dev"]:
    print("dev effective-config")
elif args == ["container", "start", "cid"] or args[:2] == ["compose", "exec"]:
    pass
elif args[:4] == ["compose", "--profile", "developer", "up"]:
    assert args[-3:-2] == ["-d"] and args[-2:] in (["--build", "dev"], ["--no-build", "dev"])
else:
    sys.exit("Unexpected call: " + repr(args))
""", encoding="utf-8",
    )
    docker.chmod(0o755)
    wrapper = tmp_path / "elesim-dev"
    wrapper.write_text(developer_wrapper(
        guard="", compose_command="docker compose", compose_directory=tmp_path,
        container="test-dev", image="elesim/dev:test", install_uuid="ours",
        fingerprint="wanted", image_project="test",
    ), encoding="utf-8")
    # Exercise both user-command argument preservation and the default shell.
    command = ["runtime-parity", "printf", "two words"] if action == "exec" else []
    log = tmp_path / "calls"
    result = subprocess.run(
        ["bash", str(wrapper), *command], text=True, capture_output=True,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
             "FAKE_STATE": json.dumps(state), "CALLS": str(log)},
    )
    assert result.returncode == expected_status, result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    if action == "exec":
        assert not any(call[0] == "image" for call in calls)
    actions = [call for call in calls if {"exec", "up", "start"}.intersection(call)]
    expected = []
    if action == "start":
        expected.append(["container", "start", "cid"])
    if action in {"--build", "--no-build"}:
        recreate = ["--force-recreate"] if state["container_id"] else []
        expected.append(["compose", "--profile", "developer", "up", *recreate, "-d", action, "dev"])
    if expected_status == 0:
        user_args = ["--runtime-parity", *command[1:]] if command else ["bash"]
        expected.append(["compose", "exec", "dev", "/usr/local/bin/elesim-dev-env", *user_args])
    assert actions == expected


@pytest.mark.parametrize("available", [True, False])
def test_development_wslg_requires_host_support(local_state, monkeypatch, available):
    from elesim_setup import container_installer
    from elesim_setup.capabilities import GpuDevice

    monkeypatch.setenv("ELESIM_HOST_WSLG", "1" if available else "0")
    monkeypatch.setattr(container_installer, "detect_install_gpu_devices", lambda: (
        GpuDevice("0", "NVIDIA RTX 3050 Laptop GPU", "GPU-display"),
    ))
    state = local_state(
        roles=("pilot",),
        compute=ComputeSettings("inherit"),
        developer_attachment=_attachment(ROOT, wslg=True),
    )
    ContainerInstaller(state).run()
    service = yaml.safe_load(
        (state.prefix_path / "containers/compose.yaml").read_text(encoding="utf-8")
    )["services"]["dev"]
    if not available:
        assert "GALLIUM_DRIVER" not in service["environment"]
        assert "/dev/dxg:/dev/dxg" not in service.get("devices", [])
        assert "/usr/lib/wsl:/usr/lib/wsl:ro" not in service["volumes"]
        assert "/mnt/wslg:/mnt/wslg:rw" not in service["volumes"]
        return
    assert service["environment"]["GALLIUM_DRIVER"] == "d3d12"
    assert "video" in service["environment"]["NVIDIA_DRIVER_CAPABILITIES"]
    assert "/usr/lib/wsl:/usr/lib/wsl:ro" in service["volumes"]
    assert "/dev/dxg:/dev/dxg" in service["devices"]
