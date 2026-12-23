"""Optional developer tooling attached to the canonical runtime installation.

This module deliberately owns no installer, Compose project, state file,
manager, or uninstall boundary. It prepares the development image, its
profile-scoped service and the command for entering that service.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
from pathlib import Path
from typing import Mapping

from .ownership import DOCKER_BUILD_FINGERPRINT_LABEL, DOCKER_INSTALL_UUID_LABEL
from .state import InstallState, docker_build_compute_mode


_REQUIRED_PROJECTS = (
    ("payload/runtime/common/protocol", "pyproject.toml"),
    ("payload/runtime/common/elesim_interfaces", "package.xml"),
    ("payload/runtime/common/elesim_interfaces", "CMakeLists.txt"),
    ("payload/runtime/docker/pilot/app", "pyproject.toml"),
    ("payload/runtime/docker/ui/app", "pyproject.toml"),
    ("payload/runtime/docker/sim/app", "pyproject.toml"),
    ("payload/runtime/native/robot/app", "pyproject.toml"),
)
_RUNTIME_CONTRACT_FILES = (
    ("payload/runtime/docker/shared/Dockerfile.app", "shared/Dockerfile.app"),
    ("payload/runtime/docker/pilot/requirements.lock", "pilot/requirements.lock"),
    ("payload/runtime/docker/pilot/entrypoint", "pilot/entrypoint"),
    ("payload/runtime/docker/pilot/Dockerfile.release", "pilot/Dockerfile.release"),
    ("payload/runtime/docker/sim/requirements.lock", "sim/requirements.lock"),
    ("payload/runtime/docker/sim/entrypoint", "sim/entrypoint"),
    ("payload/runtime/docker/sim/Dockerfile.release", "sim/Dockerfile.release"),
    ("payload/runtime/docker/ui/requirements.lock", "ui/requirements.lock"),
    ("payload/runtime/docker/ui/entrypoint", "ui/entrypoint"),
    ("payload/runtime/docker/ui/Dockerfile.release", "ui/Dockerfile.release"),
    ("payload/runtime/native/robot/requirements.lock", "robot/requirements.lock"),
)
_DEVELOPER_USERNAME = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")


def resolve_developer_username() -> str:
    """Resolve a deterministic account name without requiring host passwd."""

    for variable in ("ELESIM_HOST_USER", "USER", "LOGNAME"):
        candidate = os.environ.get(variable, "").strip()
        if _DEVELOPER_USERNAME.fullmatch(candidate):
            return candidate
    return "dev"


def validate_developer_workspace(workspace: Path) -> None:
    """Require an existing complete checkout; attachments never clone source."""

    if workspace.is_symlink() or not workspace.is_dir():
        raise ValueError(
            f"developer workspace must be an existing non-symlink directory: "
            f"{workspace}"
        )
    if not (workspace / ".git").is_dir() or not all(
        (workspace / project / marker).is_file()
        for project, marker in _REQUIRED_PROJECTS
    ):
        raise ValueError(
            "developer attachment requires a complete EleSim Git checkout: "
            f"{workspace}"
        )


def write_developer_context(*, source_root: Path, context: Path) -> None:
    """Copy prepacked developer image inputs into an owned build context."""

    source = source_root / "payload/runtime/docker/dev"
    quadrants = source.parent / "sim/quadrants"
    stage = quadrants / "Dockerfile.stage"
    patches = tuple(quadrants / name for name in (
        "build.sh", "newton-args.patch", "whole-kernel-cse.patch", "scene-compile.patch",
    ))
    genesis = source.parent / "sim/app/elesim_sim/simulation/genesis"
    engine_inputs = tuple(genesis / name for name in (
        "stationary_joints.patch", "rigid_substeps.patch", "frozen_import.patch", "verify_engine.py",
    ))
    names = ("Dockerfile", "requirements.lock", "entrypoint.sh", "dev-env.sh")
    # An attached checkout can predate the shared Sim engine build stage.
    recipe = source / "Dockerfile"
    content = recipe.read_bytes() if recipe.is_file() else b""
    needs_engine = b"quadrants_builder" in content or b"/tmp/elesim/engine" in content
    extra = (stage, *patches, *engine_inputs) if needs_engine else ()
    required = tuple(source / name for name in names) + extra + (
        source_root / "payload/runtime/docker/shared/robotpkg.asc",
        source_root / "payload/runtime/docker/shared/install_go2_pympc.sh",
        source_root / "payload/runtime/docker/shared/generate_go2_pympc.py",
    ) + tuple(source_root / relative for relative, _ in _RUNTIME_CONTRACT_FILES)
    missing = tuple(path for path in required if not path.is_file())
    if missing:
        rendered = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"developer image inputs are incomplete:\n{rendered}")
    if os.path.lexists(context):
        if context.is_symlink() or not context.is_dir():
            raise ValueError(f"developer image context must be a directory: {context}")
        shutil.rmtree(context)
    context.mkdir(mode=0o700, parents=True)
    for name in names:
        shutil.copy2(source / name, context / name)
    if needs_engine:
        (context / "Dockerfile").write_bytes(stage.read_bytes() + b"\n" + content)
        for directory, inputs in (("quadrants", patches), ("engine", engine_inputs)):
            (context / directory).mkdir()
            for path in inputs:
                shutil.copy2(path, context / directory / path.name)
    shutil.copy2(
        source_root / "payload/runtime/docker/shared/robotpkg.asc",
        context / "robotpkg.asc",
    )
    for name in ("install_go2_pympc.sh", "generate_go2_pympc.py"):
        shutil.copy2(source_root / "payload/runtime/docker/shared" / name, context / name)
    runtime_contract = context / "runtime-contract"
    for relative, destination in _RUNTIME_CONTRACT_FILES:
        target = runtime_contract / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_root / relative, target)


def developer_service(
    *,
    state: InstallState,
    context: Path,
    data_root: Path,
    install_uuid: str,
    build_fingerprint: str,
    image: str = "elesim/dev:local",
    container_name: str = "elesim-dev",
    project: str | None = None,
) -> dict[str, object]:
    """Return the optional dev shell service for one install namespace."""

    workspace = state.developer_attachment.workspace_path
    if workspace is None:
        raise ValueError("developer service requires an active attachment")
    validate_developer_workspace(workspace)
    username = resolve_developer_username()
    home = data_root / "home"
    cache = data_root / "cache"
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    labels: Mapping[str, str] = {
        DOCKER_INSTALL_UUID_LABEL: install_uuid,
        DOCKER_BUILD_FINGERPRINT_LABEL: build_fingerprint,
    }
    if project is not None:
        labels = {
            **labels,
            "com.docker.compose.project": project,
        }
    environment: dict[str, object] = {
        "HOME": str(home),
        "USER": username,
        "LOGNAME": username,
        "ELESIM_HOST_USER": username,
        "ELESIM_WORKSPACE": str(workspace),
        "ELESIM_RUNTIME_ROLES": ",".join(state.roles),
        "ELESIM_GO2_MPC_ENABLED": "1" if state.install_go2_mpc else "0",
        "DISPLAY": "${DISPLAY:-:0}",
        "WAYLAND_DISPLAY": "${WAYLAND_DISPLAY:-}",
        "XDG_RUNTIME_DIR": "${XDG_RUNTIME_DIR:-}",
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
    }
    service: dict[str, object] = {
        "image": image,
        "container_name": container_name,
        "build": {
            "context": str(context),
            "labels": dict(labels),
            "args": {
                "USERNAME": username,
                "UID": str(os.getuid()),
                "GID": str(os.getgid()),
                "COMPUTE_MODE": docker_build_compute_mode(state.compute.gpu_mode),
                "INSTALL_GO2_MPC": "1" if state.install_go2_mpc else "0",
                "INSTALL_GO2_PYMPC": "1" if state.install_go2_mpc else "0",
            },
        },
        "profiles": ("developer",),
        # The persistent sleep process cannot reap orphaned multiprocessing
        # helpers after an exec session exits (resource tracker, forkserver).
        "init": True,
        "privileged": True,
        "labels": {DOCKER_INSTALL_UUID_LABEL: install_uuid},
        "network_mode": "host",
        "ipc": "host",
        "shm_size": "4gb",
        "working_dir": str(workspace),
        "environment": environment,
        "volumes": [
            f"{workspace}:{workspace}:rw",
            f"{home}:{home}:rw",
            f"{cache}:{cache}:rw",
            "/dev:/dev",
            "/tmp/.X11-unix:/tmp/.X11-unix:rw",
        ],
        "command": ("sleep", "infinity"),
        "restart": "unless-stopped",
    }
    if state.compute.gpu_mode == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    elif state.compute.gpu_mode == "specific":
        environment["NVIDIA_DRIVER_CAPABILITIES"] = "compute,utility,graphics,video"
        service["deploy"] = {
            "resources": {
                "reservations": {
                    "devices": (
                        {
                            "driver": "nvidia",
                            "device_ids": (state.compute.gpu_device,),
                            "capabilities": ("gpu",),
                        },
                    )
                }
            }
        }
    else:
        environment["NVIDIA_DRIVER_CAPABILITIES"] = "compute,utility,graphics,video"
        environment["CUDA_VISIBLE_DEVICES"] = None
        service["gpus"] = "all"
    if state.developer_attachment.wslg:
        service["volumes"].append("/mnt/wslg:/mnt/wslg:rw")  # type: ignore[union-attr]
        environment["WAYLAND_DISPLAY"] = "${WAYLAND_DISPLAY:-wayland-0}"
        environment["XDG_RUNTIME_DIR"] = "${XDG_RUNTIME_DIR:-/mnt/wslg/runtime-dir}"
        environment["PULSE_SERVER"] = "${PULSE_SERVER:-unix:/mnt/wslg/PulseServer}"
    return service


def developer_wrapper(
    *,
    guard: str,
    compose_command: str,
    compose_directory: Path,
    container: str,
    image: str,
    install_uuid: str,
    fingerprint: str,
    image_project: str | None,
) -> str:
    """Enter the installed dev attachment, reconciling it only when needed."""

    def label(key: str) -> str:
        return '{{with index .Config.Labels "' + key + '"}}{{.}}{{end}}'

    image_metadata = "|".join((
        label(DOCKER_INSTALL_UUID_LABEL), label("com.docker.compose.project"),
        label("com.docker.compose.service"), label(DOCKER_BUILD_FINGERPRINT_LABEL),
    ))
    container_metadata = "|".join((
        label(DOCKER_INSTALL_UUID_LABEL), label("com.docker.compose.service"),
        label("com.docker.compose.project"), "{{.State.Status}}", "{{.Config.Image}}",
        label("com.docker.compose.config-hash"), label(DOCKER_BUILD_FINGERPRINT_LABEL),
    ))
    return (
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + guard
        + f"dev_compose=({compose_command})\n"
        + f"dev_container={shlex.quote(container)}\n"
        + f"dev_tag={shlex.quote(image)}\n"
        + f"dev_owner={shlex.quote(install_uuid)}\n"
        + f"dev_project={shlex.quote(image_project or '')}\n"
        + f"dev_fingerprint={shlex.quote(fingerprint)}\n"
        + f"image_format={shlex.quote(image_metadata)}\n"
        + f"container_format={shlex.quote(container_metadata)}\n"
        + """(
  # Serialize concurrent first attachments. Never hold the lock across the user's shell.
  flock -x 9
  recreate=()
  container_id="$(docker container ls -aq --no-trunc --filter "name=^/${dev_container}$")"
  if [[ -n $container_id ]]; then
    metadata="$(docker container inspect --format "$container_format" "$container_id")"
    IFS='|' read -r owner service project state image_ref config_hash actual_fingerprint <<< "$metadata"
    if [[ $owner != "$dev_owner" || $service != dev || ( -n $dev_project && $project != "$dev_project" ) ]]; then
      printf 'Developer container ownership mismatch: %s\\n' "$dev_container" >&2
      exit 73
    fi
    case $state in
      running|exited|created) ;;
      *) printf 'Cannot attach to developer container in state %s: %s\\n' "$state" "$dev_container" >&2; exit 75 ;;
    esac
    # The generated service never overrides the build fingerprint label. Docker
    # copies it from the image at creation, even if the original index later disappears.
    if [[ $image_ref == "$dev_tag" && $actual_fingerprint == "$dev_fingerprint" && -n $config_hash ]]; then
      desired="$("${dev_compose[@]}" --profile developer config --hash dev)"
      if [[ $desired == "dev $config_hash" ]]; then
        if [[ $state != running ]]; then docker container start "$container_id" >/dev/null; fi
        exit 0
      fi
    fi
    # A stale or unprovable attachment must not survive Compose's own ID check.
    recreate=(--force-recreate)
  fi
  tag_id="$(docker image ls --quiet --no-trunc "$dev_tag")"
  if [[ -n $tag_id ]]; then
    metadata="$(docker image inspect --format "$image_format" "$tag_id")"
    IFS='|' read -r owner project service actual_fingerprint <<< "$metadata"
    if [[ $owner != "$dev_owner" || ( -n $dev_project && $project != "$dev_project" ) || ( -n $service && $service != dev ) ]]; then
      printf 'Developer image ownership mismatch: %s\\n' "$dev_tag" >&2
      exit 73
    fi
    if [[ $actual_fingerprint == "$dev_fingerprint" ]]; then
      "${dev_compose[@]}" --profile developer up "${recreate[@]}" -d --no-build dev
      exit 0
    fi
  fi
  "${dev_compose[@]}" --profile developer up "${recreate[@]}" -d --build dev
"""
        + f") 9<{shlex.quote(str(compose_directory))}\n"
        + """if [[ ${1:-} == runtime-parity ]]; then
  shift
  exec "${dev_compose[@]}" exec dev /usr/local/bin/elesim-dev-env --runtime-parity "$@"
fi
if [[ $# -eq 0 ]]; then set -- bash; fi
exec "${dev_compose[@]}" exec dev /usr/local/bin/elesim-dev-env "$@"
"""
    )


__all__ = [
    "developer_service",
    "developer_wrapper",
    "resolve_developer_username",
    "validate_developer_workspace",
    "write_developer_context",
]
