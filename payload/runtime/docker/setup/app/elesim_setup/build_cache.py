"""Configure a private buildx store without selecting a builder for the user."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid


# BuildKit GC targets retained cache, not the working set of an active build.
CONFIG = """[worker.oci]
  gc = true
  [[worker.oci.gcpolicy]]
    all = true
    reservedSpace = "4GB"
    maxUsedSpace = "32GB"
"""


def _registration(directory: Path, name: str, context: str) -> str:
    instance = directory / "instances" / name
    if instance.resolve() != instance:
        raise ValueError("Unsafe private builder registration")
    data = instance.read_bytes()
    metadata = json.loads(data)
    nodes = metadata["Nodes"]
    if (metadata["Name"] != name or metadata["Driver"] != "docker-container"
            or len(nodes) != 1 or nodes[0]["Name"] != name + "0"):
        raise ValueError("Private builder registration changed")
    return f"{name}\n{context}\n{hashlib.sha256(data).hexdigest()}\n"


def verify(directory: Path, owner: str, context: str) -> str:
    name = "elesim-" + uuid.UUID(owner).hex
    receipt = directory / "owner"
    if receipt.resolve() != receipt or directory.stat().st_uid != os.getuid():
        raise ValueError("Unsafe private builder owner")
    identity = receipt.read_text()
    if not identity.startswith(f"{name}\n{context}\n") or identity != _registration(directory, name, context):
        raise ValueError("Private builder ownership or registration changed")
    return name


def prepare(directory: Path, owner: str) -> None:
    name = "elesim-" + uuid.UUID(owner).hex
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.resolve() != directory or directory.stat().st_uid != os.getuid():
        raise ValueError("Unsafe EleSim builder directory")
    environment = dict(os.environ, BUILDX_CONFIG=str(directory))
    context = environment.get("DOCKER_CONTEXT") or "default"

    def docker(*args: str) -> str:
        return subprocess.check_output(
            ["docker", "--context", context, *args], env=environment, text=True
        ).strip()

    with (directory / "create.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt = directory / "owner"
        if receipt.exists():
            verify(directory, owner, context)
            return
        # Never bootstrap an orphan with the same container or volume name.
        node = "buildx_buildkit_" + name + "0"
        if (docker("container", "ls", "-aq", "--filter", f"name=^/{node}$")
                or node + "_state" in docker("volume", "ls", "-q").splitlines()):
            raise ValueError("Private builder name already has unowned Docker resources")
        config = directory / "buildkitd.toml"
        config.write_text(CONFIG)
        docker("buildx", "create", "--name", name, "--driver", "docker-container",
               "--driver-opt", "image=moby/buildkit:v0.22.0",
               "--driver-opt", "default-load=true", "--buildkitd-config", str(config), context)
        registration = _registration(directory, name, context)
        with receipt.open("x") as out:
            out.write(registration)


def wrapper(prefix: Path, owner: str) -> str:
    directory = shlex.quote(str(prefix / "cache/buildx"))
    helper = shlex.quote(str(prefix / "maintenance/elesim_setup/build_cache.py"))
    name = "elesim-" + uuid.UUID(owner).hex
    return f"""export BUILDX_CONFIG={directory} BUILDX_BUILDER={name} COMPOSE_BAKE=true DOCKER_BUILDKIT=1
build_args=("$@")
while (( ${{#build_args[@]}} )); do
  case ${{build_args[0]}} in
    -f|--file|-p|--project-name|--profile|--project-directory|--env-file|--progress|--ansi|--parallel) build_args=("${{build_args[@]:2}}") ;;
    --*=*|--all-resources|--compatibility|--dry-run) build_args=("${{build_args[@]:1}}") ;;
    build|run|up)
      if [[ ${{build_args[0]}} == build ]]; then
        for build_arg in "${{build_args[@]:1}}"; do
          case $build_arg in
            --builder|--builder=*) echo 'This installation owns its builder selection.' >&2; exit 64 ;;
          esac
        done
      else
        explicit_build=0
        for build_arg in "${{build_args[@]:1}}"; do
          if [[ $build_arg == --build ]]; then explicit_build=1; break; fi
        done
        (( explicit_build )) || break
      fi
      python3 {helper} {directory} {shlex.quote(owner)}
      break ;;
    *) break ;;
  esac
done
"""


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2])
