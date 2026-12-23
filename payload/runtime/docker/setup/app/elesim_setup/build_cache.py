"""Configure a private buildx store without selecting a builder for the user."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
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


def _worker_free_kib(worker: str) -> int:
    output = subprocess.check_output(
        ["docker", "exec", worker, "df", "-Pk", "/var/lib/buildkit"],
        text=True, timeout=5,
    )
    row = output.splitlines()[-1].split()
    if len(row) != 6 or not row[4].endswith("%"):
        raise ValueError("Cannot measure free space on the private BuildKit volume")
    return int(row[3])


_RESERVE_KIB = 8 * 1024**2


def _desktop_disk() -> Path | None:
    """Only inspect a Windows disk for the same local Docker Desktop engine."""
    if not os.environ.get("WSL_DISTRO_NAME"):
        return None

    def query(*args: str) -> str:
        return subprocess.check_output(args, text=True, encoding="utf-8", timeout=5,
                                       stderr=subprocess.DEVNULL).strip()

    try:
        system, _, engine = query("docker", "info", "--format", "{{.OperatingSystem}}|{{.ID}}").partition("|")
        if system != "Docker Desktop" or not engine:
            return None
        if query("docker.exe", "--context", "desktop-linux", "info", "--format", "{{.ID}}") != engine:
            return None
        # Don't guess a drive if the data disk moved or Windows interop is disabled.
        location = query("powershell.exe", "-NoProfile", "-NonInteractive", "-Command", r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$root = Join-Path $env:LOCALAPPDATA 'Docker\wsl'
$settings = Join-Path $env:APPDATA 'Docker\settings-store.json'
if (Test-Path -LiteralPath $settings) {
    $cfg = Get-Content -Raw -LiteralPath $settings | ConvertFrom-Json
    if ($cfg.dataFolder) { $root = $cfg.dataFolder }
    if ($cfg.diskImageLocation) { $root = $cfg.diskImageLocation }
}
foreach ($name in 'disk\docker_data.vhdx','docker_data.vhdx','data\ext4.vhdx') {
    $file = Join-Path $root $name
    if (Test-Path -LiteralPath $file -PathType Leaf) { Write-Output $file; break }
}
""")
        if location:
            disk = Path(query("wslpath", "-u", location))
            if disk.is_absolute() and disk.is_file():
                return disk
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    print("EleSim builder: Windows disk space unverified. Check the Docker Desktop data drive.",
          file=sys.stderr)
    return None


def _check_desktop_space(disk: Path | None) -> None:
    if disk is None:
        return
    free = shutil.disk_usage(disk.parent).free // 1024
    if free <= _RESERVE_KIB:
        raise RuntimeError(f"Docker Desktop data drive has {free} KiB free (8 GiB reserve). "
                           "Free space on the Windows drive holding the Docker disk image and retry.")


def build_space_floor(directory: Path, owner: str) -> tuple[str, int, Path | None]:
    name = verify(directory, owner, os.environ.get("DOCKER_CONTEXT") or "default")
    disk = _desktop_disk()
    _check_desktop_space(disk)
    worker = "buildx_buildkit_" + name + "0"
    status = subprocess.run(["docker", "container", "inspect", "--format",
                             "{{.State.Running}}", worker], capture_output=True,
                            text=True, timeout=5)
    if status.stdout.strip() != "true":
        subprocess.run(["docker", "buildx", "inspect", "--bootstrap", name],
                       check=True, stdout=subprocess.DEVNULL, timeout=120)
    initial = _worker_free_kib(worker)
    # Device headroom is independent of the optional per-update growth limit.
    minimum = _RESERVE_KIB
    releases = directory.parent.parent / "releases"
    configured = os.environ.get("ELESIM_UPDATE_BUILD_BUDGET_GIB", "").strip()
    if configured and any(releases.glob("*/manifest.json")):
        if not configured.isdecimal() or int(configured) < 1:
            raise ValueError("ELESIM_UPDATE_BUILD_BUDGET_GIB must be a positive integer or unset")
        budget = int(configured)
        minimum = max(minimum, initial - budget * 1024**2)
    if initial <= minimum:
        raise RuntimeError(f"Insufficient Docker space for build: {initial} KiB free, reserve {minimum} KiB")
    return worker, minimum, disk


def guarded_build(directory: Path, owner: str, command: list[str]) -> int:
    worker, minimum, disk = build_space_floor(directory, owner)
    child = subprocess.Popen(command, start_new_session=True)

    def interrupt(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        while True:
            try:
                return child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                _check_desktop_space(disk)
                available = _worker_free_kib(worker)
                if available <= minimum:
                    reason = "8 GiB free-space reserve; free disk space"
                    if minimum > _RESERVE_KIB:
                        reason = (f"ELESIM_UPDATE_BUILD_BUDGET_GIB={os.environ['ELESIM_UPDATE_BUILD_BUDGET_GIB']}; "
                                  "unset to remove the growth limit")
                    raise RuntimeError(f"Docker build space limit: {available} KiB free, floor {minimum} KiB ({reason})")
    finally:
        signal.signal(signal.SIGTERM, previous)
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def wrapper(prefix: Path, owner: str) -> str:
    directory = shlex.quote(str(prefix / "cache/buildx"))
    helper = shlex.quote(str(prefix / "maintenance/elesim_setup/build_cache.py"))
    name = "elesim-" + uuid.UUID(owner).hex
    return f"""export BUILDX_CONFIG={directory} BUILDX_BUILDER={name} COMPOSE_BAKE=true DOCKER_BUILDKIT=1
elesim_build_guard=()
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
      if [[ ${{build_args[0]}} == build ]]; then
        elesim_build_guard=(python3 {helper} {directory} {shlex.quote(owner)} --guard)
      else
        python3 {helper} {directory} {shlex.quote(owner)} --check-space
      fi
      break ;;
    *) break ;;
  esac
done
"""


if __name__ == "__main__":
    directory, owner = Path(sys.argv[1]), sys.argv[2]
    try:
        if sys.argv[3:4] == ["--guard"]:
            sys.exit(guarded_build(directory, owner, sys.argv[4:]))
        if sys.argv[3:4] == ["--check-space"]:
            build_space_floor(directory, owner)
        else:
            prepare(directory, owner)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"EleSim builder: {exc}")
