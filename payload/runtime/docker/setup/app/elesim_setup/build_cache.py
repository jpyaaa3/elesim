"""Configure a private buildx store without selecting a builder for the user."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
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
from typing import Callable, TypeVar
import uuid


# BuildKit GC targets retained cache, not the working set of an active build.
CONFIG = """[worker.oci]
{worker_limit}  gc = true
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
        command = ["docker", "--context", context, *args]
        if args[:2] in (("container", "ls"), ("volume", "ls")):
            return _probe(f"BuildKit {args[0]} inventory", lambda timeout: subprocess.check_output(
                command, env=environment, text=True, timeout=timeout,
            )).strip()
        return subprocess.check_output(command, env=environment, text=True).strip()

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
        # One role can still have independent heavy stages (CasADi and
        # Quadrants). Never rewrite an already registered private builder.
        serial = environment.get("ELESIM_SERIAL_BUILDER") == "1"
        config.write_text(CONFIG.format(worker_limit="  max-parallelism = 1\n" if serial else ""))
        docker("buildx", "create", "--name", name, "--driver", "docker-container",
               "--driver-opt", "image=moby/buildkit:v0.22.0",
               "--driver-opt", "default-load=true", "--buildkitd-config", str(config), context)
        registration = _registration(directory, name, context)
        with receipt.open("x") as out:
            out.write(registration)


_T = TypeVar("_T")
_TIMEOUTS = (5, 10, 20)
_HEADROOM = "ELESIM_DESKTOP_BUILD_HEADROOM_GIB"
_COLD_GIB = {"pilot": 16, "sim": 20, "dev": 30}
_SERVICES = _COLD_GIB.keys() | {"ui", "tools"}


def _probe(label: str, query: Callable[[int], _T]) -> _T:
    """Retry read-only queries. Never replay a build, create or bootstrap."""
    for attempt, timeout in enumerate(_TIMEOUTS, 1):
        try:
            return query(timeout)
        except subprocess.TimeoutExpired as exc:
            if attempt == len(_TIMEOUTS):
                raise RuntimeError(
                    f"{label} timed out after {attempt} attempts. "
                    "Check Docker responsiveness and memory pressure before retrying."
                ) from exc
            print(f"EleSim builder: {label} timed out ({timeout}s), "
                  f"retrying query {attempt + 1}/{len(_TIMEOUTS)}", file=sys.stderr)
    raise AssertionError("empty probe schedule")


def _worker_free_kib(worker: str) -> int:
    output = _probe(
        "BuildKit free space",
        lambda timeout: subprocess.check_output(
            ["docker", "exec", worker, "df", "-Pk", "/var/lib/buildkit"],
            text=True, timeout=timeout,
        ),
    )
    row = output.strip().rpartition("\n")[2].split()
    if len(row) != 6 or not row[4].endswith("%") or not row[3].isdecimal():
        raise ValueError("Cannot measure free space on the private BuildKit volume")
    return int(row[3])


def _desktop_disk() -> Path | None:
    """Only inspect a Windows disk for the same local Docker Desktop engine."""
    if not os.environ.get("WSL_DISTRO_NAME"):
        return None

    def query(*args: str) -> str:
        return _probe(args[0] + " Desktop disk query", lambda timeout: subprocess.check_output(
            args, text=True, encoding="utf-8", timeout=timeout, stderr=subprocess.DEVNULL
        )).strip()

    try:
        system, _, engine = query("docker", "info", "--format", "{{.OperatingSystem}}|{{.ID}}").partition("|")
        if system != "Docker Desktop":
            return None
        if not engine or query("docker.exe", "--context", "desktop-linux", "info", "--format", "{{.ID}}") != engine:
            print("EleSim builder: Windows disk space unverified. "
                  "Cannot match Docker Desktop engine IDs.", file=sys.stderr)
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
    except (OSError, subprocess.SubprocessError, UnicodeError, RuntimeError):
        pass
    print("EleSim builder: Windows disk space unverified. Check the Docker Desktop data drive.",
          file=sys.stderr)
    return None


def _desktop_headroom(targets: tuple[str, ...]) -> int:
    configured = os.environ.get(_HEADROOM, "").strip()
    if not configured:
        # New wrappers identify heavy builds. Legacy and tools-only calls keep
        # their existing policy unless an operator explicitly sets a reserve.
        return 5 if _COLD_GIB.keys() & set(targets) else 0
    if not configured.isdecimal():
        raise ValueError(f"{_HEADROOM} must be a nonnegative integer or unset")
    return int(configured)


def _check_desktop_space(disk: Path | None, reserve_gib: int = 0, *, estimate_gib: int = 0) -> None:
    if disk is None:
        return
    free = shutil.disk_usage(disk.parent).free
    if free == 0:
        raise RuntimeError("Docker Desktop data drive is full. "
                           "Free space on the Windows drive holding the Docker disk image and retry.")
    if free <= reserve_gib * 1024**3:
        raise RuntimeError(
            f"Docker Desktop data drive holding {disk} has {free / 1024**3:.2f} GiB free. "
            f"Free space above the {reserve_gib} GiB reserve on that Windows drive "
            f"and retry ({_HEADROOM})."
        )
    if estimate_gib and free < (estimate_gib + reserve_gib) * 1024**3:
        print(f"EleSim builder: low Windows drive space for {disk}: {free / 1024**3:.2f} GiB free. "
              f"Allow roughly {estimate_gib} GiB for a cold build plus {reserve_gib} GiB reserve. "
              "Actual growth depends on cached layers and VHDX reuse.", file=sys.stderr)


def build_space_floor(directory: Path, owner: str, targets: tuple[str, ...] = ()) -> tuple[str, int, Path | None]:
    name = verify(directory, owner, os.environ.get("DOCKER_CONTEXT") or "default")
    disk = _desktop_disk()
    reserve = _desktop_headroom(targets) if disk else 0
    releases = directory.parent.parent / "releases"
    updating = any(releases.glob("*/manifest.json"))
    # A pre-existing VHDX can already contain reusable blocks. This estimate
    # is advisory and must not prohibit a cached build on a smaller drive.
    estimate = sum(_COLD_GIB.get(role, 0) for role in set(targets))
    _check_desktop_space(disk, reserve, estimate_gib=0 if updating else estimate)
    worker = "buildx_buildkit_" + name + "0"
    status = _probe("BuildKit worker inspection", lambda timeout: subprocess.run(
        ["docker", "container", "inspect", "--format", "{{.State.Running}}", worker],
        capture_output=True, text=True, timeout=timeout,
    ))
    if status.stdout.strip() != "true":
        subprocess.run(["docker", "buildx", "inspect", "--bootstrap", name],
                       check=True, stdout=subprocess.DEVNULL, timeout=120)
    initial = _worker_free_kib(worker)
    _check_desktop_space(disk, reserve)
    minimum = 0
    configured = os.environ.get("ELESIM_UPDATE_BUILD_BUDGET_GIB", "").strip()
    if configured and updating:
        if not configured.isdecimal() or int(configured) < 1:
            raise ValueError("ELESIM_UPDATE_BUILD_BUDGET_GIB must be a positive integer or unset")
        budget = int(configured)
        minimum = max(minimum, initial - budget * 1024**2)
    if initial <= 0:
        raise RuntimeError("No free space on the Docker BuildKit volume")
    return worker, minimum, disk


def _commands(command: list[str], targets: tuple[str, ...]) -> list[list[str]]:
    # The wrapper supplies exactly the suffix after Compose's build verb.
    # Never reinterpret flags, option values or arbitrary Compose invocations.
    if (os.environ.get("ELESIM_SERIAL_BUILD") == "1" and len(targets) > 1
            and set(targets) <= _SERVICES and len(set(targets)) == len(targets)):
        print(f"EleSim builder: building one service at a time: {' '.join(targets)}", file=sys.stderr)
        return [command[:-len(targets)] + [role] for role in targets]
    return [command.copy()]


def _check_worker_space(available: int, minimum: int) -> None:
    if available <= minimum:
        reason = "BuildKit volume full"
        if minimum > 0:
            reason = (f"ELESIM_UPDATE_BUILD_BUDGET_GIB={os.environ['ELESIM_UPDATE_BUILD_BUDGET_GIB']}; "
                      "unset to remove the growth limit")
        raise RuntimeError(f"Docker build space limit: {available} KiB free, floor {minimum} KiB ({reason})")


def _build_one(command: list[str], worker: str, minimum: int, disk: Path | None,
               reserve: int, probes: ThreadPoolExecutor) -> int:
    child = subprocess.Popen(command, start_new_session=True)

    def interrupt(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        while True:
            try:
                return child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                _check_desktop_space(disk, reserve)
                # Docker can stall under load. Keep the independent Windows
                # check live without starting overlapping docker exec calls.
                reading = probes.submit(_worker_free_kib, worker)
                while not wait((reading,), timeout=2).done:
                    _check_desktop_space(disk, reserve)
                _check_worker_space(reading.result(), minimum)
    finally:
        signal.signal(signal.SIGTERM, previous)
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def guarded_build(directory: Path, owner: str, command: list[str], targets: tuple[str, ...] = ()) -> int:
    worker, minimum, disk = build_space_floor(directory, owner, targets)
    reserve = _desktop_headroom(targets) if disk else 0
    native = command[:2] == ["docker", "compose"] and os.environ.get("ELESIM_NATIVE_BUILDS") == "1"
    if native:
        if __package__:
            from .native_build import finish, prepare as stage
        else:
            from native_build import finish, prepare as stage
    # Use one baseline across all roles, including time spent exporting images.
    with ThreadPoolExecutor(max_workers=1) as probes:
        for index, step in enumerate(_commands(command, targets)):
            if index:
                _check_desktop_space(disk, reserve)
                _check_worker_space(_worker_free_kib(worker), minimum)
            result = None
            items = stage(directory, owner, step) if native else []
            try:
                if items:
                    _check_worker_space(_worker_free_kib(worker), minimum)
                    _check_desktop_space(disk, reserve)
                result = _build_one(step, worker, minimum, disk, reserve, probes)
                if result:
                    return result
            finally:
                if native:
                    finish(items, result == 0)
    return 0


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
        elesim_build_guard=(python3 {helper} {directory} {shlex.quote(owner)} --guard-compose "${{#build_args[@]}}")
      else
        check_targets=()
        for build_arg in "${{build_args[@]:1}}"; do
          case $build_arg in
            dev|pilot|sim) check_targets+=("$build_arg") ;;
            tools|manager|runtime-tools|ui|tailscale|coturn) ;;
            *) continue ;;
          esac
          if [[ ${{build_args[0]}} == run ]]; then break; fi
        done
        python3 {helper} {directory} {shlex.quote(owner)} --check-space "${{check_targets[@]}}"
      fi
      break ;;
    *) break ;;
  esac
done
"""


if __name__ == "__main__":
    directory, owner = Path(sys.argv[1]), sys.argv[2]
    try:
        if sys.argv[3:4] == ["--guard-compose"]:
            count = int(sys.argv[4])
            command = sys.argv[5:]
            if not 0 < count <= len(command) or command[-count] != "build":
                raise ValueError("Invalid Compose build arguments")
            sys.exit(guarded_build(directory, owner, command, tuple(command[len(command) - count + 1:])))
        if sys.argv[3:4] == ["--guard"]:
            sys.exit(guarded_build(directory, owner, sys.argv[4:]))
        if sys.argv[3:4] == ["--check-space"]:
            build_space_floor(directory, owner, tuple(sys.argv[4:]))
        else:
            prepare(directory, owner)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"EleSim builder: {exc}")
