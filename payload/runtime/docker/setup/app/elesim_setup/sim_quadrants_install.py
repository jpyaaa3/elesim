"""Prepare physics and MPPI caches on the target Docker engine."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from .releases import runtime_data_digest


def seed_path(prefix: Path, image_id: str, data_digest: str) -> Path:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) or not re.fullmatch(
        r"[0-9a-f]{64}", data_digest
    ):
        raise ValueError("invalid Sim release identity")
    return prefix / "cache" / "sim-quadrants" / f"{image_id.removeprefix('sha256:')}-{data_digest}"


def compute_arguments(service: dict) -> tuple[list[str], bool]:
    environment = service.get("environment", {})
    reservations = service.get("deploy", {}).get("resources", {}).get("reservations", {})
    devices = reservations.get("devices", [])
    requested = os.environ.get("ELESIM_WARMUP_GPU")
    if not devices and not service.get("gpus"):
        return ["--env", "CUDA_VISIBLE_DEVICES="], True
    if requested is not None and not re.fullmatch(
        r"(?:0|[1-9][0-9]*|GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})", requested
    ):
        raise ValueError("ELESIM_WARMUP_GPU must be one GPU index or full GPU UUID")
    if devices:
        ids = devices[0].get("device_ids", [])
        if len(devices) != 1 or len(ids) != 1 or not re.fullmatch(r"[A-Za-z0-9_.:/-]+", ids[0]):
            raise ValueError("expected one specific warmup GPU reservation")
        if requested is not None and requested != ids[0]:
            raise ValueError("ELESIM_WARMUP_GPU conflicts with the installed GPU reservation")
        arguments = ["--gpus", f"device={ids[0]}"]
    elif requested is not None:
        # Only narrow an unrestricted Compose request. A host index must
        # never be reapplied inside the resulting single-device container.
        if service["gpus"] not in ("all", [{"count": -1}]):
            raise ValueError("ELESIM_WARMUP_GPU requires an unrestricted Compose GPU request")
        if environment.get("CUDA_VISIBLE_DEVICES") not in (None, requested):
            raise ValueError("ELESIM_WARMUP_GPU conflicts with CUDA_VISIBLE_DEVICES")
        arguments = ["--gpus", f"device={requested}"]
    else:
        arguments = ["--gpus", "all"]
        visible = environment.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            arguments.extend(("--env", f"CUDA_VISIBLE_DEVICES={visible}"))
    if service.get("runtime") == "nvidia":
        arguments.extend(("--runtime", "nvidia"))
    arguments.extend(("--env", "NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics"))
    return arguments, False


def _reuse_key(identity: str, data_digest: str, compute: list[str]) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", identity):
        raise ValueError("invalid Sim warmup fingerprint")
    return hashlib.sha256(json.dumps([1, identity, data_digest, compute]).encode()).hexdigest()


def _restore(entry: Path, destination: Path, *, numba: bool = False) -> bool:
    if not entry.exists():
        return False
    try:
        for path in (entry, entry / "seed", entry / "sha256"):
            info = path.lstat()
            if info.st_uid != os.getuid() or info.st_mode & 0o022 or path.is_symlink():
                raise ValueError("unsafe Sim cache ownership or permissions")
        receipt = entry / "sha256"
        if not receipt.is_file() or receipt.stat().st_size != 64:
            raise ValueError("invalid Sim cache receipt")
        expected = receipt.read_text()
        source = entry / "seed"
        if runtime_data_digest(source) != expected:
            raise ValueError("Sim cache checksum mismatch")
        with tempfile.TemporaryDirectory(prefix=".copy-", dir=entry.parent) as tmp:
            stage = Path(tmp) / "seed"
            shutil.copytree(source, stage, symlinks=True)
            if numba:
                _validate_numba(stage)
            elif not any((stage / "quadrants/qdcache").iterdir()):
                raise ValueError("empty Quadrants cache")
            if runtime_data_digest(stage) != expected:
                raise ValueError("incomplete Sim cache copy")
            stage.rename(destination)
        return True
    except (OSError, ValueError) as error:
        print(f"[elesim-update] ignoring invalid Sim cache: {error}", file=sys.stderr)
        return False


def _remember(entry: Path, source: Path) -> None:
    if os.path.lexists(entry):
        return
    with tempfile.TemporaryDirectory(prefix=".save-", dir=entry.parent) as tmp:
        record = Path(tmp) / "record"
        record.mkdir(mode=0o700)
        digest = runtime_data_digest(source)
        shutil.copytree(source, record / "seed", symlinks=True)
        if runtime_data_digest(record / "seed") != digest:
            raise ValueError("Sim cache changed while saving")
        (record / "sha256").write_text(digest)
        record.rename(entry)


def _validate_numba(root: Path) -> None:
    # The compiler emits one directory of paired indexes and overloads.
    buckets = list(root.iterdir())
    if len(buckets) != 1 or not re.fullmatch(r"utils_[a-f0-9]+", buckets[0].name):
        raise ValueError("invalid Genesis Numba directory")
    expected = set()
    for name, count in (("quat_mul", 1), ("quat_to_R", 2), ("quat_to_xyz", 1),
                        ("transform_by_quat", 2), ("z_up_to_R", 2)):
        indexes = list(buckets[0].glob(f"geom._np_{name}-*.nbi"))
        if len(indexes) != 1:
            raise ValueError(f"missing or ambiguous Numba index for {name}")
        index = indexes[0]
        expected.add(index)
        expected.update(index.with_suffix(f".{n}.nbc") for n in range(1, count + 1))
    if set(buckets[0].iterdir()) != expected or any(
        not f.is_file() or not f.stat().st_size for f in expected
    ):
        raise ValueError("incomplete Genesis Numba cache")


def prepare_numba(prefix: Path, image_id: str) -> None:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("invalid Sim image identity")
    root = prefix / "cache/sim-floor-numba"
    destination = root / image_id.removeprefix("sha256:")
    for path in (root.parent, root, destination):
        if path.is_symlink() or (path.exists() and (
            not path.is_dir() or path.stat().st_uid != os.getuid()
        )):
            raise ValueError(f"unsafe Sim floor cache directory: {path}")
    if destination.is_dir():
        return
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    run = [
        "docker", "run", "--rm", "--network", "none", "--pull", "never",
        "--read-only", "--tmpfs", "/tmp:rw,exec,mode=1777",
        "--user", f"{os.getuid()}:{os.getgid()}", "--env", "HOME=/tmp",
        "--env", "XDG_CACHE_HOME=/tmp", "--entrypoint", "python3",
    ]
    entry = None
    try:
        key = subprocess.check_output([
            *run, image_id, "-c",
            "from elesim_sim.warmup_identity import numba_identity; print(numba_identity())",
        ], text=True, timeout=60).strip()
        if not re.fullmatch(r"[0-9a-f]{64}", key):
            raise ValueError("invalid Numba fingerprint")
        entry = root / (".reuse-" + key)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"[elesim-update] Numba identity unavailable: {error}", file=sys.stderr)
    if entry and _restore(entry, destination, numba=True):
        print("[elesim-update] reused verified Sim Numba cache:", entry.name, flush=True)
        return
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=root) as tmp:
        stage = Path(tmp) / "seed"
        stage.mkdir(mode=0o700)
        subprocess.run([
            *run, "--volume", f"{stage}:/seed:rw", image_id, "-m", "elesim_sim.floor_numba", "/seed",
        ], check=True)
        runtime_data_digest(stage)
        _validate_numba(stage)
        stage.rename(destination)
    if entry:
        try:
            _remember(entry, destination)
        except (OSError, ValueError) as error:
            print(f"[elesim-update] could not save reusable Numba cache: {error}", file=sys.stderr)
    print("[elesim-update] prepared Sim floor Numba cache", flush=True)


def prepare(prefix: Path, snapshot: Path, image_id: str, service: dict) -> None:
    data_digest = runtime_data_digest(snapshot)
    destination = seed_path(prefix, image_id, data_digest)
    seed_root = destination.parent
    for path in (destination, seed_root, seed_root.parent):
        if path.is_symlink() or (path.exists() and (
            not path.is_dir() or path.stat().st_uid != os.getuid()
        )):
            raise ValueError(f"unsafe Quadrants cache directory: {path}")
    if destination.is_dir():
        return
    floor_seed = prefix / "cache" / "sim-floor-numba" / image_id.removeprefix("sha256:")
    config = snapshot / "config" / "sim"
    data = snapshot / "data"
    for path in (config / "config.yaml", data, floor_seed):
        if not path.exists() or any(parent.is_symlink() for parent in (path, *path.parents)):
            raise ValueError(f"missing or unsafe Sim warmup input: {path}")

    compute, cpu = compute_arguments(service)
    # Warmup bypasses Compose and the normal Sim entrypoint. Mirror only the
    # specific read-only WSL driver mount and graphics device we generate.
    environment = service.get("environment", {})
    if not cpu and environment.get("GALLIUM_DRIVER") == "d3d12":
        adapter = environment.get("MESA_D3D12_DEFAULT_ADAPTER_NAME")
        if not adapter:
            raise ValueError("missing WSLg Sim warmup adapter")
        compute.extend((
            "--device", "/dev/dxg:/dev/dxg",
            "--volume", "/usr/lib/wsl:/usr/lib/wsl:ro",
            "--env", "GALLIUM_DRIVER=d3d12",
            "--env", "EGL_PLATFORM=surfaceless",
            "--env", "__GLX_VENDOR_LIBRARY_NAME=mesa",
            "--env", f"MESA_D3D12_DEFAULT_ADAPTER_NAME={adapter}",
        ))
    seed_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    run = [
        "docker", "run", "--rm", "--network", "none", "--pull", "never",
        "--read-only", "--tmpfs", "/tmp:rw,exec,mode=1777",
        "--shm-size", "2g", "--user", f"{os.getuid()}:{os.getgid()}",
        "--env", "HOME=/tmp", "--env", "XDG_CACHE_HOME=/tmp/elesim-warmup",
        "--env", "CUDA_CACHE_PATH=/tmp/elesim-warmup/cuda",
        *compute,
    ]
    entry = None
    try:
        identity = subprocess.check_output([
            *run, "--entrypoint", "python3", image_id, "-m", "elesim_sim.warmup_identity",
            *(["--cpu"] if cpu else []),
        ], text=True, timeout=60).strip()
        entry = seed_root / (".reuse-" + _reuse_key(identity, data_digest, compute))
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"[elesim-update] Sim cache identity unavailable: {error}", file=sys.stderr)
    if entry and _restore(entry, destination):
        print("[elesim-update] reused verified Sim cache:", entry.name, flush=True)
        return
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=seed_root) as temporary:
        stage = Path(temporary) / "seed"
        stage.mkdir(mode=0o700)
        subprocess.run(
            [
                *run,
                "--volume", f"{config}:/opt/elesim/config/sim:ro",
                "--volume", f"{data}:/opt/elesim/data:ro",
                "--volume", f"{floor_seed}:/opt/elesim/sim-floor-numba:ro",
                "--volume", f"{stage}:/seed:rw",
                "--entrypoint", "/bin/bash", image_id, "-ec",
                """
source /opt/ros/humble/setup.bash
source /opt/elesim/ros/install/setup.bash
if [[ ${GALLIUM_DRIVER:-} == d3d12 ]]; then
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
mkdir -p -- "$CUDA_CACHE_PATH"
python3 -m elesim_sim.quadrants_warmup /opt/elesim/config/sim/config.yaml "$@"
# Snapshot the physics cache before EGL work. Only the renderer writes to
# these trees. The independent MPPI process uses its own CUDA scratch path.
cp -a -- "$XDG_CACHE_HOME/quadrants" /seed/quadrants
for cache in cuda genesis/gsd; do
    if [[ -d "$XDG_CACHE_HOME/$cache" && -n "$(ls -A -- "$XDG_CACHE_HOME/$cache")" ]]; then
        cp -a -- "$XDG_CACHE_HOME/$cache" "/seed/${cache##*/}"
    fi
done
mkdir -p /tmp/jax-cuda
CUDA_CACHE_PATH=/tmp/jax-cuda ELESIM_VERIFY_MPPI_SEED=1 python3 -m elesim_sim.quadrants_warmup /opt/elesim/config/sim/config.yaml --jax-only "$@" &
jax_pid=$!
if python3 -m elesim_sim.quadrants_warmup /opt/elesim/config/sim/config.yaml --render-only "$@"; then
    for bucket in "$XDG_CACHE_HOME"/numba/{utils,pyrender}_*; do
        if [[ -d "$bucket" ]]; then
            mkdir -p /seed/numba
            cp -a -- "$bucket" /seed/numba/
        fi
    done
    cp -a -- "$XDG_CACHE_HOME/quadrants" /seed/
    if [[ -n "$(ls -A -- "$CUDA_CACHE_PATH")" ]]; then
        cp -a -- "$CUDA_CACHE_PATH" /seed/
    fi
else
    touch /seed/.incomplete
    echo "[elesim-update] render warmup failed, keeping physics caches" >&2
fi
if wait "$jax_pid"; then
    shopt -s nullglob
    executables=("$XDG_CACHE_HOME"/elesim-mppi-xla/jit_packed_optimize-*-cache)
    expected=legacy
    receipt="$XDG_CACHE_HOME/.mppi-expected"
    if [[ -f "$receipt" && ! -L "$receipt" ]]; then
        expected="shared-$(<"$receipt")"
    elif [[ -e "$receipt" || -L "$receipt" ]]; then
        expected=invalid
    fi
    # Older Sim images compiled three distinct layouts per topology.
    case "$expected:${#executables[@]}" in
        shared-1:1|shared-2:2|legacy:3|legacy:6) complete=yes ;;
        *) complete=no ;;
    esac
    for executable in "${executables[@]}"; do
        [[ -f "$executable" && -s "$executable" && ! -L "$executable" ]] || complete=no
    done
    if [[ "$complete" == yes ]]; then
        cp -a -- "$XDG_CACHE_HOME/elesim-mppi-xla" /seed/elesim-mppi-xla
    elif [[ -d "$XDG_CACHE_HOME/elesim-mppi-xla" || "$expected" != legacy ]]; then
        touch /seed/.incomplete
        echo "[elesim-update] incomplete MPPI cache, skipping JAX seed" >&2
    fi
else
    touch /seed/.incomplete
    echo "[elesim-update] JAX warmup failed, keeping physics caches" >&2
fi
""", "sim-quadrants-warmup", *(["--cpu"] if cpu else []),
            ],
            check=True,
        )
        if not any((stage / "quadrants/qdcache").iterdir()):
            raise ValueError("Sim warmup produced an empty Quadrants cache")
        if any(item.is_symlink() or not (item.is_file() or item.is_dir())
               for item in stage.rglob("*")):
            raise ValueError("unsafe Sim warmup output")
        incomplete = stage / ".incomplete"
        if incomplete.exists():
            incomplete.unlink()
            entry = None
        prepared = sorted(item.name for item in stage.iterdir())
        stage.rename(destination)
    if entry:
        try:
            _remember(entry, destination)
        except (OSError, ValueError) as error:
            print(f"[elesim-update] could not save reusable Sim cache: {error}", file=sys.stderr)
    print("[elesim-update] prepared Sim Quadrants cache:", ", ".join(prepared), flush=True)


if __name__ == "__main__":
    started = time.monotonic()
    if sys.argv[1] == "--numba":
        prepare_numba(Path(sys.argv[2]), sys.argv[3])
        print(f"[elesim-update] Sim Numba preparation {time.monotonic() - started:.3f}s")
        sys.exit(0)
    prepare(
        Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3],
        json.load(sys.stdin)["services"]["sim"],
    )
    print(f"[elesim-update] Sim physics and MPPI cache preparation {time.monotonic() - started:.3f}s")
