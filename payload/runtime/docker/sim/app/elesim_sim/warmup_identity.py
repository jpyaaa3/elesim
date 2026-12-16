"""Fingerprint the installed physics and MPPI inputs inside the target image."""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _packages(*, numba: bool = False) -> dict[str, str]:
    # Wheel metadata alone misses post-install Genesis patches and the custom
    # Quadrants native extension. Hash the actual installed trees as well.
    files = {}
    for package in ("genesis", "quadrants", "elesim_sim"):
        root = Path(metadata.distribution({
            "genesis": "genesis-world", "quadrants": "quadrants", "elesim_sim": "elesim-sim",
        }[package]).locate_file(package))
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in root.rglob("*"):
            relative = path.relative_to(root)
            if "__pycache__" in relative.parts or not path.is_file():
                continue
            if package == "elesim_sim" and relative.parts[0] in {"media", "warmup_identity.py"}:
                continue
            if numba and package == "elesim_sim" and relative.as_posix() != "floor_numba.py":
                continue
            files[str(path)] = _hash_file(path)
            if package == "genesis" and path.name in {"geom.py", "jit_render.py"}:
                files[str(path) + ":mtime_ns"] = str(path.stat().st_mtime_ns)
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name.lower().replace("_", "-") == "elesim-sim":
            continue
        record = dist.read_text("RECORD") or ""
        files[name + "==" + dist.version] = hashlib.sha256(record.encode()).hexdigest()
    return files


def fingerprint(cpu: bool, *, numba: bool = False) -> str:
    hardware = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    identity = {
        "probe": _hash_file(Path(__file__)),
        "python": sys.version,
        "host": (platform.machine(), platform.release(), platform.libc_ver()),
        "cpu": [line for line in hardware.splitlines() if line.startswith(
            ("model name", "flags", "Features", "microcode", "CPU part"))],
        "gpu": None if cpu else subprocess.check_output([
            "nvidia-smi", "--query-gpu=uuid,name,compute_cap,driver_version", "--format=csv,noheader",
        ], text=True).strip(),
        "environment": {k: v for k, v in os.environ.items() if k.startswith((
            "CUDA", "NVIDIA", "JAX", "XLA", "QD_", "GENESIS", "NUMBA", "LD_", "PYTHON", "GS_"
        ))},
        "packages": _packages(numba=numba),
        "requirements": _hash_file(Path("/opt/elesim/requirements.lock")),
    }
    if not cpu and not identity["gpu"]:
        raise RuntimeError("missing GPU identity")
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def numba_identity() -> str:
    # Numba checks the source path and stamp in addition to the CPU target.
    # These geometry kernels take fixed arrays, independent of the scene recipe.
    geom = Path(metadata.distribution("genesis-world").locate_file("genesis/utils/geom.py"))
    stamp = geom.stat()
    key = [fingerprint(cpu=True, numba=True), str(geom), stamp.st_mtime_ns, stamp.st_size]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


if __name__ == "__main__":
    print(fingerprint("--cpu" in sys.argv))
