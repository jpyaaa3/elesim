"""Build and consume GPU kernel caches without DDS or device commands."""
from __future__ import annotations

import ctypes
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import yaml


SEED = Path("/opt/elesim/pilot-curobo")


def _device() -> list:
    driver = ctypes.c_int()
    cuda = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    major, minor = ctypes.c_int(), ctypes.c_int()
    if (cuda.cuInit(0) or cuda.cuDriverGetVersion(ctypes.byref(driver))
            or cuda.cuDeviceGet(ctypes.byref(device), 0)
            or cuda.cuDeviceGetName(name, len(name), device)
            or cuda.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device)):
        raise RuntimeError("cannot identify CUDA device or driver")
    return [driver.value, name.value.decode(), major.value, minor.value]


def identity(model: Path, world: Path) -> str:
    """Identify compiled code, device ABI and exact planning inputs, not the release."""
    import torch

    # cuInit fixes the CUDA cache path for the lifetime of a process.
    # Identify device zero in the same visibility namespace before activating CUDA.
    device = json.loads(subprocess.check_output(
        [sys.executable, "-m", "elesim_pilot.curobo_warmup", "--device"], timeout=30,
    ))
    versions = [metadata.version(name) for name in ("nvidia-curobo", "warp-lang", "torch")]
    key = [1, *versions, torch.version.cuda, *device]
    package = Path(util.find_spec("curobo").origin).parent
    artifacts = [model / name for name in ("arm.urdf", "robot.yml", "metadata.json")]
    artifacts += [world, Path(__file__).parent / "robot/arm/curobo.py",
                  Path(__file__).parent / "robot/arm/go2_world.py",
                  package / "cuda_robot_model/cuda_robot_generator.py"]
    artifacts.extend(sorted((package / "curobolib").glob("*.so")))
    key.extend(hashlib.sha256(path.read_bytes()).hexdigest() for path in artifacts)
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def configure(root: Path) -> None:
    # Validate both paths before changing either library's process environment.
    paths = {"CUDA_CACHE_PATH": root / "cuda", "XDG_CACHE_HOME": root / "xdg"}
    for path in paths.values():
        if root.is_symlink() or path.is_symlink():
            raise ValueError(f"unexpected cuRobo cache symlink: {path}")
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path):
            pass
    os.environ.update({name: str(path) for name, path in paths.items()})


def restore(model: Path, world: Path) -> str:
    """Keep the installation seed immutable, even when multiple Pilots start."""
    if not SEED.is_dir():
        return "no_seed"
    try:
        key = identity(Path(model), Path(world))
        parent = Path.home() / ".cache" / "elesim-curobo"
        if parent.is_symlink():
            raise ValueError("unexpected cuRobo cache root symlink")
        destination = parent / key
        if (SEED / "identity").read_text() != key:
            print("[pilot] cuRobo cache incompatible with current device or inputs", flush=True)
            if not any(os.environ.get(name) for name in ("CUDA_CACHE_PATH", "XDG_CACHE_HOME")):
                # A model override can differ from the installation snapshot.
                # Keep new kernels separate from both the seed and its runtime copy.
                configure(parent / ("runtime-" + key))
            return "incompatible"
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        existing = destination.exists()
        if not existing:
            with tempfile.TemporaryDirectory(dir=parent) as tmp:
                stage = Path(tmp) / "cache"
                shutil.copytree(SEED / "cache", stage)
                try:
                    stage.rename(destination)
                except OSError:
                    # Another worker may have atomically published its copy first.
                    if not destination.is_dir() or destination.is_symlink():
                        raise
                    existing = True
        configure(destination)
        print("[pilot] cuRobo kernel cache selected", flush=True)
        return "reused" if existing else "restored"
    except (subprocess.SubprocessError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"[pilot] cuRobo cache unavailable: {exc}", flush=True)
        return "unavailable"


def main() -> None:
    if sys.argv[1:] == ["--device"]:
        print(json.dumps(_device()))
        return
    from elesim_pilot.config import load_app_config

    config = Path("/opt/elesim/config/pilot/config.yaml")
    ik = load_app_config(str(config)).ik_config
    if not ik.curobo_world:
        return
    model = (config.parent / ik.curobo_model).resolve()
    world = (config.parent / ik.curobo_world).resolve()
    if sys.argv[1:] == ["--identity"]:
        print(identity(model, world))
        return
    from elesim_pilot.robot.arm.curobo import CuRoboPlanner

    seed = Path("/seed")
    configure(seed / "cache")
    key = identity(model, world)
    started = time.monotonic()
    planner = CuRoboPlanner(model, world=yaml.safe_load(world.read_text()))
    planner.warmup()
    (seed / "identity").write_text(key)
    print(f"[pilot] installation warmup {time.monotonic()-started:.3f}s", flush=True)


if __name__ == "__main__":
    main()
