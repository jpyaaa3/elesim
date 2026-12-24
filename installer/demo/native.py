"""Install Robot locally without opening the serial bus or starting either service."""
from __future__ import annotations

import grp
import os
from pathlib import Path
import platform
import shutil
import subprocess

from .artifact import copy_item, identity, inventory
from .ownership import read_record, write_record


def _seed_venv(seed, dest):
    # Reuse only named dependencies. No .pth, editable project or host settings.
    src = seed/"lib/python3.10/site-packages"
    target = dest/"lib/python3.10/site-packages"
    required = ("numpy", "numpy.libs", "numpy-1.26.4.dist-info", "scipy", "scipy.libs",
                "scipy-1.15.3.dist-info", "cv2", "opencv_python_headless.libs",
                "opencv_python_headless-4.11.0.86.dist-info", "yaml", "_yaml", "PyYAML-6.0.2.dist-info")
    for name in required:
        copy_item(src/name, target/name)


def _zed(directory, dest):
    module = directory/"pyzed"
    lib = (directory/"usr/lib/aarch64-linux-gnu/libturbojpeg.so.0").resolve(strict=True)
    if not lib.is_relative_to(directory.resolve()) or not module.is_dir():
        raise ValueError("Invalid ZED dependency directory")
    copy_item(module, dest/"venv/lib/python3.10/site-packages/pyzed")
    copy_item(lib, dest/"native/libturbojpeg.so.0")


def _run(args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def native_id(release):
    return identity(inventory(release))[:20]


def install(release, installation, seed, zed):
    if platform.machine() != "aarch64":
        raise ValueError("Install Robot only on the Jetson")
    if os.geteuid() == 0 or grp.getgrnam("elesim-unitree").gr_gid not in os.getgroups():
        raise ValueError("Use the existing non-root Robot account with its bridge group")
    build = native_id(release)
    dest = installation.root / "native" / build
    marker = dict(owner=installation.owner, build=build)
    if dest.exists():
        if dest.resolve() != dest or read_record(dest/"built.json") != marker:
            raise ValueError(f"Unknown or incomplete native build {dest}")
        preflight(dest)
        return build
    if not seed or not zed:
        raise ValueError("Specify --robot-seed and --zed-libs for the existing native dependencies")
    dest.mkdir(mode=0o750, parents=True, exist_ok=False)
    python = "/usr/bin/python3"
    venv = dest/"venv"
    _run([python, "-m", "venv", "--copies", "--system-site-packages", venv])
    _seed_venv(seed, venv)
    _zed(zed, dest)
    _run([venv/"bin/python3", "-m", "pip", "--disable-pip-version-check", "install", "--no-index",
          "--no-deps", "--no-cache-dir", "--ignore-installed", *sorted((release/"wheels").glob("*.whl"))])
    _run([python, release/"native_arm/build.py", dest/"native/libelesim_arm.so"])
    _run(["/bin/bash", "-ec", 'source /opt/ros/humble/setup.bash; '
          'colcon --log-base "$1/ros/log" build --base-paths "$2/interfaces/elesim_interfaces" '
          '--build-base "$1/ros/build" --install-base "$1/ros/install" --executor sequential',
          "build", dest, release], cwd=dest)
    preflight(dest)
    _authorize_bridge(installation, dest)
    write_record(dest/"built.json", marker)
    return build


def invocation(dest, *args):
    return ["/bin/bash", "-ec",
            'root=$1; shift; source /opt/ros/humble/setup.bash; '
            'source "$root/ros/install/setup.bash"; '
            'export LD_LIBRARY_PATH="$root/native:${LD_LIBRARY_PATH:-}" PYTHONDONTWRITEBYTECODE=1 '
            'PYTHONNOUSERSITE=1; exec "$root/venv/bin/python3" "$@"', "demo", str(dest), *map(str, args)]


def preflight(dest):
    code = """import sys, ctypes, pathlib
import rclpy, elesim_interfaces.msg, elesim_robot.main, elesim_robot.go2.unitree_bridge_daemon
import pyzed.sl, numpy, scipy, cv2
assert (numpy.__version__, scipy.__version__, cv2.__version__) == ('1.26.4', '1.15.3', '4.11.0')
from elesim_robot.arm.dynamixel import _load_library
_load_library(None)
print('Native Robot, bridge, ROSIDL, ZED, arm controller loaded. No device opened.')
"""
    _run(invocation(dest, "-c", code), cwd=dest)


_RUNTIME = ("venv", "native", "ros/install")


def fingerprint(root, *, archive=False):
    if not archive:
        link = root/"venv/lib64"
        if not link.is_symlink() or link.readlink() != Path("lib"):
            raise ValueError("Unrecognized venv/lib64 layout")
    files = {}
    for name in _RUNTIME:
        path = root/name
        if not path.is_dir() or path.resolve() != path:
            raise ValueError(f"Missing or linked native runtime {name}")
        ignored = ("lib64",) if name == "venv" and not archive else ()
        files[name] = inventory(path, exclude=ignored)
    return identity(files)


def verify(inst, state):
    build = state["native"]
    dest = inst.root/"native"/build
    expected = dict(owner=inst.owner, build=build)
    if (native_id(inst.path(state["release"])/"bundle/roles/robot") != build
            or read_record(dest/"built.json") != expected
            or fingerprint(dest) != state["native_digest"]):
        raise ValueError("Native Robot files changed")


def copy_runtime(src, dest, *, archive):
    fingerprint(src, archive=not archive)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in _RUNTIME:
        # The venv created with --copies has just one known relative link.
        # Keep the archive itself free of links, including nested ones.
        def ignore(path, names):
            return ["lib64"] if archive and Path(path) == src/"venv" else []
        shutil.copytree(src/name, dest/name, symlinks=True, ignore=ignore)
    if not archive:
        (dest/"venv/lib64").symlink_to("lib")


def restore(inst, src, data):
    if platform.machine() != "aarch64" or os.geteuid() == 0:
        raise ValueError("Restore native Robot on a matching Jetson as the Robot user")
    dest = inst.root/"native"/data["native"]
    if dest.exists() or dest.resolve() != dest:
        raise ValueError("Use a new prefix for native recovery")
    copy_runtime(src, dest, archive=False)
    if fingerprint(dest) != data["native_digest"]:
        raise ValueError("Robot files changed during restoration")
    preflight(dest)
    _authorize_bridge(inst, dest)
    write_record(dest/"built.json", dict(owner=inst.owner, build=data["native"]))


def _authorize_bridge(installation, dest):
    _run(["setfacl", "-m", "u:elesim-unitree:--x", installation.root, dest.parent])
    _run(["setfacl", "-Rm", "u:elesim-unitree:rX", dest])
