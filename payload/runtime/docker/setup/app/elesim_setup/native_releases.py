"""Build a trusted, resolved Robot source in its final, inactive release directory.

The update coordinator authorizes the repository/revision before calling this
module. Nothing here changes an installed venv, starts a service or opens a
device. A release is visible only after its manifest is atomically published.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile

from ._security_storage import (
    atomic_json, file_sha256, read_json_object, require_regular_file, secure_absolute,
    validate_generation, validate_tree,
)
from .capabilities import detect_jetson_l4t, require_payload_space
from .install_transaction import installation_lock
from .ownership import OwnershipManifest
from .state import InstallState


_ROBOT = Path("payload/runtime/native/robot")
_COMMON = Path("payload/runtime/common")
_DEFAULT = Path("payload/config/robot/default.yaml")
_INPUTS = (
    _ROBOT / "app", _ROBOT / "native_arm", _ROBOT / "requirements.lock",
    _COMMON / "protocol", _COMMON / "elesim_interfaces", _DEFAULT,
)
_REQUIRED = (
    "config/default.yaml", "native/libelesim_arm.so", "venv/bin/python",
    "venv/bin/elesim-robot", "venv/bin/elesim-unitree-bridge", "ros/install/setup.bash",
    "ros/install/local_setup.bash",
)
_CONTRACT = {"schema": 1, "arm_abi": 6, "ipc": 2, "config": 5, "protocol": 6}


def native_installation(prefix: Path) -> tuple[InstallState, OwnershipManifest]:
    if secure_absolute(prefix) != prefix or prefix == Path("/"):
        raise ValueError("absolute native installation prefix required")
    owner = OwnershipManifest.load(require_regular_file(prefix / "install-ownership.json"))
    state = InstallState.load(require_regular_file(prefix / "install-state.json"))
    if (owner.prefix_path != prefix or state.prefix_path != prefix or owner.docker is not None
            or owner.bin_path != state.bin_path or state.install_mode != "native"
            or state.roles != ("robot",)):
        raise ValueError("native Robot installation identity mismatch")
    return state, owner


def _host() -> dict:
    l4t = detect_jetson_l4t(environ={})
    if not l4t or platform.machine() != "aarch64" or not sys.platform.startswith("linux"):
        raise ValueError("native release requires a Jetson ARM64 host")
    ros = require_regular_file(Path("/opt/ros/humble/setup.bash"))
    return {
        "arch": platform.machine(), "os": platform.freedesktop_os_release()["PRETTY_NAME"],
        "l4t": list(l4t), "python": platform.python_version(),
        "python_abi": sys.implementation.cache_tag, "ros": "humble",
        "ros_setup": file_sha256(ros),
    }


def _digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _source_inputs(source: Path) -> dict[str, str]:
    inputs = {}
    for name in _INPUTS:
        path = secure_absolute(source / name)
        if name in {_DEFAULT, _ROBOT / "requirements.lock"}:
            inputs[str(name)] = file_sha256(require_regular_file(path))
            continue
        validate_tree(path)
        files = {str(p.relative_to(path)): file_sha256(p) for p in path.rglob("*") if p.is_file()}
        if not files:
            raise ValueError(f"empty native build input: {name}")
        inputs[str(name)] = _digest(files)
    return inputs


def _inventory(root: Path) -> dict[str, str]:
    files = {}
    for directory, dirs, names in os.walk(root, onerror=_raise_walk_error):
        for name in [*dirs, *names]:
            p = Path(directory) / name
            relative = p.relative_to(root).as_posix()
            info = p.lstat()
            if stat.S_ISDIR(info.st_mode) or relative == "manifest.json":
                continue
            if stat.S_ISLNK(info.st_mode):
                # Even venv --copies normally creates lib64 -> lib.
                if os.path.isabs(os.readlink(p)) or not p.resolve(strict=True).is_relative_to(root):
                    raise ValueError(f"external native release symlink: {p}")
                files[relative] = "link:" + os.readlink(p)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                files[relative] = f"{info.st_mode & 0o111}:{file_sha256(p)}"
            else:
                raise ValueError(f"unexpected native release file: {p}")
    for name in _REQUIRED:
        require_regular_file(root / name)
    return files


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def _run(root: Path, *args: str | Path) -> None:
    # Do not inherit the active overlay, a build virtualenv, Python overrides,
    # operator credentials or an existing vendor's ROS configuration.
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_CONFIG_FILE": os.devnull,
    }
    with tempfile.TemporaryDirectory(prefix="elesim-native-home-") as home:
        subprocess.run(tuple(map(str, args)), cwd=root, env={**env, "HOME": home},
                       check=True, timeout=1800, stdin=subprocess.DEVNULL, stdout=sys.stderr)


def _build(root: Path, source: Path, wheelhouse: Path | None = None) -> None:
    from .source_target import validate_runtime_contract
    validate_runtime_contract(source, ("robot",))
    robot = source / _ROBOT
    venv = root / "venv"
    python = venv / "bin/python"
    base = Path(getattr(sys, "_base_executable", sys.executable)).resolve()
    options = []
    if wheelhouse is not None:
        validate_tree(wheelhouse)
        for line in (robot / "requirements.lock").read_text().splitlines():
            if not re.fullmatch(r"[A-Za-z0-9._-]+==[A-Za-z0-9._+-]+", line):
                raise ValueError("offline migration requires pinned Robot requirements")
        options = ["--no-index", "--only-binary=:all:", "--find-links", wheelhouse]
    _run(root, base, "-m", "venv", "--copies", "--system-site-packages", venv)
    _run(root, python, "-m", "pip", "install", *options, "--upgrade", "pip", "setuptools>=68,<80",
         "packaging>=24.2,<26", "wheel")
    _run(root, python, "-m", "pip", "install", *options, "--ignore-installed", "-r", robot / "requirements.lock")
    with tempfile.TemporaryDirectory(prefix="elesim-native-build-") as work:
        for package in (source / _COMMON / "protocol", robot / "app"):
            copy = shutil.copytree(package, Path(work) / package.name)
            _run(root, python, "-m", "pip", "install", "--no-index", "--no-deps", "--no-build-isolation",
                 "--force-reinstall", copy)
        _run(root, python, robot / "native_arm/build.py", root / "native/libelesim_arm.so")
        # The build tree and checked-out sources will disappear. Install copies.
        _run(root, "/bin/bash", "-ec", """
source /opt/ros/humble/setup.bash
export PYTHONPATH="$1${PYTHONPATH:+:$PYTHONPATH}"
colcon --log-base "$2/log" build --base-paths "$3" --build-base "$2/build" --install-base "$4"
""", "native-colcon", venv / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages",
             work, source / _COMMON / "elesim_interfaces", root / "ros/install")
    (root / "config").mkdir()
    shutil.copyfile(source / _DEFAULT, root / "config/default.yaml")
    _run(root, python, "-m", "pip", "check")


# Resolve modules inside the candidate itself. The venv also exposes system
# packages for Jetson ROS support, which must never shadow either EleSim wheel.
_CHECK = """
from pathlib import Path
from importlib import metadata, util
import sys
import elesim_robot
import elesim_protocol
from elesim_interfaces.msg import EndpointDescriptor
from elesim_protocol.messages import PROTOCOL_VERSION
from elesim_robot.config import SCHEMA_VERSION, load_config
from elesim_robot.go2.unitree_ipc_protocol import PROTOCOL_VERSION as ipc
from elesim_robot.arm.dynamixel import _load_library
root = Path.cwd()
if Path(sys.prefix) != root / "venv" or (PROTOCOL_VERSION, SCHEMA_VERSION, ipc) != (6, 5, 2):
    raise RuntimeError("unsupported native package versions")
for package in (elesim_robot, elesim_protocol):
    if not Path(package.__file__).resolve().is_relative_to(root / "venv"):
        raise RuntimeError("unexpected native package origin")
if not Path(sys.modules[EndpointDescriptor.__module__].__file__).resolve().is_relative_to(root / "ros/install"):
    raise RuntimeError("unexpected ROSIDL overlay")
dist = metadata.distribution("elesim-robot")
for name in ("elesim-robot", "elesim-unitree-bridge"):
    entry, = dist.entry_points.select(group="console_scripts", name=name)
    if not callable(entry.load()):
        raise RuntimeError("missing native entry point")
library = _load_library()
if library.elesim_arm_abi_version() != 7:
    raise RuntimeError("unsupported native arm ABI")
settings = load_config(sys.argv[1])
if settings.camera.enabled and settings.camera.backend == "zed" and util.find_spec("pyzed") is None:
    raise RuntimeError("Jetson camera SDK is unavailable")
if settings.go2.is_active(use_go2=settings.use_go2):
    overlay = Path(settings.go2.ros_workspace) / "install/setup.bash"
    if not overlay.is_file():
        raise RuntimeError("Unitree overlay is missing")
"""


def preflight_native_config(root: Path, config: Path) -> None:
    _run(root, "/bin/bash", "-ec", """
source /opt/ros/humble/setup.bash
source ./ros/install/local_setup.bash
exec ./venv/bin/python -B -s -c "$1" "$2"
""", "native-preflight", _CHECK, require_regular_file(config))


def verify_native_release(prefix: Path, key: str, sha: str) -> dict:
    """Verify an offline candidate without consulting its original checkout."""
    if not re.fullmatch("[0-9a-f]{64}", key) or not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("invalid native key or commit")
    _, owner = native_installation(prefix)
    root = secure_absolute(prefix / "native/releases" / key)
    manifest = read_json_object(root / "manifest.json")
    inputs = manifest.get("inputs")
    if (not isinstance(inputs, dict) or _digest(inputs) != key
            or set(manifest) != {"inputs", "files"} or inputs.get("contract") != _CONTRACT
            or inputs.get("install_uuid") != owner.install_uuid or inputs.get("revision") != "git-" + sha
            or inputs.get("platform") != _host() or manifest["files"] != _inventory(root)):
        raise ValueError("native release identity or files changed")
    return manifest


def publish_native_candidate(
    prefix: Path, source_root: Path, sha: str, job_id: str, *, wheelhouse: Path | None = None,
) -> str:
    """Build an *already trusted* job checkout. Never run a branch's installer."""
    validate_generation(job_id)
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("native build requires a full commit")
    state, owner = native_installation(prefix)
    if source_root != secure_absolute(prefix / "maintenance/updates" / job_id / "source"):
        raise ValueError("native checkout does not belong to this job")
    from .demo_profile import require_standard_source
    require_standard_source(source_root)
    with installation_lock(prefix, state.bin_path):
        if native_installation(prefix) != (state, owner):
            raise ValueError("native installation changed before build")
        inputs = {"install_uuid": owner.install_uuid, "revision": "git-" + sha,
                  "platform": _host(), "contract": _CONTRACT, "sources": _source_inputs(source_root)}
        key = _digest(inputs)
        root = secure_absolute(prefix / "native/releases" / key)
        if root.exists():
            verify_native_release(prefix, key, sha)
            return key
        require_payload_space(root, source_root / _ROBOT, purpose="native Robot release")
        root.mkdir(mode=0o700, parents=True)
        try:
            if wheelhouse is None:
                _build(root, source_root)
            else:
                _build(root, source_root, wheelhouse)
            preflight_native_config(root, prefix / "apps/robot/config/installed.yaml")
            if _source_inputs(source_root) != inputs["sources"]:
                raise ValueError("native source changed during build")
            atomic_json(root / "manifest.json", {"inputs": inputs, "files": _inventory(root)})
        except BaseException:
            # Only this call's unpublished, exclusively created directory.
            if not (root / "manifest.json").exists():
                shutil.rmtree(root)
            raise
        return key
