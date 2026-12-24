"""A content-addressed copy of validated role wheels, assets and operator commands."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

from .site import ROLES


def digest(path):
    value = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def inventory(root, *, exclude=()):
    result = {}
    for p in sorted(root.rglob("*")):
        name = p.relative_to(root).as_posix()
        if name in exclude:
            continue
        if p.is_symlink():
            raise ValueError(f"Unowned link in release: {name}")
        if p.is_file():
            result[name] = digest(p)
        elif not p.is_dir():
            raise ValueError(f"Unsupported entry in release: {name}")
    return result


def identity(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_package(root):
    if root.is_symlink() or (root / "manifest.json").is_symlink():
        raise ValueError("Expected a regular demo release")
    record = json.loads((root / "manifest.json").read_bytes())
    if (record.get("format") != 1 or not record.get("files")
            or record["files"] != inventory(root, exclude=("manifest.json",))):
        raise ValueError("Demo release files missing, unexpected or changed")
    return identity(record)[:20]


def copy_item(src, dst):
    if src.is_symlink():
        raise ValueError(f"Refusing linked release input {src}")
    if src.is_dir():
        shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def verify_wheel(project, folder, wheel):
    """Do not label yesterday's release as the current demo revision."""
    required = {p.relative_to(project).as_posix() for p in (project/folder).rglob("*.py")}
    if folder == "elesim_sim":
        required.add(folder + "/demo_d100.f32")
    with ZipFile(wheel) as package:
        names = package.namelist()
        if not required or not required.issubset(names) or len(names) != len(set(names)):
            raise ValueError(f"Incomplete or duplicate wheel entries in {wheel.name}")
        for name in names:
            if not name.startswith(folder + "/"):
                if not name.startswith(folder + "-") or ".dist-info/" not in name:
                    raise ValueError(f"Unexpected wheel entry {name}")
                continue
            source = project/name
            if (".." in Path(name).parts or source.resolve() != source.absolute()
                    or not source.is_file() or source.read_bytes() != package.read(name)):
                raise ValueError(f"Wheel and source differ at {name}")


def verify_role(repo, releases, role):
    project = repo/"payload/runtime"/("native" if role == "robot" else "docker")/role/"app"
    wheels = releases/role/"wheels"
    if len(list(wheels.glob("*.whl"))) != 2:
        raise ValueError(f"{role}: expected verified app and protocol wheels")
    for name, root in [(role, project), ("protocol", repo/"payload/runtime/common/protocol")]:
        folder = "elesim_" + name
        candidates = list(wheels.glob(folder + "-*.whl"))
        if len(candidates) != 1:
            raise ValueError(f"Missing {name} wheel in {role}")
        verify_wheel(root, folder, candidates[0])


def pack(repo, releases, out):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if subprocess.check_output(["git", "branch", "--show-current"], cwd=repo, text=True).strip() != "demo":
        raise ValueError("Package the demo branch")
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo))
    for role in ROLES:
        verify_role(repo, releases, role)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ("demo", "demo.example.yaml", "installer/__init__.py", "installer/demo", "README.md",
                 "docs/demo-deployment.md"):
        copy_item(repo/name, out/name)
    for role in ROLES:
        src, dst = releases/role, out/"roles"/role
        if role != "pilot":
            copy_item(src, dst)
            continue
        # No scan, perception weights, generic diameter catalogue or learned Wrap.
        for name in ("wheels", "interfaces", "WHEELS.env", "config/config.yaml", "config/imu_models",
                     "config/runtime.yaml", "config/world.yaml", "data/models/arm",
                     "data/models/planning/zed-mini", "data/policies/hug-d100", "data/calibration"):
            copy_item(src/name, dst/name)
    hashes = {digest(next((out/"roles"/r/"wheels").glob("elesim_protocol-*.whl"))) for r in ROLES}
    if len(hashes) != 1:
        raise ValueError("Different protocol wheels between roles")
    info = dict(format=1, revision=revision, dirty=dirty, files=inventory(out))
    (out/"manifest.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    return check_package(out)
