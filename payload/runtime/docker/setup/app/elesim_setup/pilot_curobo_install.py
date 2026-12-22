"""Publish host-local, immutable cuRobo kernel seeds for scoped Pilot releases."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from .releases import runtime_data_digest
from .sim_quadrants_install import compute_arguments


def _receipt(prefix: Path, image_id: str, digest: str) -> Path:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid Pilot release identity")
    return prefix / "cache" / "pilot-curobo" / f"{image_id[7:]}-{digest}.json"


def _check_owner(path: Path) -> None:
    info = path.lstat()
    if path.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise ValueError(f"unsafe Pilot cache ownership or permissions: {path}")


def _checked_seed(root: Path, key: str, checksum: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("invalid cuRobo cache key")
    seed = root / key
    _check_owner(seed)
    if runtime_data_digest(seed) != checksum or (seed / "identity").read_text() != key:
        raise ValueError("cuRobo cache integrity check failed")
    if not any(path.is_file() and path.stat().st_size for path in (seed / "cache").rglob("*")):
        raise ValueError("empty cuRobo cache")
    return seed


def installed_seed(prefix: Path, image_id: str, digest: str) -> Path | None:
    receipt = _receipt(prefix, image_id, digest)
    try:
        if any(p.is_symlink() for p in (receipt, *receipt.parents)) or not receipt.is_file():
            return None
        for path in (receipt.parent.parent, receipt.parent, receipt):
            _check_owner(path)
        record = json.loads(receipt.read_text())
        return _checked_seed(receipt.parent, record["key"], record["sha256"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"[pilot] ignoring damaged cuRobo seed: {error}", file=sys.stderr)
        return None


def prepare(prefix: Path, snapshot: Path, image_id: str, service: dict) -> None:
    compute, cpu = compute_arguments(service)
    if cpu:
        return
    receipt = _receipt(prefix, image_id, runtime_data_digest(snapshot))
    root = receipt.parent
    for path in (root.parent, root):
        path.mkdir(mode=0o700, exist_ok=True)
        _check_owner(path)
    if not (snapshot / "config/pilot/config.yaml").is_file() or not (snapshot / "data").is_dir():
        raise ValueError("missing Pilot warmup inputs")
    run = [
        "docker", "run", "--rm", "--network", "none", "--pull", "never", "--read-only",
        "--tmpfs", "/tmp:rw,exec,mode=1777", "--shm-size", "2g",
        "--user", f"{os.getuid()}:{os.getgid()}", "--env", "HOME=/tmp",
        "--volume", f"{snapshot / 'config/pilot'}:/opt/elesim/config/pilot:ro",
        "--volume", f"{snapshot / 'data'}:/opt/elesim/data:ro", *compute,
    ]
    module = ["--entrypoint", "python3", image_id, "-m", "elesim_pilot.curobo_warmup"]
    key = subprocess.check_output([*run, *module, "--identity"], text=True, timeout=90).strip()
    if not key:
        return
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("invalid Pilot GPU identity")
    seed = root / key
    checksum_file = root / f"{key}.sha256"
    with tempfile.TemporaryDirectory(prefix=".pilot-", dir=root) as tmp:
        stage = Path(tmp)
        if seed.exists():
            if checksum_file.is_symlink() or not checksum_file.is_file():
                raise ValueError("missing Pilot cache checksum")
            _check_owner(checksum_file)
            checksum = checksum_file.read_text()
            _checked_seed(root, key, checksum)
            print("[elesim-update] reused Pilot cuRobo kernels", flush=True)
        else:
            output = stage / key
            output.mkdir(mode=0o700)
            subprocess.run([*run, "--volume", f"{output}:/seed:rw", *module], check=True, timeout=900)
            checksum = runtime_data_digest(output)
            _checked_seed(stage, key, checksum)
            (stage / "checksum").write_text(checksum)
            (stage / "checksum").chmod(0o600)
            (stage / "checksum").replace(checksum_file)
            output.rename(seed)
        record = stage / "receipt"
        record.write_text(json.dumps({"key": key, "sha256": checksum}))
        record.chmod(0o600)
        record.replace(receipt)


def main() -> None:
    prefix, snapshot, evidence, install_uuid, project = sys.argv[1:]
    role = json.loads(Path(evidence).read_text())["roles"]["pilot"]
    if role["install_uuid"] != install_uuid or role["project"] != project:
        raise ValueError("Pilot image ownership mismatch")
    started = time.monotonic()
    prepare(Path(prefix), Path(snapshot), role["image_id"], json.load(sys.stdin)["services"]["pilot"])
    print(f"[elesim-update] Pilot cache preparation {time.monotonic()-started:.3f}s", flush=True)


if __name__ == "__main__":
    main()
