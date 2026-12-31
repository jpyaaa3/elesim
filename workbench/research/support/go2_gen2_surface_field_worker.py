"""Stage a single registered field worker alongside its original plan.

Only the public worker's workbench and payload are cloned. All seven new
inputs are prepared on private inodes, then published together by one
workbench rename. Authorization and physical execution remain separate.
"""
import fcntl
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ..analysis.go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from . import go2_gen2_surface_field_inventory as inventory
from . import go2_gen2_surface_field_registration as registration
from .go2_gen2_surface_field_source import STUDIES, worker as trial_source


_EXPERIMENTS = Path(__file__).resolve().parents[1]/"experiments"


def _registration(run, tag, batch):
    paths = (run/"registration.json", run/inventory.RECEIPT)
    require(all(p.is_file() and not p.is_symlink() for p in paths), "missing direct field registration")
    manifest, receipt = map(read, paths)
    pin, receipt_pin = map(fingerprint, paths)
    names = {b.name for b in registration.batches()}
    require(manifest["stage"] == 3 and manifest["criteria_version"] == 2
            and manifest["version"] == 15 and manifest["controller"] == tag
            and manifest["promote"] is False and manifest["seeds"] == registration.SEEDS
            and set(manifest["plans"]) == set(manifest["panels"]) == names
            and receipt == registration._worker_record(manifest, pin),
            "different field registration or controller")
    checked_path(run, f"{batch.name}/plans/public.json", manifest["plans"][batch.name])
    return dict(registration_sha256=pin, receipt_sha256=receipt_pin)


def _prepare(root, tag, run, temp):
    study = STUDIES[tag]
    source = root/study.public
    require(source.is_dir() and not source.is_symlink(), "missing direct public worker")
    for name in ("payload", "workbench"):
        require((source/name).is_dir() and not (source/name).is_symlink(), "indirect public tree")
        shutil.copytree(source/name, temp/name, copy_function=os.link, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    folder = temp/inventory.PATHS["research"]
    require(folder.resolve() == temp.resolve()/inventory.PATHS["research"], "indirect worker experiments")
    files = {name: checked_path(_EXPERIMENTS, name, pin).read_bytes()
             for name, pin in inventory.SOURCES.items()}
    files[inventory.TRIAL] = trial_source(root/study.free, tag)
    files[inventory.RECEIPT] = (run/inventory.RECEIPT).read_bytes()
    cert = root/study.certificate/inventory.RECORD
    require(cert.is_file() and not cert.is_symlink(), "missing v15 actor receipt")
    files[inventory.RECORD] = cert.read_bytes()
    for name, data in files.items():
        # Never open a cloned worker file for writing. The old trial and
        # carry files still share inodes with the physical reference.
        fresh = temp/name
        with fresh.open("xb") as stream:
            stream.write(data)
        fresh.replace(folder/name)


def stage(root, tag, run, batch) -> Path:
    """Install one worker without reading other batch plans."""
    root, run = Path(root), Path(run)
    require(tag in STUDIES and isinstance(batch, registration.Batch)
            and type(batch.index) is int and batch in registration.batches(), "unknown field worker")
    require(root.is_dir() and run.is_dir() and not root.is_symlink() and not run.is_symlink()
            and root.resolve() != run.resolve(), "invalid public or field root")
    work = run/batch.name
    require(work.is_dir() and not work.is_symlink(), "missing registered batch directory")
    # Serialize preparation without adding a lock file to the registration.
    fd = os.open(work, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        jobs = run/("jobs-"+batch.name)
        require(not jobs.exists() and not jobs.is_symlink()
                and set(work.iterdir()) == {work/"plans"}
                and (work/"plans").is_dir() and not (work/"plans").is_symlink()
                and set((work/"plans").iterdir()) == {work/"plans/public.json"},
                "field worker already staged or captured")
        pins = _registration(run, tag, batch)
        # A sibling resolves the same ../engine-input as the final worker.
        with TemporaryDirectory(dir=run, prefix="."+batch.name+"-") as staging:
            temp = Path(staging)
            _prepare(root, tag, run, temp)
            _, proof = inventory.device(root, tag, temp, **pins)
            require(inventory.GPUS[proof["gpu_uuid"]] == STUDIES[tag].gpu, "wrong specimen GPU")
            require(_registration(run, tag, batch) == pins, "registration changed during staging")
            (temp/"payload").rename(work/"payload")
            try:
                (temp/"workbench").rename(work/"workbench")
            except BaseException:
                (work/"payload").rename(temp/"payload")
                raise
        return work
    finally:
        os.close(fd)
