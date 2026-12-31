"""Coalesce identical immutable trial inputs inside one owned Go2 study.

Pass absolute root and explicit completed directory names including "jobs-".
Use the same cumulative list on subsequent calls. A dry run creates no files.
Only the metadata and inputs involved in sharing are re-read. The original
manifest, receipt, result files, checkpoints and all study paths stay intact.
"""
from collections import defaultdict
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import uuid

from ..analysis.go2_robust_acceptance_registry import SHA256, parse, require


_ROOTS = ("go2-gen2-v2", "go2-gen2-v2-field248", "go2-gen2-v2-field320")
_INPUTS = ("engine.json", "effective.json", "parent.npz")
_LEDGER = ".go2-shared-evidence.jsonl"


@dataclass(frozen=True)
class _Input:
    path: Path
    pin: str
    info: os.stat_result

    @property
    def group(self):
        s = self.info
        return self.path.name, self.pin, s.st_size, s.st_dev, s.st_mode, s.st_uid, s.st_gid


def _owned(path, *, directory=False):
    s = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(path.resolve(strict=True) == path and kind(s.st_mode) and s.st_uid == os.getuid(),
            f"indirect or unowned evidence {path}")
    return s


def _bytes(path, pin):
    _owned(path)
    data = path.read_bytes()
    require(data and hashlib.sha256(data).hexdigest() == pin, f"changed input {path}")
    return data


def _job(root, name):
    job = root/name
    work = job/"optimized"
    trials = work/"work/trials"
    for folder in (job, work, work/"work", trials):
        _owned(folder, directory=True)
    state_file = job/"state.json"
    _owned(state_file)
    state = parse(state_file.read_bytes())
    finished = state.get("finished")
    require(state["job"] == "optimized" and type(finished) in (float, int)
            and finished >= state["started"] > 0, f"unfinished job {name}")
    pins = state["verified"]
    require(pins["job"] == "optimized", "unverified job")
    manifest = parse(_bytes(work/"manifest.json", pins["manifest"]))
    require(manifest["complete"] is True and manifest["accepted"] is True
            and manifest["benchmark"] == "optimized" and manifest["family"] == "walking"
            and manifest["scope"]["optimized"] is True
            and manifest["executor"]["gpu_uuid"] == state["gpu"], "unverified acquisition")
    artifacts = manifest["artifacts"]
    data = _bytes(trials/"receipt.json", pins["result"])
    require(artifacts["work/trials/receipt.json"] == dict(bytes=len(data), sha256=pins["result"]),
            "receipt not in manifest")
    receipt = parse(data)
    require(receipt["accepted"] is True and receipt["files"] and all(
        Path(k).name == k and SHA256.fullmatch(v)
        and artifacts["work/trials/results/"+k]["sha256"] == v
        for k, v in receipt["files"].items()), "unverified result receipt")
    for item in _INPUTS:
        record = artifacts.get("work/trials/"+item)
        path = trials/item
        if record is None:
            require(item != "engine.json" and not os.path.lexists(path), "unrecorded input")
            continue
        info = _owned(path)
        require(record["bytes"] == info.st_size, "wrong input length")
        _bytes(path, record["sha256"])
        yield _Input(path, record["sha256"], info)


def _plan(root, jobs):
    groups = defaultdict(list)
    for job in jobs:
        for item in _job(root, job):
            groups[item.group].append(item)
    for group in groups.values():
        # A pre-existing link is a safe anchor only if all names are accounted
        # for in the explicit set. Never share with a mutable external alias.
        counts = defaultdict(int)
        for item in group:
            counts[item.info.st_ino] += 1
        eligible = [x for x in group if x.info.st_nlink == counts[x.info.st_ino]]
        if not eligible:
            continue
        anchor = max(eligible, key=lambda x: x.info.st_nlink)
        for item in eligible:
            if item.info.st_nlink == 1 and item.info.st_ino != anchor.info.st_ino:
                require(_bytes(anchor.path, anchor.pin) == _bytes(item.path, item.pin),
                        "different input bytes")
                yield anchor, item


def _record(stream, root_fd, change):
    stream.write(json.dumps(change, allow_nan=False)+"\n")
    stream.flush()
    os.fsync(stream.fileno())
    os.fsync(root_fd)


def _share(root, root_fd, stream, anchor, item):
    src, dst = anchor.path, item.path
    token = uuid.uuid4().hex
    temp = root/(".go2-share-"+token)
    event = dict(id=token, source=str(src.relative_to(root)), retained=str(dst.relative_to(root)),
                 sha256=item.pin, allocated_bytes=item.info.st_blocks*512)
    _record(stream, root_fd, dict(event, action="prepare"))
    # A same-filesystem link at the root keeps the artifact inventory valid
    # throughout. Only a link created by this call can be removed on failure.
    os.link(src, temp, follow_symlinks=False)
    try:
        require(_owned(dst) == item.info and _owned(src).st_ino == anchor.info.st_ino
                and temp.samefile(src) and _bytes(temp, item.pin) == _bytes(dst, item.pin),
                "input changed during sharing")
        os.replace(temp, dst)
    finally:
        temp.unlink(missing_ok=True)
    directory = os.open(dst.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    require(dst.samefile(src) and _bytes(dst, item.pin) == _bytes(src, anchor.pin),
            "failed to preserve both inputs")
    _record(stream, root_fd, dict(event, action="shared"))


def compact(root: Path, jobs: list[str] | tuple[str, ...], *, dry_run: bool = True) -> dict:
    """Validate the entire job list before touching a duplicate, default read-only."""
    root = Path(root)
    require(root.is_absolute() and root.name in _ROOTS, "expected absolute Go2 v2 study root")
    require(type(dry_run) is bool and isinstance(jobs, (tuple, list)) and jobs
            and all(isinstance(j, str) and re.fullmatch(r"jobs-[a-zA-Z0-9][a-zA-Z0-9_.-]*", j)
                    for j in jobs) and len(set(jobs)) == len(jobs), "explicit job names required")
    _owned(root, directory=True)
    root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(root_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pairs = list(_plan(root, jobs))
        report = dict(dry_run=dry_run, jobs=len(jobs), candidates=len(pairs),
                      candidate_bytes=sum(d.info.st_blocks*512 for _, d in pairs),
                      files=0, allocated_bytes=0, ledger=None)
        if dry_run or not pairs:
            return report
        flags = os.O_APPEND | os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(_LEDGER, flags, 0o600, dir_fd=root_fd)
        with os.fdopen(fd, "a", encoding="utf-8") as stream:
            info = os.fstat(fd)
            require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1,
                    "invalid ledger")
            report["ledger"] = str(root/_LEDGER)
            for anchor, item in pairs:
                _share(root, root_fd, stream, anchor, item)
                report["files"] += 1
                report["allocated_bytes"] += item.info.st_blocks*512
        require(not list(_plan(root, jobs)), "duplicate remained after verification")
        return report
    finally:
        os.close(root_fd)
