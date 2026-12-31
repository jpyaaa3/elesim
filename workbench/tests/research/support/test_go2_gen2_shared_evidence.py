"""Operate exclusively on synthetic temporary jobs."""
import fcntl
import hashlib
import json
import os

import pytest

from workbench.research.support import go2_gen2_shared_evidence as shared


def _pin(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _json(p, value):
    p.write_text(json.dumps(value))
    return _pin(p)


def _trials(root, job):
    return root/job/"optimized/work/trials"


def _job(root, job, *, train=False):
    t = _trials(root, job)
    (t/"results").mkdir(parents=True)
    (t/"engine.json").write_text('{"physics": "native"}')
    if train:
        (t/"parent.npz").write_bytes(b"unchanged ancestor")
        (t/"effective.json").write_text('{"plan": 4}')
    p = t/"results/weights.npz"
    p.write_bytes(b"unchanged ancestor")
    (t/"results/run.log").write_text("unchanged")
    receipt = _json(t/"receipt.json", dict(accepted=True, files={p.name: _pin(p)}))
    work = t.parents[1]
    artifacts = {str(f.relative_to(work)): dict(bytes=f.stat().st_size, sha256=_pin(f))
                 for f in t.rglob("*") if f.is_file()}
    m = _json(work/"manifest.json", dict(family="walking", benchmark="optimized",
              scope=dict(optimized=True), executor=dict(gpu_uuid="gpu"), complete=True,
              accepted=True, artifacts=artifacts))
    _json(root/job/"state.json", dict(gpu="gpu", job="optimized", started=1., finished=2.,
          verified=dict(job="optimized", manifest=m, result=receipt)))


@pytest.fixture
def study(tmp_path):
    root = tmp_path/"go2-gen2-v2-field248"
    for name in ("jobs-1", "jobs-2", "jobs-3"):
        _job(root, name, train=True)
    _job(root, "jobs-4")
    return root


def test_share_exact_inputs_only_and_repeat(study):
    jobs = ["jobs-1", "jobs-2", "jobs-4"]
    a, b, c, d = (_trials(study, "jobs-"+i) for i in "1234")
    before = {p: (_pin(p), p.stat().st_ino) for p in study.rglob("*") if p.is_file()}
    dry = shared.compact(study, jobs)
    assert dry["candidates"] == 4 and dry["files"] == dry["allocated_bytes"] == 0
    assert not (study/shared._LEDGER).exists()
    assert all(p.stat().st_ino == inode for p, (_, inode) in before.items())
    result = shared.compact(study, jobs, dry_run=False)
    assert result["files"] == 4 and result["allocated_bytes"] == dry["candidate_bytes"] > 0
    for name in ("engine.json", "effective.json", "parent.npz"):
        assert (a/name).samefile(b/name) and not (a/name).samefile(c/name)
    assert (d/"engine.json").samefile(a/"engine.json")
    for p, (pin, inode) in before.items():
        assert _pin(p) == pin
        if p.parent not in (b, d) or p.name not in shared._INPUTS:
            assert p.stat().st_ino == inode
    assert shared.compact(study, jobs, dry_run=False)["files"] == 0
    assert shared.compact(study, jobs+["jobs-3"], dry_run=False)["files"] == 3
    records = [json.loads(row) for row in (study/shared._LEDGER).read_text().splitlines()]
    assert [x["action"] for x in records] == ["prepare", "shared"]*7
    assert sum(x["allocated_bytes"] for x in records[:8] if x["action"] == "shared") == result["allocated_bytes"]


@pytest.mark.parametrize("bad", ["other", "..", "jobs-..", "jobs-*", "jobs-a/b", "jobs-a/../../x",
                                 "/jobs-1", None, "jobs-1"])
def test_reject_arbitrary_paths_and_duplicates(study, bad):
    with pytest.raises(ValueError):
        shared.compact(study, ["jobs-1", bad], dry_run=False)
    with pytest.raises(ValueError):
        shared.compact(study.parent, ["jobs-1"])
    assert not (study/shared._LEDGER).exists()


@pytest.mark.parametrize("name", ["state", "receipt", "manifest", "engine", "parent", "extra", "link", "dir"])
def test_late_bad_job_rejects_whole_list(study, name):
    folder = study/"jobs-3"
    trial = _trials(study, "jobs-3")
    state = folder/"state.json"
    if name == "state":
        obj = json.loads(state.read_text())
        del obj["finished"]
        _json(state, obj)
    elif name == "link":
        p = trial/"engine.json"
        p.unlink()
        p.symlink_to(_trials(study, "jobs-1")/"engine.json")
    elif name == "dir":
        other = folder.with_name("jobs-alias")
        folder.rename(other)
        folder.symlink_to(other, target_is_directory=True)
    elif name == "extra":
        (_trials(study, "jobs-4")/"parent.npz").write_bytes(b"unrecorded")
    else:
        file = {"receipt": trial/"receipt.json", "manifest": folder/"optimized/manifest.json",
                "engine": trial/"engine.json", "parent": trial/"parent.npz"}[name]
        file.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        shared.compact(study, ["jobs-1", "jobs-2", "jobs-3", "jobs-4"], dry_run=False)
    assert not (study/shared._LEDGER).exists()
    assert not (_trials(study, "jobs-1")/"engine.json").samefile(_trials(study, "jobs-2")/"engine.json")


def test_existing_links_and_mode_differences(study):
    a, b = (_trials(study, "jobs-"+i) for i in "12")
    os.link(a/"parent.npz", study/"external")
    os.link(b/"engine.json", study/"other")
    (a/"effective.json").chmod(0o600)
    (b/"effective.json").chmod(0o640)
    assert shared.compact(study, ["jobs-1", "jobs-2"], dry_run=False)["files"] == 0


def test_ledger_alias_and_concurrent_cleanup(study):
    alias = study/"outside"
    alias.write_text("never write")
    (study/shared._LEDGER).symlink_to(alias)
    with pytest.raises(OSError):
        shared.compact(study, ["jobs-1", "jobs-2"], dry_run=False)
    assert alias.read_text() == "never write"
    fd = os.open(study, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            shared.compact(study, ["jobs-1", "jobs-2"], dry_run=False)
    finally:
        os.close(fd)


def test_field320_has_an_independent_lock_and_never_adopts_sibling_aliases(study):
    root = study.with_name("go2-gen2-v2-field320")
    jobs = ["jobs-bound320tip", "jobs-bound320hug", "jobs-bound320arm"]
    for job in jobs:
        _job(root, job)
    old = _trials(study, "jobs-1")/"engine.json"
    alias, a, b = (_trials(root, job)/"engine.json" for job in jobs)
    alias.unlink()
    os.link(old, alias)
    previous = old.stat().st_ino, old.stat().st_nlink, _pin(old)
    fd = os.open(study, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert shared.compact(root, jobs)["candidates"] == 1
        assert not (root/shared._LEDGER).exists()
        assert shared.compact(root, jobs, dry_run=False)["files"] == 1
        assert a.samefile(b) and not a.samefile(alias)
        assert old.samefile(alias) and (old.stat().st_ino, old.stat().st_nlink, _pin(old)) == previous
        assert not (study/shared._LEDGER).exists()
        with pytest.raises(BlockingIOError):
            shared.compact(study, ["jobs-1", "jobs-2"])
    finally:
        os.close(fd)
    assert shared.compact(root, jobs)["candidates"] == 0
    assert shared.compact(study, ["jobs-1", "jobs-2"], dry_run=False)["files"] == 2
    assert old.samefile(alias) and (old.stat().st_ino, old.stat().st_nlink, _pin(old)) == previous


@pytest.mark.parametrize("suffix", ["320-copy", "3200", "321"])
def test_field320_is_an_exact_name_only(tmp_path, suffix):
    root = tmp_path/("go2-gen2-v2-field"+suffix)
    _job(root, "jobs-bound320tip")
    with pytest.raises(ValueError, match="study root"):
        shared.compact(root, ["jobs-bound320tip"], dry_run=False)
    assert not (root/shared._LEDGER).exists()


def test_replace_failure_preserves_both_paths(study, monkeypatch):
    a, b = (_trials(study, "jobs-"+i)/"engine.json" for i in "12")
    original = a.read_bytes()
    def interrupt(*args):
        raise OSError("simulated")
    monkeypatch.setattr(shared.os, "replace", interrupt)
    with pytest.raises(OSError, match="simulated"):
        shared.compact(study, ["jobs-1", "jobs-2"], dry_run=False)
    assert a.read_bytes() == b.read_bytes() == original
    assert not a.samefile(b)
    assert not list(study.glob(".go2-share-*"))
