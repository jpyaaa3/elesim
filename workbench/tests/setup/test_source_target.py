from __future__ import annotations

import io
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest

from elesim_setup import source_target as target


def test_four_role_contract_checks_ipc_before_loading_candidate(tmp_path):
    root = Path(__file__).resolve().parents[3]
    target.validate_runtime_contract(root, ("ui", "pilot", "sim", "robot"))
    for name in ("runtime/common/elesim_interfaces", "runtime/common/protocol/elesim_protocol/messages.py",
                 "runtime/native/robot/app/elesim_robot/config.py", "config/robot/default.yaml"):
        src = root / "payload" / name
        dst = tmp_path / "payload" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, dst)
    ipc = tmp_path / "payload/runtime/native/robot/app/elesim_robot/go2/unitree_ipc_protocol.py"
    ipc.parent.mkdir()
    ipc.write_text('PROTOCOL_VERSION = 1\nraise RuntimeError("do not import")\n')
    with pytest.raises(ValueError, match="unitree_ipc_protocol.py PROTOCOL_VERSION"):
        target.validate_runtime_contract(tmp_path, ("robot",))


def git(path, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.org",
         "-c", "commit.gpgSign=false", "-c", "core.hooksPath=/dev/null", *args],
        cwd=path, text=True,
    ).strip()


@pytest.fixture
def repository(tmp_path):
    repo = tmp_path / "test remote"
    repo.mkdir()
    git(repo, "init", "-q", "--initial-branch=main")
    (repo / "script").write_text("one")
    (repo / "script").chmod(0o755)
    git(repo, "add", "script")
    git(repo, "commit", "-qm", "first")
    git(repo, "tag", "tag-only")
    return repo


def test_branch_is_exact_and_checkout_is_immutable(repository, tmp_path):
    git(repository, "branch", "feature/new-ik")
    git(repository, "branch", "other/refs/heads/main")
    current = git(repository, "rev-parse", "HEAD")
    assert target.resolve_branch(repository, "feature/new-ik") == current
    assert target.resolve_branch(repository, "main") == current
    for missing in ("tag-only", "new-ik", "typo"):
        with pytest.raises(ValueError, match="branch"):
            target.resolve_branch(repository, missing)
    (repository / "script").write_text("two")
    git(repository, "commit", "-qam", "second")
    assert target.resolve_branch(repository, "main") == git(repository, "rev-parse", "HEAD") != current
    assert target.is_descendant(repository, current, git(repository, "rev-parse", "HEAD"))
    assert not target.is_descendant(repository, git(repository, "rev-parse", "HEAD"), current)
    destination = tmp_path / "work" / "source"
    target.checkout_source(repository, current, destination)
    assert (destination / "script").read_text() == "one"
    assert (destination / "script").stat().st_mode & 0o111
    assert not (destination / ".git").exists()
    with pytest.raises(ValueError, match="destination"):
        target.checkout_source(repository, current, destination)
    assert git(repository, "status", "--porcelain") == ""


def test_reachable_commits_and_ambiguous_hash(repository, tmp_path, monkeypatch):
    first = git(repository, "rev-parse", "HEAD")
    assert target.resolve_commit(repository, first[:1].upper()) == first
    git(repository, "switch", "-qc", "experiment")
    commits = [first]
    for index in range(17):
        git(repository, "commit", "-q", "--allow-empty", "-m", f"experiment {index}")
        commits.append(git(repository, "rev-parse", "HEAD"))
    git(repository, "switch", "-q", "main")
    monkeypatch.setenv("GIT_DIR", str(repository / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))
    assert target.resolve_commit(repository, commits[3][:12]) == commits[3]
    assert target.resolve_commit(repository, commits[8]) == commits[8]
    ambiguous = next(c[0] for c in commits if sum(x.startswith(c[0]) for x in commits) > 1)
    with pytest.raises(ValueError, match="ambiguous") as error:
        target.resolve_commit(repository, ambiguous)
    assert next(c for c in commits if c.startswith(ambiguous)) in str(error.value)
    with pytest.raises(ValueError, match="not reachable"):
        target.resolve_commit(repository, "0" * 40)
    assert git(repository, "branch", "--show-current") == "main"


@pytest.mark.parametrize("branch", [
    "-u", "refs/tags/demo", "../demo", "a..b", "x@{0}", "a^", ".git/config",
    "bad/.name", "foo.lock/bar", "bad//name", "a\tb", "feature/*", "main:tag", "HEAD", "",
])
def test_invalid_branch(branch):
    with pytest.raises(ValueError):
        target.validate_branch(branch)


@pytest.mark.parametrize("prefix", ["", "--help", "git-abcd", "aa\n", "f"*41])
def test_invalid_commit(prefix):
    with pytest.raises(ValueError, match="hexadecimal"):
        target.resolve_commit("owner/repo", prefix)


@pytest.mark.parametrize("repository", ["../x", "file:///x", "evil.com:src", "/tmp/src",
                                        "https://user:pass@github.com/org/repo", "x/y?query=1"])
def test_unsafe_repository(repository):
    with pytest.raises(ValueError, match="repository"):
        target.resolve_branch(repository, "main")


@pytest.mark.parametrize("member", ["../outside", "root/../outside", "/escape", "root/.git/config", "root/link"])
def test_unsafe_source_archive(tmp_path, member):
    archive = tmp_path / "source.tar"
    sha = "1" * 40
    with tarfile.open(archive, "w", pax_headers={"comment": sha}) as bundle:
        item = tarfile.TarInfo(member)
        if member.endswith("link"):
            item.type = tarfile.SYMTYPE
            item.linkname = "outside"
        bundle.addfile(item)
    with pytest.raises(ValueError, match="unsafe"):
        target._extract(archive, tmp_path, sha)


def test_github_archive_sha_mismatch_and_atomic_destination(tmp_path, monkeypatch):
    sha = "a" * 40
    endpoint = f"https://codeload.github.com/owner/repo/tar.gz/{sha}"
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz", pax_headers={"comment": "b" * 40}) as bundle:
        bundle.addfile(tarfile.TarInfo("source/payload.py"))
    data.seek(0)
    data.geturl = lambda: endpoint

    def download(url, timeout):
        assert url == endpoint
        return data

    monkeypatch.setattr(target, "urlopen", download)
    destination = tmp_path / "source"
    destination.mkdir()
    with pytest.raises(ValueError, match="does not match"):
        target.checkout_source("owner/repo", sha, destination)
    assert list(tmp_path.iterdir()) == [destination]
    assert not list(destination.iterdir())
    alias = tmp_path / "alias"
    alias.symlink_to(destination)
    with pytest.raises(ValueError, match="destination"):
        target.checkout_source("owner/repo", sha, alias)


def test_deleted_and_unavailable_repository(repository):
    git(repository, "branch", "demo")
    assert target.resolve_branch(repository, "demo")
    git(repository, "branch", "-D", "demo")
    with pytest.raises(ValueError, match="branch"):
        target.resolve_branch(repository, "demo")
    with pytest.raises(ValueError, match="git ls-remote"):
        target.resolve_branch(repository.parent, "main")
