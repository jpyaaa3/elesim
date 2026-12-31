"""Resolve an operator's Git selection once and stage only that immutable revision."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen
from xml.etree import ElementTree


_SHA = re.compile(r"[0-9a-f]{40}")
# The v6 wire layout is shared with the installed manager's role permissions.
# A new layout needs an explicit protocol compatibility decision.
# Protocol 6 permits the optional sensor.lidar.v1 message (docs/dds_contracts.md).
_ROSIDL_V6 = {
    "89a668081033c5a744e10814ed982fbae9111bd681c4e1428ac3eca0acdeb0df",
    "36bcf6a18589393b10867376b1a2a6df214cdd237a35eeeba97d877db6336627",
}
_REPOSITORY = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9-]*/[a-zA-Z0-9_][a-zA-Z0-9_.-]*")


def validate_runtime_contract(source: Path, roles: tuple[str, ...]) -> None:
    """Check declarations before building. Never import an application from a candidate."""
    import yaml

    payload = source / "payload"
    runtime = payload / "runtime"
    common = runtime / "common"

    def require_constant(path, name, expected):
        nodes = ast.parse(path.read_bytes()).body
        values = [item.value.value for item in nodes if isinstance(item, ast.Assign)
                  and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name)
                  and item.targets[0].id == name and isinstance(item.value, ast.Constant)]
        if len(values) != 1 or type(values[0]) is not int or values[0] != expected:
            raise ValueError(f"unsupported {path.name} {name}; expected {expected}")

    require_constant(common / "protocol/elesim_protocol/messages.py", "PROTOCOL_VERSION", 6)
    interfaces = common / "elesim_interfaces"
    package = ElementTree.parse(interfaces / "package.xml")
    if package.findtext("name") != "elesim_interfaces" or package.findtext("version") != "0.3.0":
        raise ValueError("unsupported ROSIDL package")
    layouts = {}
    for kind in ("msg", "srv", "action"):
        for path in (interfaces / kind).glob("*." + kind):
            lines = (line.partition("#")[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
            layouts[path.relative_to(interfaces).as_posix()] = [line for line in lines if line]
    wire = json.dumps(layouts, sort_keys=True, separators=(",", ":")).encode()
    cmake = (interfaces / "CMakeLists.txt").read_text(encoding="utf-8")
    if (hashlib.sha256(wire).hexdigest() not in _ROSIDL_V6
            or not layouts.keys() <= set(re.findall(r'"((?:msg|srv|action)/[^"]+)"', cmake))):
        raise ValueError("unsupported ROSIDL layout for protocol v6")

    configs = {"ui": ("default.yaml", 2), "pilot": ("runtime.yaml", 3),
               "sim": ("runtime.yaml", 2), "robot": ("default.yaml", 5)}
    for role in roles:
        filename, schema = configs[role]
        try:
            config = yaml.safe_load((payload / "config" / role / filename).read_bytes())
        except yaml.YAMLError:
            raise ValueError(f"invalid candidate {role} configuration") from None
        if (not isinstance(config, dict) or type(config.get("schema_version")) is not int
                or config["schema_version"] != schema or not isinstance(config.get("rgbd"), dict)
                or config["rgbd"].get("schema_version") != 1):
            raise ValueError(f"unsupported candidate {role} configuration schema")
    if "robot" in roles:
        robot = runtime / "native/robot/app/elesim_robot"
        require_constant(robot / "config.py", "SCHEMA_VERSION", 5)
        require_constant(robot / "go2/unitree_ipc_protocol.py", "PROTOCOL_VERSION", 2)


def validate_branch(branch: str) -> str:
    """Accept a branch name, never a revision expression or another ref namespace."""
    if (
        not isinstance(branch, str)
        or not branch
        or branch in {"@", "HEAD"}
        or branch.startswith(("-", "refs/"))
        or branch.endswith(".")
        or any(not part or part.startswith(".") or part.endswith(".lock") for part in branch.split("/"))
        or ".." in branch
        or "@{" in branch
        or any(not c.isprintable() or c.isspace() or c in "~^:?*[\\" for c in branch)
    ):
        raise ValueError("expected a Git branch name such as main or feature/new-ik")
    return branch


def _repository(repository: str | Path) -> str:
    # Only trusted Python callers can supply a Path for a local test repository.
    # Strings from topology, CLI or GUI must never select a filesystem transport.
    if isinstance(repository, Path):
        return repository.resolve(strict=True).as_uri()
    if isinstance(repository, str):
        slug = repository.removeprefix("https://github.com/").removesuffix(".git")
        if _REPOSITORY.fullmatch(slug):
            return f"https://github.com/{slug}.git"
    raise ValueError("expected a GitHub repository in owner/name form")


def _git(root: Path, *args: str, local: bool) -> str:
    # Don't inherit GIT_DIR, alternates, replace refs, askpass or URL rewrites
    # from a developer checkout or run hooks from an installed template.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_NOSYSTEM="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_ALLOW_PROTOCOL="file" if local else "https",
        GIT_CEILING_DIRECTORIES=str(root.parent),
        LC_ALL="C",
    )
    try:
        result = subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", *args], cwd=root, env=env,
            stdin=subprocess.DEVNULL, capture_output=True, timeout=180, check=False,
        )
    except FileNotFoundError as exc:
        raise ValueError("source selection requires Git on the operator host") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"source lookup timed out during git {args[0]}") from exc
    if result.returncode:
        raise ValueError(f"git {args[0]} failed; check repository access and Git support")
    return result.stdout.decode("utf-8", errors="replace")


def resolve_branch(repository: str | Path, branch: str) -> str:
    """Resolve the exact advertised head, ignoring suffix matches and tags."""
    ref = "refs/heads/" + validate_branch(branch)
    url = _repository(repository)
    with tempfile.TemporaryDirectory(prefix="elesim-ref-") as tmp:
        output = _git(Path(tmp), "ls-remote", "--heads", url, ref, local=isinstance(repository, Path))
    matches = [sha for line in output.splitlines() for sha, _, name in [line.partition("\t")] if name == ref]
    if len(matches) != 1 or not _SHA.fullmatch(matches[0]):
        raise ValueError(f"missing or invalid branch: {ref}")
    return matches[0]


def is_descendant(repository: str | Path, previous: str, target: str) -> bool:
    """Check ancestry of the resolved SHA without resolving a moving branch again."""
    if not _SHA.fullmatch(previous) or not _SHA.fullmatch(target):
        raise ValueError("two complete commit IDs are required")
    if previous == target:
        return True
    local = isinstance(repository, Path)
    with tempfile.TemporaryDirectory(prefix="elesim-history-") as tmp:
        root = Path(tmp)
        _git(root, "init", "--bare", "--template=", local=local)
        _git(root, "fetch", "--quiet", "--no-tags", "--no-recurse-submodules",
             "--filter=tree:0", _repository(repository), target, local=local)
        return previous in _git(root, "rev-list", target, local=local).splitlines()


def resolve_commit(repository: str | Path, prefix: str) -> str:
    """Resolve any-length unique prefix among commits reachable from remote heads/tags."""
    if not isinstance(prefix, str) or not re.fullmatch("[0-9A-Fa-f]{1,40}", prefix):
        raise ValueError("expected a commit prefix of 1 to 40 hexadecimal digits")
    prefix = prefix.lower()
    url = _repository(repository)
    local = isinstance(repository, Path)
    # ls-remote lists tips only. An isolated treeless fetch indexes history
    # without downloading model blobs or modifying any persistent repository.
    with tempfile.TemporaryDirectory(prefix="elesim-commits-") as tmp:
        root = Path(tmp)
        _git(root, "init", "--bare", "--template=", local=local)
        _git(
            root, "fetch", "--quiet", "--no-tags", "--no-recurse-submodules", "--filter=tree:0",
            url, "+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*", local=local,
        )
        commits = _git(root, "rev-list", "--all", local=local)
    matches = [sha for sha in commits.splitlines() if sha.startswith(prefix) and _SHA.fullmatch(sha)]
    if not matches:
        raise ValueError(f"commit {prefix} is not reachable from the repository heads or tags")
    if len(matches) > 1:
        raise ValueError(
            f"ambiguous commit {prefix} ({len(matches)} candidates); supply more digits: "
            + ", ".join(matches[:10])
        )
    return matches[0]


def _extract(archive: Path, root: Path, sha: str) -> None:
    """Read the git archive's revision and copy plain files without restoring tar metadata."""
    with tarfile.open(archive, "r:*") as stream:
        if stream.pax_headers.get("comment") != sha:
            raise ValueError("source archive does not match the selected commit")
        top = None
        for entry in stream:
            path = PurePosixPath(entry.name)
            if (
                not path.parts or path.is_absolute() or ".." in path.parts
                or ".git" in path.parts or "\\" in entry.name
                or (top is not None and top != path.parts[0])
                or not (entry.isdir() or entry.isfile())
                or (entry.isfile() and len(path.parts) < 2)
            ):
                raise ValueError(f"unsafe source archive member: {entry.name!r}")
            top = path.parts[0]
            if entry.isdir():
                continue
            target = root.joinpath(*path.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            source = stream.extractfile(entry)
            if source is None:
                raise ValueError("missing source archive member")
            with source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
            # Preserve the bootstrap's build fingerprints and permit non-root
            # runtime users to read copied files. The staging root is private.
            target.chmod(entry.mode & 0o777)
        if not any(root.iterdir()):
            raise ValueError("empty source archive")


def checkout_source(repository: str | Path, sha: str, destination: Path) -> None:
    """Stage one immutable source tree. Never invoke the selected tree's installer."""
    if not isinstance(sha, str) or not _SHA.fullmatch(sha):
        raise ValueError("a full lowercase commit SHA is required for source checkout")
    url = _repository(repository)
    destination = Path(destination).absolute()
    if destination.resolve() != destination or destination.is_symlink() or (
        destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
    ):
        raise ValueError("source destination must be an unused staging directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".source-", dir=destination.parent) as tmp:
        root = Path(tmp)
        archive = root / "source.tar"
        if isinstance(repository, Path):
            _git(
                root, "-C", str(repository.resolve()), "archive", "--format=tar", "--prefix=source/",
                f"--output={archive}", sha, local=True,
            )
        else:
            slug = url.removeprefix("https://github.com/").removesuffix(".git")
            endpoint = f"https://codeload.github.com/{slug}/tar.gz/{sha}"
            with urlopen(endpoint, timeout=120) as response, archive.open("xb") as output:
                if response.geturl() != endpoint:
                    raise ValueError("unexpected source download redirect")
                shutil.copyfileobj(response, output)
        tree = root / "tree"
        tree.mkdir(mode=0o700)
        try:
            _extract(archive, tree, sha)
        except (tarfile.TarError, EOFError, FileExistsError, NotADirectoryError) as exc:
            raise ValueError("invalid source archive") from exc
        tree.replace(destination)
