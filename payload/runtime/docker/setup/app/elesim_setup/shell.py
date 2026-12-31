"""Conservative shell integration owned by the setup wizard."""

from __future__ import annotations

import os
import shlex
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


_START = "# >>> Elesim managed PATH >>>"
_END = "# <<< Elesim managed PATH <<<"


@dataclass(frozen=True)
class PathRegistration:
    changed: bool
    bashrc: Path
    backup: Path | None


@dataclass(frozen=True)
class PathUnregistration:
    """Result of conservatively removing one exact EleSim PATH block."""

    changed: bool
    matched: bool
    bashrc: Path
    backup: Path | None


def managed_path_block(bin_dir: Path) -> str:
    value_path = _lexical_path(bin_dir.expanduser())
    _reject_symlink_path(value_path, label="PATH directory")
    value = str(value_path)
    if "\n" in value or "\r" in value:
        raise ValueError("PATH directory cannot contain a line break")
    return (
        f"{_START}\n"
        f"export PATH={shlex.quote(value)}:\"$PATH\"\n"
        f"{_END}\n"
    )


def register_bash_path(
    bin_dir: Path,
    *,
    bashrc: Path | None = None,
) -> PathRegistration:
    destination = _bashrc_destination(bashrc)
    block = managed_path_block(bin_dir)
    original = destination.read_text(encoding="utf-8") if destination.exists() else ""
    updated = _replace_block(original, block)
    if updated == original:
        return PathRegistration(False, destination, None)

    destination.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if destination.exists():
        backup = destination.with_name(f"{destination.name}.elesim.bak")
        if not backup.exists():
            shutil.copy2(destination, backup)
    _atomic_write(destination, updated)
    return PathRegistration(True, destination, backup)


def inspect_bash_path(
    bin_dir: Path,
    *,
    bashrc: Path | None = None,
) -> str:
    """Return ``exact``, ``absent`` or ``foreign`` for the managed block.

    An uninstall must never remove a block registered by a newer/different
    installation.  The complete block, including the resolved bin directory,
    therefore has to match byte-for-byte.
    """

    destination = _bashrc_destination(bashrc)
    if not destination.exists():
        return "absent"
    content = destination.read_text(encoding="utf-8")
    spans = _managed_spans(content)
    if not spans:
        return "absent"
    if len(spans) != 1:
        return "foreign"
    start, end = spans[0]
    return "exact" if content[start:end] == managed_path_block(bin_dir) else "foreign"


def unregister_bash_path(
    bin_dir: Path,
    *,
    bashrc: Path | None = None,
) -> PathUnregistration:
    """Remove only the exact block produced for ``bin_dir``.

    Missing or modified blocks are deliberately preserved.  Callers can use
    ``matched`` to distinguish an absent/foreign block from a successful
    removal without guessing from file contents.
    """

    destination = _bashrc_destination(bashrc)
    if not destination.exists():
        return PathUnregistration(False, False, destination, None)
    original = destination.read_text(encoding="utf-8")
    spans = _managed_spans(original)
    if len(spans) != 1:
        return PathUnregistration(False, False, destination, None)
    start, end = spans[0]
    if original[start:end] != managed_path_block(bin_dir):
        return PathUnregistration(False, False, destination, None)
    updated = original[:start] + original[end:]
    backup = destination.with_name(f"{destination.name}.elesim-uninstall.bak")
    if not backup.exists():
        shutil.copy2(destination, backup)
    _atomic_write(destination, updated)
    return PathUnregistration(True, True, destination, backup)


def _replace_block(content: str, block: str) -> str:
    start = content.find(_START)
    end = content.find(_END, start + len(_START)) if start >= 0 else -1
    if start >= 0 and end >= 0:
        end += len(_END)
        if end < len(content) and content[end] == "\n":
            end += 1
        return content[:start] + block + content[end:]
    prefix = content
    if prefix and not prefix.endswith("\n"):
        prefix += "\n"
    if prefix and not prefix.endswith("\n\n"):
        prefix += "\n"
    return prefix + block


def _managed_spans(content: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    offset = 0
    while True:
        start = content.find(_START, offset)
        if start < 0:
            return spans
        end = content.find(_END, start + len(_START))
        if end < 0:
            # A malformed/partial block is foreign and must be preserved.
            return [*spans, (start, len(content))]
        end += len(_END)
        if end < len(content) and content[end] == "\n":
            end += 1
        spans.append((start, end))
        offset = end


def _atomic_write(path: Path, content: str) -> None:
    _reject_symlink_path(path, label="shell file")
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        handle.write(content)
        temporary = Path(handle.name)
    temporary.chmod(mode)
    os.replace(temporary, path)


def write_executable(path: Path, content: str) -> None:
    """Atomically install one executable text file."""

    path = _lexical_path(path)
    _reject_symlink_path(path, label="executable")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.chmod(0o755)
    temporary.replace(path)


def _version_interpreter() -> str:
    # Docker bootstrap venv symlinks may point to container-only /usr/local/bin/python.
    # Pick the exact app and dependency sites at install time, never scan the cache.
    site = Path(__file__).resolve().parent.parent
    dependencies = site / "elesim_dependencies.pth"
    if not dependencies.is_file():
        return f"{shlex.quote(sys.executable)} -I -B -m elesim_connections.instance_update"
    deps = Path(dependencies.read_text(encoding="utf-8").strip())
    if not deps.is_absolute() or not deps.is_dir():
        raise ValueError("invalid setup dependency location")
    entry = (
        "import sys,os; "
        f"sites={[str(site), str(deps)]!r}; "
        "all(os.path.isdir(p) for p in sites) or sys.exit('Setup environment missing; refresh installation'); "
        "sys.path[:0]=sites; "
        "from elesim_connections.instance_update import main; sys.exit(main())"
    )
    return f"/usr/bin/python3 -I -B -S -c {shlex.quote(entry)}"


def render_operator_wrapper(
    bin_dir: Path, *, scoped: bool, tailscale: bool = False, prefix: Path | None = None,
) -> str:
    """Render the public command router; installed backends own all operations."""
    # Use the setup interpreter pinned by the installer. Never import a candidate's
    # manager code via the caller's cwd or an attached developer checkout.
    root = shlex.quote(str(prefix or bin_dir.parent))
    version_entry = f"{_version_interpreter()} --prefix {root}"
    connection_args = " [<system-id>] [--port <port>]" if scoped else ""
    versions = (
        '  create|freeze|track|overwrite|versions|rollback|recover-update|discard-update)\n'
        '    [[ ${1:-} == -h || ${1:-} == --help || ${1:-} =~ ^[a-z][a-z0-9_]{0,62}$ ]] || usage_error\n'
        f'    exec {version_entry} "$action" "$@" ;;\n'
        if scoped else ""
    )
    update = (
        '    if [[ ${1:-} =~ ^[a-z][a-z0-9_]{0,62}$ ]]; then\n'
        f'      exec {version_entry} update "$@"\n'
        '    fi\n'
        '    if [[ ${1:-} != --installation ]]; then\n'
        "      printf '%s\\n' 'Specify one system-id to update an instance.' >&2\n"
        '      usage_error\n'
        '    fi\n'
        if scoped else ""
    )
    lifecycle = (
        '    (( $# >= 1 )) || usage_error\n'
        '    if [[ $action == up || $action == down || $action == status ]]; then\n'
        '      [[ $1 =~ ^[a-z][a-z0-9_]{0,62}$ ]] || usage_error\n'
        f'      if [[ -f {root}/connections/"$1"/versions.json ]]; then\n'
        f'        exec {version_entry} "$action" "$@"\n'
        '      fi\n'
        '    fi\n'
        '    if [[ $action == remove && ${2:-} == --all-hosts ]]; then\n'
        f'      exec {version_entry} remove "$@"\n'
        '    fi\n'
        f'    if [[ $action == remove && -e {root}/connections/"$1"/versions.json ]]; then\n'
        "      printf '%s\\n' 'Versioned workspace. Use elesim remove <system> --all-hosts.' >&2; exit 64\n"
        '    fi\n'
        '    system_id=$1; shift\n'
        '    exec "$bin_dir/elesim-instance" "$system_id" "$action" "$@"\n'
        if scoped else
        '    if [[ $action == remove ]]; then\n'
        "      printf '%s\\n' 'This installation has no scoped instances; use elesim uninstall to remove the installation.' >&2\n"
        '      exit 64\n'
        '    fi\n'
        '    exec "$bin_dir/elesim-$action" "$@"\n'
    )
    return (
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        f'bin_dir={shlex.quote(str(bin_dir))}\n'
        'usage() {\n'
        "  printf '%s\\n' 'Usage:'\n"
        + ("  printf '%s\\n' '  elesim {up|down|logs|info|remove} <system> [options]'\n" if scoped else
           "  printf '%s\\n' '  elesim {up|down|logs|info} [options]'\n")
        + ("  printf '%s\\n' '  elesim list [--json]' '  elesim create <system> --from <source> (--branch <branch> | --commit <commit>) [--without-robot]' '  elesim freeze <system>' '  elesim remove <system> --all-hosts' '  elesim track <system> --branch <branch> [--exclude-from-all]' '  elesim update <system-id> [--plan]' '  elesim overwrite <system> <commit> [--plan]' '  elesim {versions|rollback|recover-update|discard-update} <system>' '  elesim role <system> <pilot|sim|ui> <logs|restart|recover>'\n" if scoped else "")
        + f"  printf '%s\\n' '  elesim connections{connection_args} [options]' '  elesim uninstall [options]' '  elesim update --installation' '  elesim tailscale {{login|status}} [options]'\n"
        '}\n'
        'usage_error() { usage >&2; exit 64; }\n'
        'require_backend() {\n'
        '  if [[ ! -x "$bin_dir/$1" ]]; then\n'
        "    printf 'Command unavailable in this installation: %s\\n' \"$1\" >&2\n"
        '    exit 78\n'
        '  fi\n'
        '}\n'
        'action=${1:-help}\n'
        '(( $# == 0 )) || shift\n'
        'case $action in\n'
        '  help|-h|--help) usage ;;\n'
        '  list)\n'
        + ('    require_backend elesim-instance\n'
           '    exec "$bin_dir/elesim-instance" --list "$@" ;;\n' if scoped else
           "    printf '%s\\n' 'This installation has no scoped instances.' >&2; exit 64 ;;\n")
        + f'  _version-host) exec {version_entry} "$action" "$@" ;;\n'
        + versions
        + ('  role)\n'
           '    (( $# == 3 )) || usage_error\n'
           '    [[ $1 =~ ^[a-z][a-z0-9_]{0,62}$ ]] || usage_error\n'
           '    require_backend elesim-instance\n'
           '    exec "$bin_dir/elesim-instance" "$1" role "$2" "$3" ;;\n' if scoped else "")
        + '  up|down|logs|info|remove)\n'
        '    [[ $action != info ]] || action=status\n'
        + lifecycle
        + '    ;;\n'
        '  connections|uninstall)\n'
        + ('    if [[ $action == connections && $# -gt 0 && $1 != -* ]]; then\n'
           '      [[ $1 =~ ^[a-z][a-z0-9_]{0,62}$ ]] || usage_error\n'
           '      (( $# == 1 )) || [[ $2 == -* ]] || usage_error\n'
           '      for arg in "${@:2}"; do\n'
           '        case $arg in --system|--system=*) usage_error ;; esac\n'
           '      done\n'
           '      set -- --system "$@"\n'
           '    fi\n' if scoped else "")
        + '    require_backend "elesim-$action"\n'
        '    exec "$bin_dir/elesim-$action" "$@" ;;\n'
        '  update)\n'
        + update
        + '    [[ $# == 1 && ${1:-} == --installation ]] || usage_error\n'
        '    require_backend elesim-update\n'
        + ('    require_backend elesim-tailscale\n    "$bin_dir/elesim-tailscale" update\n' if tailscale else '')
        + '    exec "$bin_dir/elesim-update" ;;\n'
        '  tailscale)\n'
        '    case ${1:-} in\n'
        '      login|status) ;;\n'
        "      update) printf '%s\\n' 'Use elesim update --installation to update Tailscale and EleSim together.' >&2; exit 64 ;;\n"
        '      *) usage_error ;;\n'
        '    esac\n'
        '    require_backend elesim-tailscale\n'
        '    exec "$bin_dir/elesim-tailscale" "$@" ;;\n'
        '  *) usage_error ;;\n'
        'esac\n'
    )


def operator_home() -> Path:
    """Resolve the operator HOME mount without accepting relative paths."""

    configured = os.environ.get("ELESIM_OPERATOR_HOME", "").strip()
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            raise ValueError("ELESIM_OPERATOR_HOME must be an absolute path")
        path = _lexical_path(path)
        _reject_symlink_path(path, label="operator HOME")
        return path
    path = _lexical_path(Path.home())
    _reject_symlink_path(path, label="operator HOME")
    return path


def _bashrc_destination(bashrc: Path | None) -> Path:
    destination = Path.home() / ".bashrc" if bashrc is None else bashrc.expanduser()
    destination = _lexical_path(destination)
    _reject_symlink_path(destination, label="bashrc")
    return destination


def _lexical_path(path: Path) -> Path:
    """Make an absolute path without resolving symlink components."""

    return Path(os.path.abspath(os.fspath(path)))


def _reject_symlink_path(path: Path, *, label: str) -> None:
    """Reject final and ancestor symlinks before a host-file write/read."""

    current = _lexical_path(path)
    while True:
        if current.is_symlink():
            raise ValueError(f"{label} path contains a symlink: {current}")
        parent = current.parent
        if parent == current:
            return
        current = parent


__all__ = [
    "PathRegistration",
    "PathUnregistration",
    "inspect_bash_path",
    "managed_path_block",
    "operator_home",
    "register_bash_path",
    "unregister_bash_path",
    "write_executable",
]
