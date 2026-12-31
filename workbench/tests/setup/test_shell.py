from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from elesim_setup import shell
from elesim_setup.shell import (
    inspect_bash_path,
    managed_path_block,
    register_bash_path,
    unregister_bash_path,
    render_operator_wrapper,
    write_executable,
)


@pytest.mark.parametrize("action,mapped", [("up", "up"), ("down", "down"), ("logs", "logs"), ("info", "status"), ("remove", "remove")])
def test_operator_routes_system_and_preserves_arguments(tmp_path, action, mapped):
    bin_dir = tmp_path / "bin with spaces"
    write_executable(bin_dir / "elesim", render_operator_wrapper(bin_dir, scoped=True))
    write_executable(bin_dir / "elesim-instance", '#!/bin/bash\nprintf "%s\\n" "$@"\n')
    result = subprocess.run([bin_dir / "elesim", action, "alpha", "two words"], capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.splitlines() == ["alpha", mapped, "two words"]


@pytest.mark.parametrize("sidecar,status", [(False, 0), (True, 0), (True, 17)])
@pytest.mark.parametrize("scoped", [True, False])
def test_operator_update_orders_backends_and_stops_on_failure(tmp_path, sidecar, status, scoped):
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=scoped, tailscale=sidecar))
    write_executable(tmp_path / "elesim-update", '#!/bin/bash\nprintf "source-update\\n"\n')
    write_executable(tmp_path / "elesim-tailscale", f'#!/bin/bash\nprintf "tailscale-%s\\n" "$1"\nexit {status}\n')
    result = subprocess.run([tmp_path / "elesim", "update", "--installation"], capture_output=True, text=True)
    assert result.returncode == status
    assert result.stdout.splitlines() == (["tailscale-update"] if sidecar else []) + ([] if status else ["source-update"])


@pytest.fixture
def scoped_operator(tmp_path, monkeypatch):
    # Exercise the generated isolated Python invocation. Only the version
    # program and install backends are fixtures, so no real install is touched.
    site = tmp_path / "operator's setup"
    deps = tmp_path / "setup dependencies"
    deps.mkdir()
    (site / "elesim_connections").mkdir(parents=True)
    (site / "elesim_dependencies.pth").write_text(str(deps) + "\n")
    monkeypatch.setattr(shell, "__file__", str(site / "elesim_setup/shell.py"))
    (site / "elesim_connections/instance_update.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "def main():\n"
        "    assert sys.flags.isolated and sys.flags.no_site\n"
        "    if sys.argv[3] == 'track':\n"
        "        (Path(sys.argv[2]) / 'maintenance/instance-updates.enabled').touch()\n"
        "    print(json.dumps(sys.argv[1:]))\n"
    )
    prefix = tmp_path / "demo's $(touch injected)"
    (prefix / "maintenance").mkdir(parents=True)
    bin_dir = tmp_path / "separate bin"
    write_executable(bin_dir / "elesim", render_operator_wrapper(
        bin_dir, prefix=prefix, scoped=True, tailscale=True,
    ))
    write_executable(bin_dir / "elesim-update", '#!/bin/bash\necho installation\n')
    write_executable(bin_dir / "elesim-tailscale", '#!/bin/bash\necho "tailscale $1"\n')

    def run(*args):
        result = subprocess.run(
            [bin_dir / "elesim", *args], cwd=tmp_path, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stderr
        assert not (tmp_path / "injected").exists()
        return result.stdout

    return run, prefix


@pytest.mark.parametrize("policy", ["none", "marker", "versions"])
@pytest.mark.parametrize("args", [("update",), ("update", "--plan"), ("update", "--all"),
                                  ("update", "--all", "--plan"), ("_update-tracked",)])
def test_update_requires_one_system_before_any_backend(scoped_operator, tmp_path, policy, args):
    run, prefix = scoped_operator
    if policy == "marker":
        run("track", "exhibition", "--branch", "main")
    if policy == "versions":
        path = prefix / "connections/exhibition/versions.json"
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    result = subprocess.run([tmp_path / "separate bin/elesim", *args], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 64
    assert "update <system-id> [--plan]" in result.stderr
    assert not result.stdout


def test_native_update_requires_explicit_installation(tmp_path):
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=False))
    result = subprocess.run([tmp_path / "elesim", "update"], capture_output=True, text=True)
    assert result.returncode == 64 and "update --installation" in result.stderr


@pytest.mark.parametrize("arguments", [
    ("track", "exhibition", "--branch", "feature/$(touch injected);'x'", "--exclude-from-all"),
    ("update", "exhibition"), ("update", "demo"), ("update", "demo", "--plan"),
    ("overwrite", "demo", "a"), ("overwrite", "demo", "AbC123", "--plan"),
    ("rollback", "demo"), ("rollback", "demo", "--plan"), ("versions", "demo"),
])
def test_operator_version_actions_skip_install_backends(scoped_operator, arguments):
    run, prefix = scoped_operator
    assert json.loads(run(*arguments)) == ["--prefix", str(prefix), *arguments]
    assert run("update", "--installation") == "tailscale update\ninstallation\n"


@pytest.mark.parametrize("arguments", [
    ("update", "--bogus"), ("tailscale", "update"), ("up",),
    ("update", "--installation", "--plan"), ("update", "--installation", "demo"),
    ("update", "demo;touch injected"), ("update", ""), ("rollback", ""),
    ("overwrite", "../demo", "123"), ("track", "", "--branch", "main"),
])
def test_operator_rejects_invalid_update_before_mutation(tmp_path, arguments):
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=True, tailscale=True))
    for backend in ("elesim-update", "elesim-tailscale", "elesim-instance"):
        write_executable(tmp_path / backend, '#!/bin/bash\nprintf "%s\\n" "$0 $*" >> calls\n')
    result = subprocess.run([tmp_path / "elesim", *arguments], cwd=tmp_path, capture_output=True, text=True)
    calls = tmp_path / "calls"
    assert not calls.exists(), f"Invalid {arguments} invoked {calls.read_text()}"
    assert not (tmp_path / "injected").exists()
    assert result.returncode == 64, result.stderr


@pytest.mark.parametrize("args,expected", [
    ([], []),
    (["--port", "8765"], ["--port", "8765"]),
    (["test"], ["--system", "test"]),
    (["test", "--port", "8765"], ["--system", "test", "--port", "8765"]),
    (["demo_2", "--port=8765"], ["--system", "demo_2", "--port=8765"]),
    (["--system", "test"], ["--system", "test"]),
    (["--system=test"], ["--system=test"]),
])
def test_connections_positional_system(tmp_path, args, expected):
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=True))
    write_executable(tmp_path / "elesim-connections", '#!/bin/bash\nfor arg; do echo "$arg"; done\n')
    result = subprocess.run([tmp_path / "elesim", "connections", *args],
                            capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == expected


@pytest.mark.parametrize("args", [
    [""], ["../demo"], ["Demo"], ["test", "demo"], ["test", "--system", "demo"],
    ["test", "--port", "8765", "--system=demo"],
])
def test_connections_rejects_invalid_or_duplicate_system_before_launch(tmp_path, args):
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=True))
    result = subprocess.run([tmp_path / "elesim", "connections", *args],
                            capture_output=True, text=True)
    assert result.returncode == 64
    assert "connections [<system-id>] [--port <port>]" in result.stderr


def test_operator_native_info_and_remove(tmp_path):
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=False))
    write_executable(tmp_path / "elesim-status", '#!/bin/bash\nprintf "native-info\\n"\n')
    result = subprocess.run([tmp_path / "elesim", "info"], capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout == "native-info\n"
    result = subprocess.run([tmp_path / "elesim", "remove", "alpha"], capture_output=True, text=True)
    assert result.returncode == 64
    assert "elesim uninstall" in result.stderr


@pytest.mark.parametrize("arguments", [(), ("--json",)])
def test_operator_lists_instances_without_a_system_argument(tmp_path, arguments):
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=True))
    write_executable(tmp_path / "elesim-instance", '#!/bin/bash\nprintf "%s\\n" "$@"\n')
    result = subprocess.run([tmp_path / "elesim", "list", *arguments], capture_output=True, text=True)
    assert result.returncode == 0
    assert result.stdout.splitlines() == ["--list", *arguments]


def test_operator_list_rejects_missing_backend_and_native_installation(tmp_path):
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=True))
    result = subprocess.run([tmp_path / "elesim", "list"], capture_output=True, text=True)
    assert result.returncode == 78
    assert "Command unavailable" in result.stderr
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=False))
    result = subprocess.run([tmp_path / "elesim", "list"], capture_output=True, text=True)
    assert result.returncode == 64
    assert "no scoped instances" in result.stderr


def test_managed_path_block_quotes_literal_install_path() -> None:
    block = managed_path_block(Path("/home/user/Elesim Folder/bin"))

    assert "export PATH='/home/user/Elesim Folder/bin':\"$PATH\"" in block
    assert block.startswith("# >>> Elesim managed PATH >>>")
    assert block.endswith("# <<< Elesim managed PATH <<<\n")


def test_register_bash_path_is_idempotent_and_preserves_other_content(
    tmp_path: Path,
) -> None:
    bashrc = tmp_path / ".bashrc"
    bashrc.write_text("export EDITOR=vim\n", encoding="utf-8")

    first = register_bash_path(Path("/opt/elesim/bin"), bashrc=bashrc)
    second = register_bash_path(Path("/opt/elesim/bin"), bashrc=bashrc)

    content = bashrc.read_text(encoding="utf-8")
    assert first.changed is True
    assert second.changed is False
    assert content.count("# >>> Elesim managed PATH >>>") == 1
    assert content.startswith("export EDITOR=vim\n")
    assert first.backup is not None
    assert first.backup.read_text(encoding="utf-8") == "export EDITOR=vim\n"


def test_register_replaces_previous_managed_path(tmp_path: Path) -> None:
    bashrc = tmp_path / ".bashrc"
    bashrc.write_text(managed_path_block(Path("/old/bin")), encoding="utf-8")

    register_bash_path(Path("/new/bin"), bashrc=bashrc)

    content = bashrc.read_text(encoding="utf-8")
    assert "/old/bin" not in content
    assert "/new/bin" in content


def test_unregister_removes_only_exact_block_and_preserves_other_content(
    tmp_path: Path,
) -> None:
    bashrc = tmp_path / ".bashrc"
    bashrc.write_text(
        "export EDITOR=vim\n" + managed_path_block(Path("/opt/elesim/bin")),
        encoding="utf-8",
    )

    result = unregister_bash_path(Path("/opt/elesim/bin"), bashrc=bashrc)

    assert result.changed is True
    assert result.matched is True
    assert bashrc.read_text(encoding="utf-8") == "export EDITOR=vim\n"
    assert result.backup is not None


def test_unregister_preserves_foreign_or_newer_path_block(tmp_path: Path) -> None:
    bashrc = tmp_path / ".bashrc"
    original = managed_path_block(Path("/newer/bin"))
    bashrc.write_text(original, encoding="utf-8")

    assert inspect_bash_path(Path("/old/bin"), bashrc=bashrc) == "foreign"
    result = unregister_bash_path(Path("/old/bin"), bashrc=bashrc)

    assert result.changed is False
    assert result.matched is False
    assert bashrc.read_text(encoding="utf-8") == original


def test_bashrc_symlink_is_rejected_without_touching_target(tmp_path: Path) -> None:
    outside = tmp_path / "outside.bashrc"
    outside.write_text("keep-me\n", encoding="utf-8")
    linked = tmp_path / ".bashrc"
    linked.symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        register_bash_path(Path("/opt/elesim/bin"), bashrc=linked)
    with pytest.raises(ValueError, match="symlink"):
        inspect_bash_path(Path("/opt/elesim/bin"), bashrc=linked)
    with pytest.raises(ValueError, match="symlink"):
        unregister_bash_path(Path("/opt/elesim/bin"), bashrc=linked)

    assert outside.read_text(encoding="utf-8") == "keep-me\n"


def test_bashrc_symlinked_parent_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    linked_parent = tmp_path / "home"
    linked_parent.symlink_to(outside, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        register_bash_path(
            Path("/opt/elesim/bin"),
            bashrc=linked_parent / ".bashrc",
        )


@pytest.mark.parametrize("value", ["/tmp/bad\npath", "/tmp/bad\rpath"])
def test_path_registration_rejects_line_injection(value: str) -> None:
    with pytest.raises(ValueError, match="line break"):
        managed_path_block(Path(value))


def test_role_router_preserves_system_and_rejects_legacy_install(tmp_path):
    write_executable(tmp_path / "elesim-instance", '#!/bin/bash\nprintf "%s\\n" "$@"\n')
    args = [tmp_path / "elesim", "role", "alpha", "pilot", "logs"]
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=True))
    assert subprocess.check_output(args, text=True).splitlines() == ["alpha", "role", "pilot", "logs"]
    assert subprocess.run([*args, "beta"]).returncode == 64
    write_executable(tmp_path / "elesim", render_operator_wrapper(tmp_path, scoped=False))
    assert subprocess.run(args).returncode == 64


def test_saved_policy_does_not_expand_installation_scope(scoped_operator):
    run, prefix = scoped_operator
    policy = prefix / "connections/demo/versions.json"
    policy.parent.mkdir(parents=True)
    policy.write_text("{}")
    assert run("update", "--installation") == "tailscale update\ninstallation\n"
    for args in (("freeze", "demo"), ("remove", "demo", "--all-hosts"),
                 ("create", "main", "--from", "demo", "--branch", "main", "--without-robot")):
        assert json.loads(run(*args)) == ["--prefix", str(prefix), *args]


def test_versioned_lifecycle_is_distributed_and_requires_explicit_removal(scoped_operator):
    run, prefix = scoped_operator
    policy = prefix / "connections/main/versions.json"
    policy.parent.mkdir(parents=True)
    policy.write_text("{}")
    for verb, action in (("up", "up"), ("down", "down"), ("info", "status")):
        assert json.loads(run(verb, "main")) == ["--prefix", str(prefix), action, "main"]
    result = subprocess.run([prefix.parent / "separate bin/elesim", "remove", "main"],
                            capture_output=True, text=True)
    assert result.returncode == 64 and "--all-hosts" in result.stderr
