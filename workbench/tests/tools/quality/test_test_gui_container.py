from __future__ import annotations

from collections import Counter
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[4]


def test_test_gui_uses_the_same_catalog_and_current_install_wrapper(tmp_path) -> None:
    from workbench.tools.quality.selections import SELECTIONS, selection_checks
    from workbench.tools.quality.test_gui import TestGui
    from workbench.tools.quality.check import select_checks
    required = next(s for s in SELECTIONS if s.key == "required")
    assert selection_checks("required") == select_checks(group="required", names=())
    assert len({s.key for s in SELECTIONS}) == len(SELECTIONS)
    assert "안정" not in {s.label for s in SELECTIONS}
    local = TestGui()._command_for(required)
    assert local[1:] == ["-m", "workbench.tools.quality.check", "--selection", "required"]
    wrapper = tmp_path / "bin/elesim-dev"
    wrapper.parent.mkdir()
    wrapper.touch()
    command = TestGui(runner="dev", dev_wrapper=str(wrapper))._command_for(required)
    assert command == [str(wrapper), "python3", *local[1:]]


def test_workflow_selections_keep_role_boundaries_and_complete_path_coverage():
    from workbench.tools.quality.selections import SELECTIONS, selection_checks
    for selection in SELECTIONS:
        checks = selection_checks(selection.key)
        assert checks
        if selection.key.startswith("workflow-"):
            assert Counter(p for c in checks for p in c.paths) == Counter(selection.paths), selection.key
            for check in checks:
                assert all(p.startswith(f"workbench/tests/apps/{check.name}/") for p in check.paths), check


def test_pick_phase_buttons_cover_the_full_pick_selection_once():
    from workbench.tools.quality.selections import WORKFLOWS
    full, *phases = WORKFLOWS[:7]
    assert Counter(p for phase in phases for p in phase.paths) == Counter(full.paths)


def test_gui_copy_summary_only_reports_the_current_run(monkeypatch):
    from workbench.tools.quality import test_gui
    gui = test_gui.TestGui()
    gui._append_log("FAILED previous")
    def fail(*args, **kwargs):
        raise OSError("wrapper unavailable")
    monkeypatch.setattr(test_gui.subprocess, "Popen", fail)
    gui._run_group(test_gui.TEST_GROUPS[0])
    gui._thread.join(timeout=5)
    gui._drain_queue()
    summary = gui._error_summary_text()
    assert gui.exit_code == -1
    assert "previous" not in summary
    assert "--selection required" in summary and "wrapper unavailable" in summary
    gui._append_log("Failed checks: topology")
    assert "Failed checks: topology" in gui._error_summary_text()


def test_developer_tooling_has_no_standalone_compose_project() -> None:
    retired_project = "elesim-runtime" + "-dev"
    implementation_roots = (
        ROOT / "installer",
        ROOT / "payload/runtime/docker",
        ROOT / "workbench/tools",
    )

    offenders = []
    for root in implementation_roots:
        for path in root.rglob("*"):
            if path.suffix not in {".py", ".sh", ".json", ".yaml", ".yml", ".md"}:
                continue
            if retired_project in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(ROOT)))

    assert offenders == []


@pytest.fixture
def dev_env(tmp_path):
    """Run the real shell in a tiny workspace with inert ROS, pip and release tools."""
    def write(name, content="", executable=False):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        if executable:
            path.chmod(0o755)
        return path

    for project in ("common/protocol", "docker/pilot/app", "docker/ui/app", "docker/sim/app",
                    "native/robot/app", "docker/setup/app"):
        write(f"payload/runtime/{project}/pyproject.toml")
    write("model/pyproject.toml")
    for name in ("package.xml", "CMakeLists.txt", "msg/A.msg", "srv/B.srv", "action/C.action"):
        write("payload/runtime/common/elesim_interfaces/" + name)
    for name in ("sim/requirements.lock", "shared/Dockerfile.app"):
        write("payload/runtime/docker/" + name)
    for name in ("runtime_parity", "build", "verify"):
        write(f"workbench/tools/release/{name}.py")
    write("ros.bash")
    write(".elesim/ros_overlay/install/setup.bash")
    write("bin/colcon", '#!/bin/bash\necho colcon >> "$HOME/calls"\n', True)
    write(".elesim/venv/bin/python", '#!/bin/bash\necho pip >> "$HOME/calls"\n', True)
    write(".elesim/venv/bin/python3", """#!/bin/bash
echo "${1##*/} ${2:-}" >> "$HOME/calls"
if [[ "${1##*/}" == "$FAIL" ]]; then exit 23; fi
""", True)
    source = (ROOT / "payload/runtime/docker/dev/dev-env.sh").read_text()
    script = write("dev-env.sh", source.replace("/usr/local/bin/elesim-dev-env", '"$HOME/dev-env.sh"')
                   .replace("/opt/ros/humble/setup.bash", '"$HOME/ros.bash"')
                   .replace("/tmp/elesim-", '"$HOME"/elesim-'))
    calls = write("calls")

    def run(*args, fail=""):
        calls.write_text("")
        result = subprocess.run(["bash", script, *args], cwd=tmp_path, capture_output=True,
                                text=True, timeout=10,
                                env={"HOME": str(tmp_path), "PATH": f"{tmp_path}/bin:/usr/bin:/bin", "FAIL": fail})
        log = calls.read_text().splitlines()
        assert result.returncode == (23 if fail else 0), (args, log, result.stderr)
        return [line.rstrip() for line in log]

    assert run("true") == ["colcon", "pip"]
    assert run("true") == []
    return run


def test_developer_environment_fingerprints_interfaces_and_project_metadata(dev_env, tmp_path):
    fingerprint = tmp_path / ".elesim/dev-env.fingerprint"
    for relative in ("common/elesim_interfaces/msg/A.msg", "common/elesim_interfaces/srv/B.srv",
                     "common/elesim_interfaces/action/C.action", "docker/pilot/app/pyproject.toml",
                     "docker/sim/requirements.lock", "docker/shared/Dockerfile.app"):
        previous = fingerprint.read_text()
        (tmp_path / "payload/runtime" / relative).write_text("changed")
        assert dev_env("true") == ["colcon", "pip"], relative
        assert fingerprint.read_text() != previous, relative
        assert dev_env("true") == [], relative


@pytest.mark.parametrize("fail", ["runtime_parity.py", "build.py", ""])
def test_developer_runtime_parity_runs_isolated_release_gate(dev_env, tmp_path, fail):
    commands = ["runtime_parity.py", "build.py", f"verify.py {tmp_path}/dist/releases"]
    expected = commands[:commands.index(fail)+1] if fail else commands
    assert dev_env("--runtime-parity", fail=fail) == expected


def test_runtime_parity_checks_versions_only_for_selected_roles(tmp_path, monkeypatch):
    from workbench.tools.release import runtime_parity
    (tmp_path / "requirements.lock").write_text("pytest==0.0.0\n")
    monkeypatch.setitem(runtime_parity.ROLE_ROOTS, "pilot", tmp_path)
    monkeypatch.setenv("ELESIM_GO2_MPC_ENABLED", "1")
    monkeypatch.setenv("ELESIM_RUNTIME_ROLES", "pilot")
    error, = runtime_parity.check()
    assert "pilot: pytest has" in error and "requires ==0.0.0" in error
    (tmp_path / "requirements.lock").write_text("pytest>=1\n")
    assert runtime_parity.check() == ()
