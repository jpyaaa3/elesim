from __future__ import annotations

import fcntl
import os
import subprocess
from pathlib import Path
from selectors import EVENT_READ, DefaultSelector

import pytest

from elesim_setup.operation_lock import render_lock_preamble


def _wrapper(tmp_path: Path) -> Path:
    maintenance = tmp_path / "maintenance"
    package = maintenance / "elesim_setup"
    package.mkdir(parents=True)
    source = Path(__file__).parents[3] / "payload/runtime/docker/setup/app/elesim_setup/operation_lock.py"
    (package / "__init__.py").write_text("\n", encoding="utf-8")
    (package / "operation_lock.py").write_bytes(source.read_bytes())
    lock = tmp_path / "instances/.locks/install.lock"
    script = "\n".join(
        (
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            *render_lock_preamble(lock_path=lock, maintenance_root=maintenance),
            'printf "start-%s\\n" "$1"',
            'if [[ "$1" == a ]]; then read -r -t 10 release; fi',
            'printf "end-%s\\n" "$1"',
            "",
        )
    )
    path = tmp_path / "wrapper"
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_scoped_wrapper_serializes_contenders(tmp_path: Path):
    wrapper = _wrapper(tmp_path)
    lock = tmp_path / "instances/.locks/install.lock"
    with subprocess.Popen(
        [str(wrapper), "a"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as first:
        with DefaultSelector() as selector:
            selector.register(first.stdout, EVENT_READ)
            assert selector.select(timeout=5), "Wrapper a did not enter the locked operation"
        assert first.stdout.readline().strip() == "start-a"
        # A separate open must conflict even after the helper has exec'd the wrapper.
        with lock.open() as contender, pytest.raises(BlockingIOError):
            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with subprocess.Popen([str(wrapper), "b"], stdout=subprocess.PIPE, text=True) as second:
            first_output, _ = first.communicate("release\n", timeout=5)
            second_output, _ = second.communicate(timeout=5)
    assert first.returncode == second.returncode == 0
    assert first_output.splitlines() == ["end-a"]
    assert second_output.splitlines() == ["start-b", "end-b"]


@pytest.mark.parametrize("kind", ["symlink", "fifo"])
def test_lock_rejects_non_regular_or_link(tmp_path: Path, kind: str):
    wrapper = _wrapper(tmp_path)
    lock = tmp_path / "instances/.locks/install.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    if kind == "symlink":
        target = tmp_path / "elsewhere"
        target.write_text("x", encoding="utf-8")
        lock.symlink_to(target)
    else:
        os.mkfifo(lock)
    result = subprocess.run([str(wrapper), "x"], capture_output=True, text=True)
    assert result.returncode == 73
    assert "operation lock" in result.stderr.lower() or "regular" in result.stderr.lower()
