"""Exercise the shell branches with local files and no compiler or daemon."""
import hashlib
import os
from pathlib import Path
import re
import subprocess

import pytest


DOCKER = Path(__file__).resolve().parents[3] / "payload/runtime/docker"


@pytest.mark.parametrize("valid", (True, False))
def test_quadrants_prebuilt_verifies_before_install(tmp_path, valid):
    stage = (DOCKER / "sim/quadrants/Dockerfile.stage").read_text()
    assert (DOCKER / "sim/Dockerfile.release").read_text().startswith(stage)
    body = stage.replace("\\\n", " ").split("\nRUN ", 1)[1]
    command = re.sub(r"^(--mount=\S+\s+)+", "", body)
    dest = tmp_path / "out/quadrants_python.cpython-310-x86_64-linux-gnu.so"
    command = command.replace("/mnt/elesim-native", ".").replace("/out", "out")
    data = b"extension fixture"
    (tmp_path / "quadrants.so").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest() if valid else "b" * 64
    result = subprocess.run(["sh", "-c", command], cwd=tmp_path,
                            env=dict(os.environ, ELESIM_QUADRANTS_SHA256=digest, COMPUTE_MODE="cuda"))
    assert (result.returncode == 0) is valid
    assert dest.exists() is valid
    if valid:
        assert dest.read_bytes() == data


@pytest.mark.parametrize("mode", ("build", "hit", "corrupt"))
def test_curobo_build_and_wheel_paths(tmp_path, mode):
    # Substitute only the container's absolute mount paths. Real sh, cp,
    # sha256sum and trap handling exercise the normal and error paths.
    script = (DOCKER / "shared/install_curobo.sh").read_text()
    script = script.replace("/opt/elesim/native", "./out").replace("/mnt/elesim-native", ".")
    script = script.replace("/tmp/elesim-curobo.", "./elesim-curobo.")
    wheel = "nvidia_curobo-0.7.8+elesim.1-cp310-cp310-linux_x86_64.whl"
    commands = {
        "uname": 'echo x86_64',
        "git": 'if [ "$1" = "-C" ]; then echo d64c4b005459db10c5dd867d8b30a87d5bda9bdb; fi',
        "python": f'''if [ "$3" = wheel ]; then printf compiled > "$7/{wheel}"; fi''',
    }
    for name, body in commands.items():
        fake = tmp_path / name
        fake.write_text(f'#!/bin/sh\necho "{name} $* $MAX_JOBS $NVCC_APPEND_FLAGS" >> calls\n{body}\n')
        fake.chmod(0o755)
    wheel_data = b"cached wheel"
    (tmp_path / "curobo.whl").write_bytes(wheel_data)
    digest = {"hit": hashlib.sha256(wheel_data).hexdigest(), "corrupt": "0" * 64, "build": ""}[mode]
    result = subprocess.run(["sh", "-c", script], cwd=tmp_path, env={
        "PATH": f"{tmp_path}:/usr/bin:/bin", "ELESIM_CUROBO_SHA256": digest,
        "ELESIM_CUROBO_JOBS": "1", "ELESIM_NVCC_THREADS": "1", "CUDA_HOME": "./cuda",
    })
    output = tmp_path / "out/curobo.whl"
    calls = (tmp_path / "calls").read_text()
    assert ("git clone" in calls) is (mode == "build")
    assert ("pip wheel" in calls) is (mode == "build")
    assert ("curobolib.geom_cu" in calls) is (mode != "corrupt")
    assert "1 --threads=1" in calls
    assert not list(tmp_path.glob("elesim-curobo.*"))
    if mode == "corrupt":
        assert result.returncode != 0 and not output.exists()
    else:
        assert result.returncode == 0
        assert output.read_bytes() == (b"compiled" if mode == "build" else wheel_data)
