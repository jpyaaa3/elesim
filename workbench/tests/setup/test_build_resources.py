"""Build resource policy is independent of application GPU assignments."""

import os
from pathlib import Path
import subprocess

import pytest

from elesim_setup.build_resources import BuildResources, detect_build_resources


_GIB = 1 << 30
_LOCAL = "unix:///var/run/docker.sock"


def _host(*, gib=8):
    return {
        "ELESIM_HOST_DOCKER_ENDPOINT": _LOCAL,
        "ELESIM_HOST_DOCKER_MEMORY_BYTES": str(gib * _GIB),
    }


def _unexpected(command):
    pytest.fail(f"unwanted command: {command}")


def _detect(root, env, **kwargs):
    return detect_build_resources(root=root, environ=env, query=_unexpected, **kwargs)


def _put(root, path, content):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(str(content))


def test_small_engine_serializes_each_level_and_forwards_facts(tmp_path):
    result = _detect(tmp_path, _host())
    assert result.serial_roles and result.serial_builder
    assert result.jobs == result.nvcc_threads == result.quadrants_jobs == result.casadi_jobs == 1
    assert result.host_facts() == _host()
    assert _detect(tmp_path, result.host_facts()) == result


@pytest.mark.parametrize("caps", ["", "8.6", "8.9", "12.0\n8.6\n8.6,7.5", "11.5", "8.6\nN/A"])
def test_gpu_inventory_and_runtime_selection_do_not_propagate_to_builds(tmp_path, caps):
    env = dict(_host(), CUDA_VISIBLE_DEVICES="0", ELESIM_WARMUP_GPU="2",
               ELESIM_HOST_GPU_CAPS=caps, ELESIM_HOST_GPU_LIST="GPU 0: A (UUID: GPU-A)")
    result = _detect(tmp_path, env)
    assert result == _detect(tmp_path, _host())
    assert result.host_facts() == _host()


def test_unbound_installation_never_probes_an_ambient_daemon(tmp_path):
    assert _detect(tmp_path, {}) == BuildResources()


@pytest.mark.parametrize("endpoint", ["", "tcp://gpu:2376", "ssh://builder"])
def test_nonlocal_or_unknown_docker_never_uses_laptop_facts(tmp_path, endpoint):
    assert _detect(tmp_path, dict(_host(), ELESIM_HOST_DOCKER_ENDPOINT=endpoint)) == BuildResources()
    assert _detect(tmp_path, dict(_host(), DOCKER_HOST="ssh://builder")) == BuildResources()
    env = dict(_host(), ELESIM_HOST_DOCKER_CONTEXT="other")
    assert _detect(tmp_path, env, docker_context="default") == BuildResources()


def test_jetson_retains_conservative_scheduling(tmp_path):
    env = _host(gib=64)
    orin = _detect(tmp_path, env, jetson=True)
    assert orin.serial_roles and orin.serial_builder and orin.jobs == orin.nvcc_threads == 1
    assert _detect(tmp_path, dict(env, ELESIM_HOST_JETSON="1")) == orin


def test_local_probe_uses_pinned_context_and_ignores_wsl_gpu(tmp_path):
    wsl = "usr/lib/wsl/lib/nvidia-smi"
    _put(tmp_path, wsl, "")
    calls = []

    def probe(cmd):
        calls.append(cmd)
        if cmd[:3] == ("docker", "--context", "desktop-linux"):
            if cmd[3:5] == ("context", "inspect"):
                assert cmd[5] == "desktop-linux"
                return _LOCAL
            assert cmd[3:] == ("info", "--format", "{{.MemTotal}}")
            return str(16 * _GIB)
        pytest.fail(f"Unexpected hardware probe: {cmd}")

    result = detect_build_resources(root=tmp_path, environ={}, query=probe, docker_context="desktop-linux")
    assert result.serial_roles and result.jobs == 2 and result.nvcc_threads == 1
    assert len(calls) == 2


def test_probe_timeout_uses_serial_plan_without_permanent_cap(tmp_path):
    _put(tmp_path, "proc/meminfo", "MemAvailable: 32000000 kB\n")
    def timeout(cmd):
        raise subprocess.TimeoutExpired(cmd, 4)
    result = detect_build_resources(root=tmp_path, environ={}, query=timeout, docker_endpoint=_LOCAL)
    assert result == BuildResources(docker_endpoint=_LOCAL)
    assert result.serial_roles and not result.serial_builder


def test_memory_budget_uses_current_headroom_and_docker_limit(tmp_path):
    _put(tmp_path, "proc/meminfo", "MemTotal: 67108864 kB\nMemAvailable: 46700000 kB\n")
    big = _detect(tmp_path, _host(gib=64))
    assert not big.serial_roles and big.jobs == 2 and big.nvcc_threads == 2
    assert big.quadrants_jobs == 2 and big.casadi_jobs == 4
    assert _detect(tmp_path, _host(gib=8)).jobs == 1
    _put(tmp_path, "proc/meminfo", "MemTotal: 67108864 kB\nMemAvailable: 7290000 kB\n")
    busy = _detect(tmp_path, _host(gib=64))
    assert busy.jobs == 1 and busy.serial_roles
    assert not busy.serial_builder and not big.serial_builder


def test_local_cgroup_and_parent_limits_including_reclaimable_files(tmp_path):
    _put(tmp_path, "proc/self/cgroup", "0::/user.slice/test.service\n")
    _put(tmp_path, "sys/fs/cgroup/memory.max", "max")
    parent = tmp_path / "sys/fs/cgroup/user.slice"
    _put(parent, "memory.max", 16 * _GIB)
    _put(parent, "memory.current", 10 * _GIB)
    assert _detect(tmp_path, _host(gib=64)).jobs == 1
    _put(parent, "memory.stat", f"inactive_file {8 * _GIB}\n")
    assert _detect(tmp_path, _host(gib=64)).jobs == 2
    _put(parent, "test.service/memory.max", 5 * _GIB)
    assert _detect(tmp_path, _host(gib=64)).jobs == 1


def test_legacy_cgroup_limit(tmp_path):
    _put(tmp_path, "proc/self/cgroup", "3:cpu,cpuacct:/\n4:memory:/tasks\n")
    _put(tmp_path, "sys/fs/cgroup/memory/memory.limit_in_bytes", 2**63 - 4096)
    _put(tmp_path, "sys/fs/cgroup/memory/tasks/memory.limit_in_bytes", 7 * _GIB)
    assert _detect(tmp_path, _host(gib=64)).jobs == 1


@pytest.mark.parametrize("status", [0, 1])
def test_bootstrap_forwards_complete_host_facts_only(tmp_path, status):
    installer = Path(__file__).resolve().parents[3] / "installer/install.sh"
    commands = {
        "timeout": """echo "$*" >> "$HOME/probes"
shift 3
exec "$@"
""",
        "docker": """case "$*" in
  'context show') echo default ;;
  'context inspect '*) echo unix:///var/run/docker.sock ;;
  'info --format {{.Name}}|{{.ID}}|{{.MemTotal}}')
    if [ ! -e "$HOME/first" ]; then touch "$HOME/first"; echo partial; exit 124; fi
    echo 'laptop|test-id|8589934592' ;;
  *'python:3.10-slim'*) printf '%s\\n' "$@" > "$HOME/args" ;;
esac""",
        "curl": """while [ "$1" != -o ]; do shift; done
echo ok > "$2"
echo 200""",
        "nvidia-smi": f"""case "$1" in
  -L) echo "GPU 0: device (UUID: GPU-local)"; exit {status} ;;
esac""",
    }
    for name, command in commands.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + command + "\n")
        path.chmod(0o755)
    subprocess.run(
        ["bash", str(installer), "status"], cwd=tmp_path, check=True, timeout=10,
        env={"HOME": str(tmp_path), "PATH": f"{tmp_path}:{os.environ['PATH']}",
             "ELESIM_NO_OPEN": "1", "ELESIM_HOST_GPU_CAPS": "spoof"},
    )
    args = (tmp_path / "args").read_text().splitlines()
    expected = "GPU 0: device (UUID: GPU-local)" if status == 0 else ""
    assert f"ELESIM_HOST_GPU_LIST={expected}" in args
    assert not any(arg.startswith("ELESIM_HOST_GPU_CAPS=") for arg in args)
    assert "ELESIM_HOST_DOCKER_MEMORY_BYTES=8589934592" in args
    assert "ELESIM_HOST_DOCKER_ENDPOINT=unix:///var/run/docker.sock" in args
    probes = (tmp_path / "probes").read_text().splitlines()
    assert "ELESIM_HOST_DOCKER_ENGINE_ID=test-id" in args
    assert probes.count("-k 2 15 docker info --format {{.Name}}|{{.ID}}|{{.MemTotal}}") == 2
    assert [cmd for cmd in probes if "nvidia-smi" in cmd] == [f"-k 2 5 {tmp_path}/nvidia-smi -L"]
    assert all("python:3.10-slim" not in cmd for cmd in probes)


def test_daemon_timeout_never_prompts_for_sudo(tmp_path):
    installer = Path(__file__).resolve().parents[3] / "installer/install.sh"
    for name, script in (("docker", "exit 124"), ("sudo", 'touch "$HOME/elevated"; exit 1')):
        cmd = tmp_path / name
        cmd.write_text(f"#!/bin/sh\n{script}\n")
        cmd.chmod(0o755)
    result = subprocess.run(
        ["bash", str(installer), "status"], cwd=tmp_path, timeout=10,
        env={"HOME": str(tmp_path), "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        text=True, capture_output=True,
    )
    assert result.returncode == 2 and "did not respond" in result.stderr
    assert not (tmp_path / "elevated").exists()


def test_docker_permission_fallback_keeps_the_terminal(tmp_path):
    installer = Path(__file__).resolve().parents[3] / "installer/install.sh"
    scripts = {
        "docker": "exit 1",
        "sudo": "exit 1",
        "timeout": 'echo "$*" >> "$HOME/probes"; exit 1',
    }
    for name, script in scripts.items():
        cmd = tmp_path / name
        cmd.write_text(f"#!/bin/sh\n{script}\n")
        cmd.chmod(0o755)
    result = subprocess.run(
        ["bash", str(installer), "status"], cwd=tmp_path, timeout=10,
        env={"HOME": str(tmp_path), "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        text=True, capture_output=True,
    )
    assert result.returncode == 2 and "Docker daemon" in result.stderr
    assert (tmp_path / "probes").read_text().splitlines() == [
        "-k 2 15 docker info --format {{.Name}}|{{.ID}}|{{.MemTotal}}",
        "--foreground -k 2 60 sudo docker info --format {{.Name}}|{{.ID}}|{{.MemTotal}}",
    ]
