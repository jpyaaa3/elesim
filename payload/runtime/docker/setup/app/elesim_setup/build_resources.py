"""Size build concurrency without changing the image's hardware compatibility."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping


_GIB = 1 << 30
_PARALLEL_BYTES = 24 * _GIB
Query = Callable[[tuple[str, ...]], str]


@dataclass(frozen=True)
class BuildResources:
    """Scheduling and host observations stay out of the image fingerprint."""

    serial_builder: bool = False
    serial_roles: bool = True
    jobs: int = 1
    nvcc_threads: int = 1
    quadrants_jobs: int = 1
    casadi_jobs: int = 1
    docker_endpoint: str = ""
    docker_memory_bytes: int = 0

    def host_facts(self) -> dict[str, str]:
        """Carry stable outer-host facts through tools without Docker or GPU access."""
        return {
            "ELESIM_HOST_DOCKER_ENDPOINT": self.docker_endpoint,
            "ELESIM_HOST_DOCKER_MEMORY_BYTES": str(self.docker_memory_bytes),
        }


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return ""


def _positive(raw: str) -> int:
    return int(raw) if re.fullmatch(r"[0-9]{1,20}", raw) else 0


def _memory(root: Path, docker_memory: int) -> int:
    # Docker Desktop's guest may be smaller than the host. In a nested
    # installer, /proc/meminfo may instead exceed the current cgroup limit.
    info = _read(root / "proc/meminfo")
    bounds = [int(v) * 1024 for v in re.findall(
        r"^Mem(?:Available|Total):\s+([0-9]+)\s+kB$", info, re.MULTILINE
    )]
    if docker_memory:
        bounds.append(docker_memory)
    base = root / "sys/fs/cgroup"
    cgroups = _read(root / "proc/self/cgroup").splitlines()
    for hierarchy, limit, usage, inactive in (
        (base, "memory.max", "memory.current", "inactive_file"),
        (base / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
    ):
        paths = {hierarchy}
        for line in cgroups:
            fields = line.split(":", 2)
            if len(fields) != 3:
                continue
            if hierarchy == base and fields[:2] != ["0", ""]:
                continue
            if hierarchy != base and "memory" not in fields[1].split(","):
                continue
            relative = Path(fields[2].lstrip("/"))
            if ".." not in relative.parts:
                paths.update(hierarchy / p for p in (relative, *relative.parents))
        for path in paths:
            raw = _read(path / limit)
            if raw == "0":
                return 0
            maximum = _positive(raw)
            if not 0 < maximum < 1 << 60:  # v1 also reports an unlimited sentinel.
                continue
            used = _positive(_read(path / usage))
            match = re.search(rf"^{inactive} ([0-9]+)$", _read(path / "memory.stat"), re.MULTILINE)
            reclaimable = min(used, int(match[1])) if match else 0
            bounds.append(max(0, maximum - used + reclaimable))
    return min(bounds, default=0)


def _query(command: tuple[str, ...]) -> str:
    return subprocess.check_output(command, timeout=4, text=True, stderr=subprocess.DEVNULL)


def detect_build_resources(
    *,
    docker_context: str = "",
    docker_endpoint: str = "",
    jetson: bool = False,
    environ: Mapping[str, str] | None = None,
    root: Path = Path("/"),
    query: Query | None = None,
) -> BuildResources:
    """Probe once per generation. Failed probes select conservative defaults."""
    env = os.environ if environ is None else environ

    def probe(*command: str) -> str:
        try:
            return (query or _query)(command).strip()
        except (OSError, subprocess.SubprocessError, UnicodeError):
            return ""

    endpoint = docker_endpoint or env.get("ELESIM_HOST_DOCKER_ENDPOINT", "")
    context = docker_context or env.get("DOCKER_CONTEXT", "")
    if not endpoint and not context:
        # Legacy unbound installations cannot attribute hardware to a daemon.
        return BuildResources()
    command = ("docker", "--context", context) if context else ("docker",)
    jetson = jetson or env.get("ELESIM_HOST_JETSON", "").lower() in {"1", "true", "yes"}
    if (env.get("DOCKER_HOST") or env.get("ELESIM_HOST_DOCKER_HOST_OVERRIDE")
            or (context and env.get("ELESIM_HOST_DOCKER_CONTEXT", context) != context)):
        return BuildResources()
    if not endpoint and "ELESIM_HOST_DOCKER_ENDPOINT" not in env:
        endpoint = probe(*command, "context", "inspect", context, "--format",
                         '{{(index .Endpoints "docker").Host}}')
    if not endpoint.startswith(("unix://", "npipe://")):
        return BuildResources()
    raw_mem = env.get("ELESIM_HOST_DOCKER_MEMORY_BYTES")
    if raw_mem is None:
        raw_mem = probe(*command, "info", "--format", "{{.MemTotal}}")
    docker_memory = _positive(raw_mem)

    # A single CUDA frontend can exceed 3 GiB. Reserve room for Torch,
    # BuildKit, other compilation stages and the host. Use coarse buckets.
    available = 0 if jetson or not docker_memory else _memory(root, docker_memory)
    return BuildResources(
        # Only a known engine capacity or platform can justify a permanent
        # BuildKit cap. Current memory pressure belongs to this build plan.
        serial_builder=jetson or 0 < docker_memory < _PARALLEL_BYTES,
        serial_roles=available < _PARALLEL_BYTES,
        jobs=2 if available >= 12 * _GIB else 1,
        nvcc_threads=2 if available >= 32 * _GIB else 1,
        quadrants_jobs=2 if available >= 12 * _GIB else 1,
        casadi_jobs=4 if available >= 12 * _GIB else 1,
        docker_endpoint=endpoint,
        docker_memory_bytes=docker_memory,
    )
