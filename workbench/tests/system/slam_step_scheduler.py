"""Opt-in Linux scheduler observations for one Sim physics thread.

Counters are snapshots bracketed on the steps.json clock. The two procfs
reads are not atomic. A 40 ms window can include multiple physics ticks.
Kernels with scheduler statistics disabled can expose zero wait throughout.
NUMA fault counters can age or reset, unlike cumulative minor page faults.
"""
from contextlib import contextmanager
import os
from pathlib import Path
from threading import Event, Thread, get_native_id
from time import perf_counter


_HZ = 25
_LIMIT = 8192
_MAX_BYTES = 16384
_TIMES = ("runtime_ns", "runqueue_wait_ns", "slices")
_COUNTERS = ("se.nr_migrations", "nr_switches", "nr_voluntary_switches",
             "nr_involuntary_switches", "numa_pages_migrated", "numa_preferred_nid",
             "total_numa_faults", "numa_scan_seq", "current_node")
_FIELDS = _TIMES + _COUNTERS


def _number(token):
    if len(token) <= 20 and token.isascii() and token.removeprefix("-").isdecimal():
        return int(token)
    return None


def _read(path, errors):
    try:
        with path.open("rb") as f:
            data = f.read(_MAX_BYTES + 1)
    except OSError as exc:
        errors[path.name] = type(exc).__name__
        return ""
    if len(data) > _MAX_BYTES:
        errors[path.name] = "truncated"
        data = data[:_MAX_BYTES].rpartition(b"\n")[0]
    return data.decode("ascii", errors="replace")


def _sample(task):
    start = perf_counter()
    errors = {}
    times = _read(task/"schedstat", errors).split()
    sched = _read(task/"sched", errors)
    end = perf_counter()
    row = dict.fromkeys(_FIELDS)
    if len(times) == 3:
        for name, token in zip(_TIMES, times):
            value = _number(token)
            if value is not None and value >= 0:
                row[name] = value
    for line in sched.splitlines():
        if line.startswith("current_node="):
            row["current_node"] = _number(line.split(",", 1)[0].split("=", 1)[1])
        else:
            key, sep, value = line.partition(":")
            if sep and key.strip() in _COUNTERS:
                row[key.strip()] = _number(value.strip())
    return dict(t_start=start, t_end=end, errors=errors, **row)


class _SchedulerLog:
    def __init__(self, worker_cores):
        self.pid = os.getpid()
        self.tid = get_native_id()
        self.task = Path("/proc")/str(self.pid)/"task"/str(self.tid)
        self.workers = frozenset(worker_cores)
        self.sampler_tid = None
        self.cores = []
        self.samples = []
        self.skipped = 0
        self.status = "starting"
        self.stop = Event()
        self.timed_out = False

    def run(self):
        self.sampler_tid = get_native_id()
        try:
            # The caller can already be pinned to the physics core. Only
            # this new thread may switch to the trial's preselected workers.
            inherited = os.sched_getaffinity(0)
            selected = self.workers - inherited if len(inherited) == 1 else self.workers & inherited
            if not selected or self.sampler_tid == self.tid:
                self.status = "no_worker_core"
                return
            os.sched_setaffinity(0, selected)
            self.cores = sorted(os.sched_getaffinity(0))
            if not self.cores or not set(self.cores) <= selected:
                self.status = "affinity_mismatch"
                return
            self.status = "running"
            deadline = perf_counter()
            while not self.stop.is_set():
                row = _sample(self.task)
                if self.stop.is_set():
                    break
                self.samples.append(row)
                if len(self.samples) >= _LIMIT:
                    self.status = "limit"
                    return
                if len(row["errors"]) == 2 and all(row[k] is None for k in _FIELDS):
                    self.status = "proc_unavailable"
                    return
                deadline += 1. / _HZ
                now = perf_counter()
                if deadline < now:
                    skipped = 1 + int((now-deadline)*_HZ)
                    self.skipped += skipped
                    deadline += skipped / _HZ
                self.stop.wait(deadline-now)
            self.status = "stopped"
        except (OSError, AttributeError, OverflowError, ValueError, TypeError) as exc:
            self.status = type(exc).__name__

    def report(self):
        samples = self.samples.copy()
        missing = [k for k in _FIELDS if not any(s[k] is not None for s in samples)]
        return dict(clock="perf_counter", hz=_HZ, pid=self.pid, tid=self.tid,
                    sampler_tid=self.sampler_tid, worker_cores=self.cores,
                    status="stop_timeout" if self.timed_out else self.status,
                    samples=samples, missing=missing, skipped=self.skipped,
                    truncated=len(samples) >= _LIMIT)


@contextmanager
def observe_scheduler(worker_cores):
    """Pass the worker CPU set chosen before narrowing the physics thread."""
    log = _SchedulerLog(worker_cores)
    worker = Thread(target=log.run, name="slam-step-scheduler", daemon=True)
    worker.start()
    try:
        yield log
    finally:
        log.stop.set()
        worker.join(.5)
        log.timed_out = worker.is_alive()
