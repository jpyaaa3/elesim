"""Exercise the 25 Hz observer without modifying real CPU placement."""
import json
from pathlib import Path
from threading import Event, current_thread, get_native_id
from types import SimpleNamespace

import pytest

from workbench.tests.system import slam_step_scheduler as probe


def test_read_known_fields_only(tmp_path, monkeypatch):
    (tmp_path/"schedstat").write_bytes(b"1234567 98000 26\n")
    (tmp_path/"sched").write_bytes(b"""unrelated name (17, #threads: 44)
se.nr_migrations                           :            4
nr_switches                                :           25
nr_voluntary_switches                      :           22
nr_involuntary_switches                    :            3
numa_pages_migrated                        :            1
numa_preferred_nid                         :           -1
total_numa_faults                          :            0
current_node=2, numa_group_id=7
numa_faults node=0 task_private=12 task_shared=7
""")
    monkeypatch.setattr(probe, "perf_counter", iter([3., 3.001]).__next__)
    assert probe._sample(tmp_path) == {
        "t_start": 3., "t_end": 3.001, "errors": {},
        "runtime_ns": 1234567, "runqueue_wait_ns": 98000, "slices": 26,
        "se.nr_migrations": 4, "nr_switches": 25, "nr_voluntary_switches": 22,
        "nr_involuntary_switches": 3, "numa_pages_migrated": 1, "numa_preferred_nid": -1,
        "total_numa_faults": 0, "numa_scan_seq": None, "current_node": 2,
    }


def test_optional_missing_invalid_and_oversized_fields(tmp_path):
    row = probe._sample(tmp_path)
    assert row["errors"] == dict(sched="FileNotFoundError", schedstat="FileNotFoundError")
    assert all(row[k] is None for k in probe._FIELDS)
    (tmp_path/"schedstat").write_text("123 ? -1")
    (tmp_path/"sched").write_bytes(b"numa_scan_seq : 9\nnr_switches : invalid\n"
                                  + b"se.nr_migrations : " + b"4"*probe._MAX_BYTES)
    row = probe._sample(tmp_path)
    assert row["errors"] == {"sched": "truncated"}
    assert row["numa_scan_seq"] == 9 and row["runtime_ns"] == 123
    assert row["runqueue_wait_ns"] is row["slices"] is row["se.nr_migrations"] is None
    assert row["nr_switches"] is None


@pytest.fixture
def placement(monkeypatch):
    calls = []

    def assign(pid, cpus):
        calls.append((get_native_id(), pid, cpus))

    monkeypatch.setattr(probe, "os", SimpleNamespace(
        getpid=lambda: 456, sched_getaffinity=lambda pid: calls[-1][2] if calls else {10},
        sched_setaffinity=assign))
    return calls


def test_observes_calling_task_from_worker_and_stops_on_error(placement, monkeypatch):
    owner = get_native_id()
    event = Event()
    tasks = []

    def sample(task):
        tasks.append((task, current_thread().daemon))
        event.set()
        return dict.fromkeys(probe._FIELDS) | {"errors": {}, "runtime_ns": 5}

    monkeypatch.setattr(probe, "_sample", sample)
    monkeypatch.setattr(probe, "_LIMIT", 1)
    with pytest.raises(RuntimeError, match="trial"):
        with probe.observe_scheduler({7, 9, 10}) as log:
            assert event.wait(1.)
            raise RuntimeError("trial")
    report = json.loads(json.dumps(log.report(), allow_nan=False))
    assert report["tid"] == owner != report["sampler_tid"]
    assert placement == [(report["sampler_tid"], 0, {7, 9})]
    assert report["worker_cores"] == [7, 9]
    assert tasks == [(Path("/proc/456/task")/str(owner), True)]
    assert log.stop.is_set() and report["clock"] == "perf_counter" and report["hz"] == 25


def test_declines_unavailable_placement_and_proc(placement, monkeypatch, tmp_path):
    with probe.observe_scheduler({10}) as log:
        pass
    assert log.report()["status"] == "no_worker_core" and not placement
    assert log.report()["missing"] == list(probe._FIELDS)
    log = probe._SchedulerLog({7})
    log.task = tmp_path
    # Mock just the worker's native id for the synchronous fixture.
    with monkeypatch.context() as local:
        local.setattr(probe, "get_native_id", lambda: log.tid+1)
        log.run()
    assert log.report()["status"] == "proc_unavailable" and len(log.samples) == 1

    def denied(pid, cpus):
        raise PermissionError()

    placement.clear()
    monkeypatch.setattr(probe.os, "sched_setaffinity", denied)
    with probe.observe_scheduler({7}) as failed:
        pass
    assert failed.report()["status"] == "PermissionError" and not failed.samples


def test_skips_late_samples_instead_of_bursting_and_bounds_storage(placement, monkeypatch):
    log = probe._SchedulerLog({7})
    waits = []
    monkeypatch.setattr(probe, "get_native_id", lambda: log.tid+1)
    monkeypatch.setattr(probe, "_LIMIT", 2)
    monkeypatch.setattr(probe, "perf_counter", iter([0., .095]).__next__)
    monkeypatch.setattr(log.stop, "wait", waits.append)
    monkeypatch.setattr(probe, "_sample", lambda task: dict.fromkeys(probe._FIELDS) | {"errors": {}})
    log.run()
    result = log.report()
    assert waits == pytest.approx([.025])
    assert result["skipped"] == 2 and len(result["samples"]) == 2
    assert result["truncated"] and result["status"] == "limit"
