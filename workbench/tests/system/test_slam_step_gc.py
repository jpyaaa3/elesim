"""Probe callback accounting deterministically, without triggering collections."""
import json
from threading import Thread, get_ident
from types import SimpleNamespace

import pytest

from workbench.tests.system import slam_step_gc as probe


@pytest.fixture
def callbacks(monkeypatch):
    registry = [object()]
    monkeypatch.setattr(probe, "gc", SimpleNamespace(callbacks=registry))
    return registry


def _collect(callback, generation):
    callback("start", {"generation": generation})
    callback("stop", {"generation": generation})


def test_gc_on_sim_and_other_threads_and_exception_cleanup(callbacks, monkeypatch):
    before, after = callbacks[0], object()
    monkeypatch.setattr(probe, "perf_counter", iter([11., 11.125, 12., 12.25]).__next__)
    with pytest.raises(RuntimeError, match="stop trial"):
        with probe.observe_gc(None) as log:
            callback = callbacks[-1]
            callbacks.append(after)
            _collect(callback, 0)
            worker = Thread(target=_collect, args=(callback, 2))
            worker.start()
            worker.join()
            raise RuntimeError("stop trial")
    assert callbacks == [before, after]
    report = json.loads(json.dumps(log.report()))
    assert report["clock"] == "perf_counter" and report["sim_thread_id"] == get_ident()
    assert report["dropped"] == report["incomplete"] == 0
    assert report["events"] == [
        dict(t_start=11., t_end=11.125, generation=0, duration_ms=125.,
             thread_id=get_ident(), on_sim_thread=True),
        dict(t_start=12., t_end=12.25, generation=2, duration_ms=250.,
             thread_id=worker.ident, on_sim_thread=False)]


def test_bound_and_incomplete_collection_windows(callbacks):
    with probe.observe_gc(None) as log:
        callback = callbacks[-1]
        callback("stop", {"generation": 1})
        for _ in range(2051):
            _collect(callback, 1)
        callback("start", {"generation": 2})
    result = log.report()
    assert len(result["events"]) == 2048 and result["dropped"] == 3
    assert result["incomplete"] == 2 and len(callbacks) == 1
