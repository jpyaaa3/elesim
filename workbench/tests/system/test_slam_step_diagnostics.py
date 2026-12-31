"""Synthetic clock brackets and missing Linux counters, without live probes."""
import json

import pytest

from workbench.tests.system.slam_step_diagnostics import analyze


def _sample(t, wait, faults, **fields):
    return dict(t_start=t, t_end=t+.002, runqueue_wait_ns=wait, total_numa_faults=faults,
                errors={}) | fields


def _probe(samples, **changes):
    return dict(clock="perf_counter", hz=25, status="stopped", skipped=0, truncated=False,
                samples=samples) | changes


def _step(index, t, work, **fields):
    return dict(sim_step=index, phase="on", t=t, interval=14., work=work,
                usage=dict(minor=0, kernel_ms=.1)) | fields


def test_tick_intersecting_read_uses_both_possible_windows_once():
    steps = dict(rows=[_step(3, .010, 10.), _step(4, .033, 12., go2_pympc_solve=3.),
                       _step(5, .056, 11., usage=dict(minor=629, kernel_ms=5.2))])
    observations = _probe([_sample(0., 100, 12), _sample(.040, 20100, 13),
                           _sample(.080, 50100, 13)])
    data = json.loads(json.dumps(analyze(steps, observations), allow_nan=False))
    group = data["phases"]["on"]
    assert group["late"]["ticks"] == 2 and group["on_time"]["ticks"] == 1
    assert group["late"]["numa_overlap"] == group["on_time"]["numa_overlap"] == 1
    assert group["late"]["max_window_wait_ms"] == pytest.approx(.05)
    assert group["solve"]["ticks"] == group["solve"]["work_over_10_ms"] == 1
    assert group["other"]["ticks"] == 2
    assert data["highest_kernel_ms"][0]["step"] == 5
    update, = data["changes"]
    assert update["steps"] == [3, 4] and update["delta"] == 1
    assert update["t_start"] == 0. and update["t_end"] == pytest.approx(.042)
    assert update["left_read_end"] == .002 and update["right_read_start"] == .040


def test_missing_or_reset_counters_do_not_bridge_samples_or_create_negative_wait():
    samples = [_sample(0., 0, 19), _sample(.04, 1000, None), _sample(.08, 50, 18),
               _sample(.12, 100, 14, errors={"schedstat": "PermissionError"})]
    result = analyze(dict(rows=[_step(i, t, 11.) for i, t in enumerate((.01, .05, .09))]),
                     _probe(samples))
    assert result["read_errors"] == 1
    assert result["overall"]["late"]["numa_unknown"] == 2
    assert result["overall"]["late"]["wait_observed"] == 1
    assert result["fields"]["runqueue_wait_ns"]["resets"] == 1
    assert result["fields"]["numa_pages_migrated"]["observed_pairs"] == 0
    # Aging NUMA totals are a signed change, not a cumulative fault count.
    update, = result["changes"]
    assert update["delta"] == -4 and update["steps"] == [2]


def test_coverage_requires_bracketing_samples_and_excludes_large_gaps():
    steps = dict(rows=[_step(0, 0., 5.), _step(1, .020, 5., usage=None),
                       _step(2, .065, 11.), _step(3, .120, 11.)])
    samples = [_sample(0., 0, 0), _sample(.04, 0, 0), _sample(.12, 0, 100)]
    summary = analyze(steps, _probe(samples, status="limit", skipped=1, truncated=True))
    assert summary["skipped"] == summary["gaps_over_60_ms"] == 1
    assert summary["truncated"] and not summary["changes"]
    all_ticks = summary["overall"]["all"]
    assert all_ticks["usage_ticks"] == all_ticks["numa_unknown"] == 3
    assert all_ticks["wait_observed"] == 1 and all_ticks["max_window_wait_ms"] == 0.


@pytest.mark.parametrize("status", ["proc_unavailable", "stop_timeout", "affinity_mismatch"])
def test_failed_observer_retains_work_statistics_only(status):
    data = analyze(dict(rows=[_step(4, .01, 11.)]),
                   _probe([_sample(0., 0, 0), _sample(.04, 10, 1)], status=status))
    assert not data["changes"] and data["status"] == status
    assert data["overall"]["late"]["ticks"] == data["overall"]["late"]["numa_unknown"] == 1
    assert data["overall"]["all"]["max_window_wait_ms"] is None


def test_incomplete_trial_and_invalid_clocks():
    steps = dict(rows=[_step(5, .01, 11., interval=None)])
    samples = [_sample(0., 0, 1), _sample(.04, 100, 2)]
    assert analyze(steps, _probe([]))["overall"]["all"]["wait_observed"] == 0
    assert analyze(steps, _probe(samples))["overall"]["all"]["numa_unknown"] == 1
    with pytest.raises(ValueError, match="perf_counter"):
        analyze(steps, _probe(samples, clock="realtime"))
    with pytest.raises(ValueError, match="ordered"):
        analyze(steps, _probe(samples[::-1]))
    with pytest.raises(ValueError, match="overlapping"):
        analyze(dict(rows=[_step(1, .01, 11.), _step(2, .02, 11.)]), _probe(samples))
