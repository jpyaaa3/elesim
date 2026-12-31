"""Correlate recorded scheduler windows and 10 ms Sim work deadlines.

Run python3 -m workbench.tests.system.slam_step_diagnostics TRIAL for JSON
on stdout. No new measurements or changes to the trial are made.
"""
import argparse
from bisect import bisect_left, bisect_right
import json
import math
from pathlib import Path


_WAIT = "runqueue_wait_ns"
_NUMA = "total_numa_faults"
_WATCH = (_NUMA, "numa_pages_migrated", "numa_scan_seq", "se.nr_migrations",
          "numa_preferred_nid", "current_node")
_MONOTONE = (_WAIT, "numa_pages_migrated", "numa_scan_seq", "se.nr_migrations")


def _number(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
        raise ValueError("expected a finite nonnegative measurement")
    return x


def _value(row, key):
    source = "schedstat" if key == _WAIT else "sched"
    value = row.get(key)
    if source in row.get("errors", {}) or type(value) is not int:
        return None
    if value >= 0 or (key in ("numa_preferred_nid", "current_node") and value == -1):
        return value
    return None


def _summary(ticks):
    waits = [t["window_wait_ms"] for t in ticks if t["window_wait_ms"] is not None]
    return dict(ticks=len(ticks), work_over_10_ms=sum(t["work_ms"] > 10 for t in ticks),
                solve_ticks=sum(t["solve"] for t in ticks),
                usage_ticks=sum(t["kernel_ms"] is not None for t in ticks),
                wait_observed=len(waits), max_window_wait_ms=max(waits, default=None),
                numa_overlap=sum(t["numa_overlap"] is True for t in ticks),
                numa_unknown=sum(t["numa_overlap"] is None for t in ticks),
                max_kernel_ms=max((t["kernel_ms"] for t in ticks if t["kernel_ms"] is not None),
                                  default=None),
                max_minor=max((t["minor"] for t in ticks if t["minor"] is not None), default=None))


def _groups(ticks):
    return dict(all=_summary(ticks), late=_summary([t for t in ticks if t["work_ms"] > 10]),
                on_time=_summary([t for t in ticks if t["work_ms"] <= 10]),
                solve=_summary([t for t in ticks if t["solve"]]),
                other=_summary([t for t in ticks if not t["solve"]]))


def analyze(steps, scheduler):
    """Use full tick intervals for possible overlap, work alone for deadlines."""
    if scheduler.get("clock") != "perf_counter" or scheduler.get("hz") != 25:
        raise ValueError("expected the 25 Hz perf_counter probe")
    rows = steps["rows"]
    samples = scheduler["samples"]
    starts = [_number(r["t_start"]) for r in samples]
    ends = [_number(r["t_end"]) for r in samples]
    if (any(a > b for a, b in zip(starts, ends))
            or any(a > b for a, b in zip(ends, starts[1:]))):
        raise ValueError("scheduler timestamps must be ordered and disjoint")
    # A bounded prefix can be scored. Explicit worker failures invalidate
    # the probe. A dropped poll must not turn into one well-sampled delta.
    usable = scheduler.get("status") in ("stopped", "limit")
    gaps = [right-left > 1.5/25 for left, right in zip(starts, starts[1:])]
    fields = {}
    changes = []
    deltas = {}
    for key in (*_WATCH, _WAIT):
        values = [_value(s, key) for s in samples]
        differences = []
        resets = 0
        for i, (before, after) in enumerate(zip(values, values[1:])):
            delta = None
            if usable and not gaps[i] and before is not None and after is not None:
                if key in _MONOTONE and after < before:
                    resets += 1
                else:
                    delta = after-before
            differences.append(delta)
        fields[key] = dict(observed_pairs=sum(v is not None for v in differences),
                           changed_pairs=sum(bool(v) for v in differences), resets=resets)
        deltas[key] = differences
        if key != _WAIT:
            for i, delta in enumerate(differences):
                if delta:
                    changes.append(dict(field=key, delta=delta, t_start=starts[i], t_end=ends[i+1],
                                        left_read_end=ends[i], right_read_start=starts[i+1]))

    ticks = []
    for i, row in enumerate(rows):
        t = _number(row["t"])
        if i and (t <= ticks[-1]["t"] or row["sim_step"] <= ticks[-1]["step"]):
            raise ValueError("steps must advance")
        interval = row.get("interval")
        end = t + _number(interval)/1000 if interval is not None else None
        if i+1 < len(rows):
            following = _number(rows[i+1]["t"])
            if end is None or math.isclose(following, end, abs_tol=1e-7, rel_tol=0.):
                end = following
            elif end > following:
                raise ValueError("overlapping step intervals")
        wait = overlap = None
        if end is not None and end > t:
            # A read may have sampled counters anywhere inside its bracket.
            # Include all possibly overlapping pairs, requiring full coverage.
            a, b = bisect_right(ends, t)-1, bisect_left(starts, end)
            if 0 <= a < b < len(samples):
                waits, changes_numa = deltas[_WAIT][a:b], deltas[_NUMA][a:b]
                if None not in waits:
                    wait = sum(waits)/1e6
                if None not in changes_numa:
                    overlap = any(changes_numa)
        usage = row.get("usage") or {}
        ticks.append(dict(step=row["sim_step"], phase=row["phase"], t=t, end=end,
                          work_ms=_number(row["work"]), solve=row.get("go2_pympc_solve", 0) > 0,
                          minor=usage.get("minor"), kernel_ms=usage.get("kernel_ms"),
                          numa_overlap=overlap, window_wait_ms=wait))

    changes.sort(key=lambda c: c["t_start"])
    times = [t["t"] for t in ticks]
    for c in changes:
        lo = max(0, bisect_right(times, c["t_start"])-1)
        hi = bisect_left(times, c["t_end"])
        hits = [t for t in ticks[lo:hi] if t["end"] is not None and t["end"] > c["t_start"]]
        c.update(steps=[t["step"] for t in hits], **_summary(hits))
    largest = sorted((t for t in ticks if t["kernel_ms"] is not None),
                     key=lambda t: t["kernel_ms"], reverse=True)[:10]
    return dict(scope="Possible overlap only. Tick intervals include pacing. Deadline uses work > 10 ms.",
                uncertainty="Wait sums cover whole adjacent sample windows and can overlap across ticks. "
                            "Zero wait may mean unavailable accounting. NUMA totals may age or reset.",
                status=scheduler.get("status"), samples=len(samples), skipped=scheduler.get("skipped"),
                truncated=scheduler.get("truncated"), missing=scheduler.get("missing"),
                read_errors=sum(bool(s.get("errors")) for s in samples), gaps_over_60_ms=sum(gaps),
                fields=fields, changes=changes, overall=_groups(ticks),
                phases={p: _groups([t for t in ticks if t["phase"] == p])
                        for p in sorted({t["phase"] for t in ticks})},
                highest_kernel_ms=largest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    root = parser.parse_args().trial
    result = analyze(json.loads((root/"steps.json").read_text()),
                     json.loads((root/"scheduler.json").read_text()))
    print(json.dumps(result, allow_nan=False, indent=2))
