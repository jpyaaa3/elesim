"""Per-phase statistics pooled from ticks, preserving run and phase gaps."""
from collections import defaultdict

import numpy as np

from .timeline import Timeline


def _distribution(ms):
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    return dict(mean=float(ms.mean()), p50=float(p50), p95=float(p95), p99=float(p99))


def _edges(mask):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return changes[::2], changes[1::2]


def _delays(work, elapsed, breaks, locate):
    """Debt starts at zero with no banked headroom. Reset at every sampling gap."""
    misses = work > 10.
    worst_ticks = 0
    worst_ms = peak_ms = open_ms = longest_ms = 0.
    recovered_ms = []
    unresolved = 0
    longest_delay = longest_streak = None
    offset = 0
    for w, dt in zip(np.split(work, breaks), np.split(elapsed, breaks)):
        clock = np.r_[0., dt.cumsum()]
        starts, ends = _edges(w > 10.)
        if len(starts):
            i = np.argmax(ends - starts)
            if ends[i] - starts[i] > worst_ticks:
                worst_ticks = int(ends[i] - starts[i])
                longest_streak = locate(offset + starts[i], offset + ends[i])
            worst_ms = max(worst_ms, float(max(clock[ends] - clock[starts])))
        # Equivalent to debt[i] = max(0, debt[i-1] + work[i] - 10).
        cumulative = np.r_[0., (w - 10.).cumsum()]
        debt = (cumulative - np.minimum.accumulate(cumulative))[1:]
        peak_ms = max(peak_ms, float(debt.max()))
        open_ms += float(debt[-1])
        starts, ends = _edges(debt > 0.)
        if len(starts):
            # Include the tick which clears the debt in the observed wall time.
            spans = clock[np.minimum(ends + 1, len(w))] - clock[starts]
            i = spans.argmax()
            if spans[i] > longest_ms:
                longest_ms = float(spans[i])
                longest_delay = locate(offset + starts[i], offset + min(ends[i] + 1, len(w)))
                longest_delay["recovered"] = bool(ends[i] < len(w))
            unresolved += int(ends[-1] == len(w))
            recovered_ms.extend(spans[ends < len(w)])
        offset += len(w)
    excess = float((work[misses] - 10.).sum())
    return dict(within_10ms_pct=float((~misses).mean() * 100.), misses=int(misses.sum()),
                max_consecutive_misses=worst_ticks, longest_miss_streak_ms=worst_ms,
                most_consecutive=longest_streak, longest_delay=longest_delay,
                overrun_s=excess / 1000., recovered_s=(excess - open_ms) / 1000.,
                residual_s=open_ms / 1000., peak_debt_ms=peak_ms,
                longest_delayed_s=longest_ms / 1000., unresolved_episodes=unresolved,
                recoveries=len(recovered_ms),
                recovery_p95_s=float(np.percentile(recovered_ms, 95) / 1000.) if recovered_ms else None,
                recovery_max_s=float(max(recovered_ms) / 1000.) if recovered_ms else None)


def _diagnostics(samples):
    probes = defaultdict(list)
    threads = defaultdict(float)
    coverage = 0.
    for trace, ids in samples:
        for key, values in trace.probes_ms.items():
            measured = values[ids]
            if np.isfinite(measured).any():
                probes[key].append(measured[np.isfinite(measured)])
        if not trace.threads:
            continue
        for segment in np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1):
            snapshots = [i for i in trace.threads if segment[0] <= i <= segment[-1]]
            if len(snapshots) < 2:
                continue
            lo, hi = snapshots[0], snapshots[-1]
            coverage += float(trace.start_s[hi] - trace.start_s[lo])
            earlier = trace.threads[lo]
            for tid, (name, ticks) in trace.threads[hi].items():
                if tid in earlier and name == earlier[tid][0]:
                    # The GPU2 capture stores utime + stime at CLK_TCK=100.
                    threads[name] += (ticks - earlier[tid][1]) / 100.
    result = {}
    if probes:
        result["probes_ms"] = {}
        for key, parts in sorted(probes.items()):
            ms = np.concatenate(parts)
            result["probes_ms"][key] = dict(samples=int(ms.size), **_distribution(ms))
    if coverage:
        result.update(thread_window_s=coverage, thread_cpu_s=dict(threads))
    return result


def summarize(traces: list[Timeline]) -> dict:
    phases = defaultdict(list)
    for trace in traces:
        for key, ids in trace.phases.items():
            phases[key].append((trace, ids))
    results = {}
    for phase, samples in phases.items():
        elapsed = np.concatenate([t.elapsed_ms[idx] for t, idx in samples])
        pacing = np.concatenate([t.pacing_ms[idx] for t, idx in samples])
        work = elapsed - pacing
        starts = np.concatenate([np.r_[True, np.diff(idx) != 1] for _, idx in samples])
        breaks = np.flatnonzero(starts)[1:]
        # Only the full task uses exact UI boundaries. For overlapping phases
        # the original estimator summed selected tick intervals.
        wall = (sum(t.duration_s for t, _ in samples) if phase == "all"
                else float(elapsed.sum() / 1000.))
        sim = len(work) * .01

        def locate(first, stop):
            # Indices are in the pooled array. A segment never spans two runs.
            for trace, ids in samples:
                if first < len(ids):
                    last = ids[stop - 1]
                    return dict(run=trace.name, start_s=float(trace.start_s[ids[first]]),
                                end_s=float(trace.start_s[last] + trace.elapsed_ms[last]/1000.))
                first -= len(ids)
                stop -= len(ids)
            raise IndexError("outside pooled capture")

        results[phase] = dict(runs=len(samples), ticks=len(work), sim_s=sim, wall_s=wall, rtf=sim / wall,
                              lag_s=wall - sim, gross=float(elapsed.mean()), pacing=float(pacing.mean()),
                              pacing_s=float(pacing.sum() / 1000.), **_distribution(work),
                              **_delays(work, elapsed, breaks, locate), **_diagnostics(samples))
    return results
