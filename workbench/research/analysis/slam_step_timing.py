"""Audit 10 ms Sim steps from measure_slam_step without importing the runtime.

python3 -m workbench.research.analysis.slam_step_timing --trial TRIAL --output NEW_DIR
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


_PERIOD_MS = 10.
_LAGS = ("start_lag", "late_before_pacing", "late_at_end")
_METRICS = ("work", "interval", *_LAGS)
_PARTS = ("thread_cpu", "pacing", "poll", "go2", "command", "observer_pre", "feedback",
          "tip_readback", "markers", "physics", "standing_or_walk_control", "go2_pympc_solve",
          "genesis_step", "contact_capture", "camera", "lidar", "hand_eye_snapshot",
          "observer_snapshot", "sync", "status")
_FLAGS = ("solve", "requested_scan", "feedback_due")
_MISSES = tuple(name + "_over_10ms" for name in _METRICS)
_COLUMNS = ("phase", "phase_index", "sim_step", "stage", "t", *_FLAGS, *_MISSES,
            *_METRICS, *_PARTS)


def _number(row, name):
    value = row.get(name)
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"expected a finite measurement for {name}")
    return value


def _extra_ms(data):
    fields = data.get("extra_ms", [])
    if (not isinstance(fields, list) or
            any(not isinstance(name, str) or not name.isidentifier() or name.startswith("_")
                or name in (*_COLUMNS, "motor_verified") for name in fields) or len(set(fields)) != len(fields)):
        raise ValueError("invalid probe duration names")
    return tuple(fields)


def _phase(data, phase, parts):
    begin, end = (_number(x, "t") for x in data["stamps"][phase])
    rows = [row for row in data["rows"] if row["phase"] == phase]
    if not rows or _number(rows[0], "t") != begin or not begin < end:
        raise ValueError(f"missing or misaligned {phase} timing window")
    for index, row in enumerate(rows):
        for name in (*_METRICS, *parts):
            if name in _METRICS or name in row:
                if _number(row, name) < 0. and name not in _LAGS:
                    raise ValueError(f"negative duration for {name}")
        if type(row.get("requested_scan", False)) is not bool:
            raise ValueError("expected a boolean scan request")
        if "stage" in row and (not isinstance(row["stage"], str) or not row["stage"].strip()):
            raise ValueError("invalid locomotion stage")
        if "sim_step" in row:
            step = row["sim_step"]
            if (type(step) is not int or step < 0 or
                    (index and step != rows[index-1].get("sim_step", -2) + 1)):
                raise ValueError("invalid or skipped simulation step")
        elif "sim_step" in rows[0]:
            raise ValueError("missing simulation step")
        # reset_loop records each interval on the previous row. The last
        # interval runs up to the transition timestamp, not the last report.
        following = _number(rows[index+1], "t") if index+1 < len(rows) else end
        measured = 1000.*(following - _number(row, "t"))
        if not measured > 0 or not math.isclose(row["interval"], measured, rel_tol=0., abs_tol=1e-5):
            raise ValueError(f"inconsistent {phase} interval at row {index}")
    return rows, end-begin


def _flags(row):
    # Both 'lidar' and 'feedback' sections can run on an idle poll. Only
    # requested_scan and tip_readback show the corresponding work was due.
    return "go2_pympc_solve" in row, row.get("requested_scan", False), "tip_readback" in row


def _stats(rows, name):
    a = np.asarray([r[name] for r in rows if name in r], dtype=float)
    quantiles = np.percentile(a, [50, 95, 99, 100]).tolist() if a.size else [None]*4
    stats = dict(zip(("p50", "p95", "p99", "max"), quantiles))
    stats.update(count=len(a), over_10ms=int(np.count_nonzero(a > _PERIOD_MS)))
    if name in _LAGS:
        stats["positive"] = int(np.count_nonzero(a > 0.))
    return stats


def _summary(rows):
    return dict(steps=len(rows), ms={name: _stats(rows, name) for name in _METRICS})


def _step_budget(rows):
    """Compare individual ticks in one solve bucket, without changing their order.

    LiDAR capture belongs to camera. The solve belongs to the controller.
    The controller and Genesis stepping are separate children of physics.
    Never subtract a nested section twice or fill in absent observations.
    """
    if not rows:
        return {}
    samples = []
    for row in rows:
        work = _number(row, "work")
        sample = {}
        for name in ("camera", "fixture_read", "go2_pympc_solve"):
            if name not in row:
                continue
            duration = _number(row, name)
            if not 0 <= duration <= work + 1e-5:
                raise ValueError(f"inconsistent step duration for {name}")
            if name == "camera" and "lidar" in row and _number(row, "lidar") > duration + 1e-5:
                raise ValueError("lidar exceeds enclosing camera section")
            sample["without_" + name] = max(0., work-duration)
        if "standing_or_walk_control" in row and "genesis_step" in row:
            total = _number(row, "standing_or_walk_control") + _number(row, "genesis_step")
            if total > work + 1e-5:
                raise ValueError("control and Genesis stepping exceed work")
            sample["control_and_genesis"] = total
        samples.append(sample)
    return {key: _stats(samples, key) for key in samples[0] if all(key in s for s in samples)}


def _serial_budget(rows):
    """Replay recorded work at perfect periodic releases, starting without debt.

    Each exclusion is independent. In particular camera already includes the
    lidar request, and the measured solve window can include swing control.
    This arithmetic cannot predict the effect of changing worker contention.
    """
    def replay(exclude=None):
        debt = peak = 0.
        first = last = None
        over = 0
        for index, row in enumerate(rows):
            removed = _number(row, exclude) if exclude in row else 0.
            if removed < 0.:
                raise ValueError(f"negative duration for {exclude}")
            work = row["work"] - removed
            if work < -1e-5:
                raise ValueError(f"{exclude} exceeds step work at row {index}")
            over += work > _PERIOD_MS
            if not debt:
                start = index
            debt = max(0., debt + max(work, 0.) - _PERIOD_MS)
            if debt > peak:
                peak, first, last = debt, start, index
        return dict(over_10ms=over, peak_debt_ms=peak, final_debt_ms=debt,
                    peak_run_start_index=first, peak_run_end_index=last)

    result = {"recorded_work": replay()}
    for name in ("camera", "fixture_read", "go2_pympc_solve"):
        # Only solve windows are event-driven. Do not impute missing probes.
        count = sum(name in row for row in rows)
        if count and (count == len(rows) or name == "go2_pympc_solve"):
            result["without_" + name] = replay(name)
    return result


def _analyze(data):
    phases, groups, overruns = {}, [], []
    extra = _extra_ms(data)
    parts = (*_PARTS, *extra)
    order = ("quiet", "off", "on") if "quiet" in data["stamps"] else ("off", "on")
    previous_end = None
    for phase in order:
        rows, elapsed = _phase(data, phase, parts)
        if previous_end is not None and previous_end > rows[0]["t"]:
            raise ValueError(f"overlapping or reversed timing window at {phase}")
        previous_end = data["stamps"][phase][1]["t"]
        stats = _summary(rows)
        stats["serial_budget"] = _serial_budget(rows)
        stats["ms"].update((name, _stats(rows, name)) for name in parts if any(name in r for r in rows))
        stats.update(elapsed_s=elapsed, hz=len(rows)/elapsed, drift_ms=elapsed*1000.-len(rows)*_PERIOD_MS,
                     first_start_lag_ms=rows[0]["start_lag"], last_end_lag_ms=rows[-1]["late_at_end"])
        if "sim_step" in rows[0]:
            stats.update(first_sim_step=rows[0]["sim_step"], last_sim_step=rows[-1]["sim_step"])
        buckets = {flags: [] for flags in product((False, True), repeat=3)}
        stages = {}
        for index, row in enumerate(rows):
            flags = _flags(row)
            buckets[flags].append(row)
            stages.setdefault(row.get("stage", "unrecorded"), []).append(row)
            misses = [row[name] > _PERIOD_MS for name in _METRICS]
            if any(misses):
                item = {key: row.get(key) for key in (*_COLUMNS, *extra)}
                item.update(phase_index=index, **dict(zip(_FLAGS, flags)), **dict(zip(_MISSES, misses)))
                overruns.append(item)
        stats["stages"] = {stage: _summary(batch) for stage, batch in stages.items()}
        stats["by_solve"] = {}
        for solved, label in ((False, "absent"), (True, "present")):
            batch = [r for r in rows if ("go2_pympc_solve" in r) == solved]
            stats["by_solve"][label] = _summary(batch)
            stats["by_solve"][label]["step_budget_ms"] = _step_budget(batch)
            stats["by_solve"][label]["ms"].update(
                (name, _stats(batch, name)) for name in parts if any(name in r for r in batch))
        stats["groups"] = []
        for flags, batch in buckets.items():
            group = dict(zip(_FLAGS, flags))
            group.update(_summary(batch))
            stats["groups"].append(group)
            flat = dict(phase=phase, **{name: group[name] for name in (*_FLAGS, "steps")})
            for name, metrics in group["ms"].items():
                flat.update({f"{name}_{key}": v for key, v in metrics.items() if key != "count"})
            groups.append(flat)
        phases[phase] = stats
    return phases, groups, overruns


def analyze(trial, output):
    trial, output = Path(trial), Path(output)
    raw = (trial/"steps.json").read_bytes()
    data = json.loads(raw)
    phases, groups, overruns = _analyze(data)
    report = dict(steps_sha256=sha256(raw).hexdigest(), period_ms=_PERIOD_MS,
                  phases=phases, overrun_rows=len(overruns), definitions=dict(
                      work="Loop wall time excluding pacing.",
                      interval="Start to next start, including pacing.",
                      drift_ms="Elapsed wall time minus 10 ms per step in this phase.",
                      lag="Signed delay relative to scheduled time. Positive means late.",
                      solve="go2_pympc_solve section present. Includes host work.",
                      requested_scan="LiDAR request submitted. Publication is asynchronous.",
                      feedback_due="tip_readback section present.",
                      overruns="One row per step where work, interval or a signed lag exceeds 10 ms.",
                      step_budget_ms="Per-tick arithmetic within solve buckets. Camera includes LiDAR capture. "
                                     "Missing sections omit the comparison. No change in contention is modeled.",
                      parts="Sections are nested. Component durations must not be summed."))
    output.mkdir(parents=True, exist_ok=False)
    with (output/"report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    for name, fields, rows in (("groups", list(groups[0]), groups), ("overruns", (*_COLUMNS, *_extra_ms(data)), overruns)):
        with (output/f"{name}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = analyze(args.trial, args.output)
    for phase, stats in report["phases"].items():
        print(phase, stats["steps"], "steps,", stats["ms"]["work"]["over_10ms"],
              "work and", stats["ms"]["interval"]["over_10ms"], "intervals over 10 ms")


if __name__ == "__main__":
    main()
