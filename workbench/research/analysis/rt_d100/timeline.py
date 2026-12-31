"""Recover the historical task and overlapping phase boundaries from raw logs."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import numpy as np


@dataclass
class Timeline:
    name: str
    duration_s: float
    start_s: np.ndarray
    elapsed_ms: np.ndarray
    pacing_ms: np.ndarray
    phases: dict[str, np.ndarray]
    probes_ms: dict[str, np.ndarray]
    threads: dict[int, dict]


def _rows(path):
    with path.open() as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def outcome(path: Path, report: dict) -> dict:
    mobile = report.get("mobile") or {}
    hold = mobile.get("hold_evaluation") or {}
    scan = report.get("scan") or {}
    result = dict(path=str(path), accepted=report.get("accepted"), complete=report.get("complete"),
                  phase=mobile.get("phase", report.get("stage")), reason=mobile.get("reason") or report.get("error"),
                  views=scan.get("accepted_views"), points=scan.get("observed_points"),
                  diameter_mm=mobile.get("diameter_mm"), hold=hold, frames=report.get("video_frames"))
    result["verified_hold"] = bool(result["accepted"] and result["complete"] and hold.get("success")
                                   and (hold.get("hold_s") or 0) >= 5)
    sim = path / "sim.log"
    if sim.exists():
        log = sim.read_text(errors="replace")
        result["scene_build_s"] = [float(v) for v in re.findall(r"\[runtime\] scene built in ([\d.]+)s", log)]
        result["startup_s"] = {name: float(value) for name, value in
                               re.findall(r"\[sim-startup\] ([^=\n]+)=([\d.]+)s", log)}
    return result


def _pilot_events(path, start):
    markers = {"home_start": "timed Home start", "home_done": "timed Home measured complete",
               "arms": "arm_completed", "cancels": "Home cancel"}
    hits = {k: [] for k in markers}
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            for key, marker in markers.items():
                if marker in line and re.match(r"^\d{4}-\d\d-\d\dT", line):
                    wall = datetime.fromisoformat(line[:26]).replace(tzinfo=timezone.utc).timestamp()
                    if wall > start:
                        hits[key].append(round(wall - start, 3))
    return hits


def _phase_masks(path, report, start, duration, times, info):
    """Match the Dec 14 observation, return, parking and loaded-hold estimators."""
    ph, x, q, yaw = {}, [], [], []
    mixed = 0
    origins = []
    tele = path / "task/telemetry.jsonl"
    if tele.exists():
        for item in _rows(tele):
            if item["wall"] < start:
                continue
            t = item["wall"] - start
            phase = item["mobile"]["phase"]
            stage = item["scan"].get("stage") if phase == "scan" else phase
            if stage:
                # The original boundary estimator used a 10 ms UI time grid.
                ph.setdefault(stage, round(t, 2))
            host = item["host"]
            mixed += host.get("go2_base_sim_time_s") != host.get("sim_time_s")
            if (t < duration and host.get("go2_base_timestamp_s") and host.get("sim_wall_elapsed_s")
                    and host.get("go2_base_sim_time_s") == host.get("sim_time_s")):
                origins.append(host["go2_base_timestamp_s"] - host["sim_wall_elapsed_s"])
            if host.get("q") and host.get("go2_base_ang_vel") is not None:
                x.append(t)
                q.append(list(host["q"].values()))
                yaw.append(abs(host["go2_base_ang_vel"][2]))
    pilot = _pilot_events(path / "pilot.log", start)
    info["missing_phase_inputs"] = [name for name in ("pilot.log", "task/telemetry.jsonl")
                                    if not (path / name).exists()]
    events = (report.get("mobile") or {}).get("events", [])
    for e in events:
        if e["phase"] in ("plan_grasp", "move_grasp", "hug"):
            ph.setdefault(e["phase"], e["time_s"])
    info.update(transitions_s=ph, pilot_s=pilot, mixed_feedback=mixed if tele.exists() else None)
    if origins:
        info["clock_origin"] = dict(wall_s=float(np.median(origins)), samples=len(origins),
                                    spread_ms=float(np.ptp(origins) * 1000.))
    masks = {}

    def between(a, b):
        return (times >= a) & (times < b)

    if "plan_grasp" in ph:
        masks["scan"] = between(ph.get("acquire", 0.), ph["plan_grasp"])
        if "reconstructing" in ph:
            masks["reconstruct"] = between(ph["reconstructing"], ph["plan_grasp"])
    if "relocating" in ph:
        if "choosing_view" in ph:
            masks["stand"] = between(ph["choosing_view"], min(ph["relocating"], ph.get("observation_incomplete", duration)))
        if len(pilot["arms"]) >= 2:
            begin, end = pilot["arms"][0], pilot["arms"][-1]
            masks["prepare"] = between(ph["relocating"], begin)
            masks["pointcloud"] = between(end, ph.get("reconstructing", duration))
            x, q = np.asarray(x), np.asarray(q)
            ids = np.flatnonzero((x > begin + 1.) & (x < end))
            if ids.size:
                move = ids[np.max(np.abs(q[ids] - q[ids[0]]), axis=1) > .001]
                if move.size:
                    pivot = x[move[0]]
                    masks["camera_arm"] = between(pivot, end)
                    masks["scan_walk"] = between(begin, pivot)
                    turning = np.interp(times, x, yaw) > .1
                    masks["turn"] = masks["scan_walk"] & turning
                    masks["straight"] = masks["scan_walk"] & ~turning
    if pilot["home_start"] and pilot["home_done"]:
        masks["home"] = between(pilot["home_start"][0], pilot["home_done"][0])
    parking = np.zeros(times.size, bool)
    for i, event in enumerate(events):
        if event["phase"] == "move_grasp":
            end = events[i+1]["time_s"] if i+1 < len(events) else duration
            parking |= between(event["time_s"], end)
    masks["parking"] = parking
    if "search" in ph and "move_grasp" in ph:
        masks["search"] = between(ph["search"], duration)
    if "hug" in ph:
        masks["hug"] = between(ph["hug"], duration)
    return masks


def _diagnostics(rows):
    """Report each probe on its own clock. CUDA event times are already in ms."""
    probes = {}
    keys = set().union(*(row.keys() for row in rows))
    names = {"cpu", "genesis_step", "standing_or_walk_control", "contact_capture", "solved",
             "physics", "command", "camera", "feedback", "poll", "markers", "go2", "status",
             "hand_eye_snapshot", "observer_snapshot", "postsolve_fence", "observer_pre",
             "go2_pympc_solve", "go2_mpc_solve"}
    for k in keys:
        if k in names or k.endswith("_cpu"):
            probes[k] = np.array([row.get(k, np.nan) for row in rows]) * 1000.
    if "prev_gpu_span" in keys:
        # Each slot in the 64-entry CUDA event ring describes a previous
        # step. Missing trailing samples cannot be filled from the next run.
        span = probes["stream_span"] = np.full(len(rows), np.nan)
        for i in range(64, len(rows)):
            if rows[i].get("prev_gpu_span", 0.) > 0 and rows[i]["num"] - rows[i-64]["num"] == 64:
                span[i-64] = rows[i]["prev_gpu_span"]
    if "returned" in keys:
        for k in ("post_return", "post_fence", "fence_wait"):
            probes[k] = np.full(len(rows), np.nan)
        for i, (row, nxt) in enumerate(zip(rows, rows[1:])):
            if "returned" not in row:
                continue
            after = row.get("done", row["returned"])
            key = "post_fence" if "done" in row else "post_return"
            probes[key][i] = (nxt["start"] - after - row["pacing"]) * 1000.
            if "done" in row:
                probes["fence_wait"][i] = (after - row["returned"]) * 1000.
    return probes


def load(path: Path, report: dict, info: dict, diagnostic=False) -> Timeline:
    events = report["events"]
    start = next((e["wall"] for e in events if e["event"] == "start_mobile ACK"), None)
    if start is None:
        raise ValueError("no start_mobile ACK")
    terminal = next((e["wall"] for e in events if e["event"] == "mobile task terminal"), None)
    if terminal is None:
        raise ValueError("no mobile task terminal event")
    duration = terminal - start
    rows = list(_rows(path / "ticks.jsonl"))
    times = np.array([v["w"] - start for v in rows])
    if not (len(rows) and times[0] < 0 < duration < times[-1] and (np.diff(times) > 0).all()):
        raise ValueError("tick clock must increase and bracket ACK through terminal event")
    if any(v["dt"] != .01 or v["step"] not in (0, 1) for v in rows):
        raise ValueError("expected 10 ms physics and binary advancing flags")
    if not diagnostic and ((path / "sim.prof").exists() or
                           any("done" in v or "postsolve_fence" in v for v in rows)):
        raise ValueError("profiling or forced synchronization detected, use --diagnostic")
    elapsed = np.diff(times, append=times[-1]) * 1000.
    pacing = np.array([v["pacing"] for v in rows]) * 1000.
    active = (times >= 0.) & (times < duration) & np.array([v["step"] == 1 for v in rows])
    if not active.any() or not ((pacing[active] >= 0.) & (pacing[active] <= elapsed[active])).all():
        raise ValueError("missing active ticks or invalid pacing")
    if all("sim" in v for v in rows):
        advances = np.diff([v["sim"] for v in rows])
        if not np.allclose(advances[active[:-1]], .01, rtol=0., atol=1e-6):
            raise ValueError("simulation clock skipped or reset during task")
    phases = _phase_masks(path, report, start, duration, times, info)
    phases["all"] = active
    ids = np.flatnonzero(active)
    if "hug" in phases and report.get("accepted") and ids.size >= 500:
        phases["hold"] = active & (times >= times[ids[-500]])
        phases["lift"] = phases["hug"] & ~phases["hold"]
    if diagnostic and any("eval" in row for row in rows):
        phases["evaluation"] = np.array([bool(row.get("eval")) for row in rows])
    if diagnostic and all("target" in rows[i] and "ready" in rows[i] for i in ids):
        info["deadlines"] = _deadlines(rows, ids)
    elif not diagnostic and "clock_origin" in info and all("sim" in r for r in rows):
        # The compact log only has consecutive starts and pacing durations.
        # Completion includes the status/trace tail, even if sent after sleep.
        info["schedule_estimate"] = _schedule_estimate(rows, ids, info["clock_origin"]["wall_s"])
    selected = {k: np.flatnonzero(v & active) for k, v in phases.items() if (v & active).any()}
    return Timeline(path.name, duration, times, elapsed, pacing, selected,
                    _diagnostics(rows) if diagnostic else {},
                    {i: v["thread_ticks"] for i, v in enumerate(rows) if "thread_ticks" in v})


def _schedule_estimate(rows, ids, origin):
    """Reconstruct the 1x schedule in wall time without resetting debt each tick."""
    start = np.array([rows[i]["w"] - origin for i in ids])
    due = np.array([rows[i]["sim"] + rows[i]["dt"] for i in ids])
    end = np.array([(rows[i + 1]["w"] - origin) - rows[i]["pacing"] for i in ids])
    work, lag = (end - start) * 1000., (end - due) * 1000.
    late = ids[lag > 0.]
    streaks = np.split(late, np.flatnonzero(np.diff(late) != 1) + 1)
    return dict(ticks=len(ids), late=len(late), inherited=int(((lag > 0.) & (work <= 10.)).sum()),
                late_above_100us=int((lag > .1).sum()), late_above_1ms=int((lag > 1.).sum()),
                max_streak=max(map(len, streaks)), max_late_ms=float(max(0., lag.max())),
                max_work_ms=float(work.max()))


def _deadlines(rows, ids):
    """Absolute throttle target, not a 10 ms stopwatch restarted on each wake."""
    sample = [rows[i] for i in ids]
    work = np.array([r["ready"] - r["start"] for r in sample]) * 1000
    delay = np.array([r["ready"] - r["target"] for r in sample]) * 1000
    if not (np.isfinite(work).all() and np.isfinite(delay).all() and (work >= 0).all()):
        raise ValueError("invalid tick completion clocks")
    flags = {"전체": np.ones(len(ids), dtype=bool)}
    for name, field in (("팔 서브스텝", "arm_move"), ("카메라 제출", "cam_submit"),
                        ("피드백 대상", "feedback_due"), ("강제 동기화", "done")):
        if any(field in r for r in sample):
            flags[name] = np.array([bool(r.get(field)) for r in sample])
    solve = np.array(["go2_pympc_solve" in r or "go2_mpc_solve" in r for r in sample])
    if solve.any():
        flags["MPPI 풀이"] = solve
    result = {}
    for name, flag in flags.items():
        for on in ([True] if name == "전체" else [True, False]):
            select = flag == on
            if not select.any():
                continue
            t = work[select]
            late = ids[select & (delay > 0)]
            runs = np.split(late, np.flatnonzero(np.diff(late) != 1) + 1)
            result[name if on else name + " 없음"] = dict(
                ticks=len(t), mean_ms=float(t.mean()), p95_ms=float(np.percentile(t, 95)),
                p99_ms=float(np.percentile(t, 99)), max_ms=float(t.max()),
                over_budget=int((t > 10).sum()), late=len(late),
                inherited=int((select & (delay > 0) & (work <= 10)).sum()),
                max_late_ms=float(max(0., delay[select].max())), max_streak=max(map(len, runs)))
    return result
