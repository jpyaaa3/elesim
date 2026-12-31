"""Summarize one measure.py up log and sample_roles.py directory offline.

Startup segments use host UTC and Docker timestamps. The separate command
return time also uses the command's monotonic clock. No raw log lines, command
arguments, process arguments, payloads or installation identifiers are emitted.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from statistics import mean


ROLES = ("sim", "pilot", "ui")
STREAMS = ("observer", "hand_eye_preview")
STAMP = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?Z")
MARKERS = {
    "build_enter": "[runtime] building scene:",
    "build_done": "[runtime] scene built in ",
    "workers_ready": "[sim-camera] render workers ready;",
    "dispatch_ready": "[runtime] scene/media readiness gate opened",
    **{f"sim_{s}": f"[sim-camera] async frame ready stream={s} size=1280x720" for s in STREAMS},
    **{f"ui_{s}": f"[ui-webrtc] stream={s} frame=decoded size=1280x720" for s in STREAMS},
}


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def fields(obj, keys):
    return {k: round(obj[k], 4) for k in keys.split() if number(obj.get(k))}


def mapping(obj):
    return obj if isinstance(obj, dict) else {}


def lines(path):
    if path.is_file():
        with path.open(errors="replace") as source:
            yield from source


def records(path):
    for line in lines(path):
        try:
            row = json.loads(line)
        except ValueError:
            continue  # Incomplete final line or ROS diagnostic.
        if isinstance(row, dict):
            yield row


def timestamp(text):
    match = STAMP.search(str(text))
    if match:
        try:
            dt = datetime.fromisoformat(match[1]).replace(tzinfo=timezone.utc)
            return int(dt.timestamp()) * 10**9 + int((match[2] or "").ljust(9, "0"))
        except ValueError:
            pass
    return None


def delta(stop, start):
    if number(start) and number(stop):
        return round((stop - start) / 1e9, 6)
    return None


def timeline(command, root, meta, warnings):
    start, end = {}, {}
    for row in records(command):
        if row.get("event") == "start":
            start, end = row, {}
        elif row.get("event") == "end" and row.get("stage") == start.get("stage"):
            end = row
    origin = start.get("wall")
    rc = end.get("msg") if type(end.get("msg")) is int else None
    mono = delta(end.get("mono"), start.get("mono"))
    wall = delta(end.get("wall"), origin)
    if not number(origin) or rc != 0:
        warnings.append("command incomplete or unsuccessful")
    if wall is not None and mono is not None and abs(wall - mono) > .1:
        warnings.append("wall and monotonic command durations differ by over 100 ms")

    roles = mapping(meta.get("roles"))
    times = {}
    for role in ROLES:
        info = mapping(roles.get(role))
        stamp = timestamp(info.get("started"))
        if info.get("restarts"):
            warnings.append(f"{role} restarted")
        if stamp and number(origin) and stamp < origin:
            warnings.append(f"{role} predates this command")
            continue
        times[role + "_started"] = stamp
        if role == "pilot":
            continue
        for line in lines(root / (role + ".log")):
            for name, marker in MARKERS.items():
                if (role == "ui") != name.startswith("ui_") or marker not in line:
                    continue
                at = timestamp(line)
                if at and (not stamp or at >= stamp) and (not number(origin) or at >= origin):
                    times[name] = min(at, times.get(name, at))

    for role in ("sim", "ui"):
        pair = [times.get(f"{role}_{s}") for s in STREAMS]
        if all(pair):
            times[f"{role}_both_720p"] = max(pair)
    order = ("sim_started", "build_enter", "build_done", "workers_ready",
             "sim_both_720p", "ui_both_720p")
    segments = []
    previous = origin
    for name in order:
        at = times.get(name)
        duration = delta(at, previous)
        if at is None:
            warnings.append("missing " + name)
        if duration is not None and duration < 0:
            warnings.append("out of order " + name)
        segments.append(dict(until=name, segment_s=duration, elapsed_s=delta(at, origin)))
        previous = at
    return {
        "command": {"rc": rc, "return_wall_s": wall, "return_monotonic_s": mono},
        "timeline": segments, "total_s": delta(previous, origin),
        "other_elapsed_s": {k: delta(v, origin) for k, v in times.items() if k not in order},
    }


def resources(root, warnings):
    # The probes start in parallel and emit one snapshot per elapsed second.
    # Add only snapshots taken within half a second of the other two roles.
    def summarize(rows):
        out = {"samples": len(rows)}
        for key, unit, scale in (("cores", "cores", 1), ("pss", "pss_mib", 1024),
                                 ("swap", "swap_mib", 1024)):
            samples = [row[key] / scale for row in rows]
            out["mean_" + unit] = round(mean(samples), 3)
            out["peak_" + unit] = round(max(samples), 3)
        return out

    roles = {}
    for role in ROLES:
        roles[role] = [r for r in records(root / (role + ".jsonl"))
                       if all(number(r.get(k)) for k in ("wall", "cores", "pss", "swap"))]
        if not roles[role]:
            warnings.append("missing resource samples for " + role)
    out = {k: summarize(v) for k, v in roles.items() if v}
    if all(roles.values()):
        combined = []
        indices = {r: 0 for r in ROLES}
        while all(indices[r] < len(roles[r]) for r in ROLES):
            batch = {r: roles[r][indices[r]] for r in ROLES}
            first = min(ROLES, key=lambda r: batch[r]["wall"])
            if max(v["wall"] for v in batch.values()) - batch[first]["wall"] > .5:
                indices[first] += 1
                continue
            combined.append({k: sum(v[k] for v in batch.values()) for k in ("cores", "pss", "swap")})
            for r in ROLES:
                indices[r] += 1
        if combined:
            out["total"] = summarize(combined)
        else:
            warnings.append("no time-aligned resource snapshots")
    return out


def report(command, root):
    def read(name):
        return next(records(root / name), {})

    meta = read("meta.json")
    warnings = []
    out = timeline(command, root, meta, warnings)
    out["probe_rc"] = fields(mapping(meta.get("status")), "sim pilot ui frames display telemetry")
    for probe, rc in out["probe_rc"].items():
        if rc:
            warnings.append(f"{probe} probe failed")
    out["resources"] = resources(root, warnings)
    data = read("telemetry.jsonl")
    physics = fields(data, "samples rejected sim_steps sim_wall_s simulated_s physics_hz "
                           "wall_ms_per_step sim_dt_ms realtime_factor received_clock_hz receive_span_s")
    physics["interval_mean_ms_per_step"] = fields(mapping(data.get("interval_mean_ms_per_step")), "p50 p95 max")
    if "physics_hz" not in physics or data.get("error"):
        warnings.append("physics cadence unavailable")
    out["physics"] = physics

    frames = read("frames.jsonl")
    display = read("display.jsonl")
    for key, probe in (("frames", frames), ("display", display)):
        out[key] = fields(probe, "duration_s max_poll_ms unstable_reads")
    for stream in STREAMS:
        for kind in ("camera", "video"):
            key = stream + "_" + kind
            row = mapping(mapping(frames.get("streams")).get(key))
            if not row:
                warnings.append("missing " + key)
                continue
            summary = fields(row, "frames fps unobserved_updates nonincreasing_stamps "
                                  "max_observed_gap_including_edges_ms")
            summary["timestamp_intervals_ms"] = fields(mapping(row.get("timestamp_intervals_ms")), "n p50 p95 max")
            out["frames"][key] = summary
    windows = []
    for row in mapping(display.get("windows")).values():
        if not isinstance(row, dict):
            continue
        window = fields(row, "redraws fps full_window_redraws")
        if row.get("title") in ("EleSim", "Camera Views"):
            window["title"] = row["title"]
        window["intervals_ms"] = fields(mapping(row.get("intervals_ms")), "n p50 p95 max over_100ms")
        windows.append(window)
    if not windows:
        warnings.append("no X11 redraw data")
    out["display"]["windows"] = windows
    out["warnings"] = warnings
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", type=Path)
    parser.add_argument("sample_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.command, args.sample_dir), indent=2, allow_nan=False))
