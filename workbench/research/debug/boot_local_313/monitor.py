"""Read the two Sim 313b5a8d 720p camera and video mailbox counters.

Run with python3 -B - 30 < monitor.py in the running Sim PID namespace.
Only the metadata prefix of the CPython multiprocessing arena is read.
The optional raw rows contain [elapsed seconds, sequence, timestamp].
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import stat
import statistics
import struct
import time


# CPython allocates the first 1280*720*3 RawArray on whole 4 KiB pages.
# Subsequent 8-byte aligned Values share a separate 8 KiB arena. The video
# specs in main.py are observer first. runtime.py creates cameras eye first.
VIDEO = struct.Struct("<QdQQ?7x")
CAMERA = struct.Struct("<Qd")
SIZE = 2 * (VIDEO.size + CAMERA.size)
STREAMS = ("observer", "hand_eye_preview")


def decode(data, monotonic, wall):
    if len(data) != SIZE:
        raise ValueError("short mailbox read")
    values = {}
    for i, name in enumerate(STREAMS):
        seq, ts, published, overwritten, valid = VIDEO.unpack_from(data, i * VIDEO.size)
        if not (valid and 0 < seq == published == overwritten + 1
                and 0 < ts <= monotonic + 1):
            raise ValueError("unexpected video mailbox counters or clock")
        values[name + "_video"] = (seq, ts)
        index = 2 * VIDEO.size + (1 - i) * CAMERA.size
        rendered, captured = CAMERA.unpack_from(data, index)
        if not (seq <= rendered and 1_577_836_800 < captured <= wall + 1):
            raise ValueError("unexpected camera mailbox counters or clock")
        values[name + "_camera"] = (rendered, captured)
    return values


def read_sample(fd):
    # A writer can briefly be between sequence, timestamp and publication.
    first = os.pread(fd, SIZE, 0)
    if first != os.pread(fd, SIZE, 0):
        raise ValueError("concurrent publication")
    return decode(first, time.monotonic(), time.time())


def open_mailbox(pid):
    directory = Path("/proc") / str(pid) / "fd"
    pattern = re.compile(rf"/(?:dev/shm|tmp)/pym-{pid}-[a-z0-9_]+ \(deleted\)")
    seen = set()
    for entry in directory.iterdir():
        try:
            if not pattern.fullmatch(os.readlink(entry)):
                continue
            info = entry.stat()
            key = (info.st_dev, info.st_ino)
            if key in seen or info.st_size != 8192 or not stat.S_ISREG(info.st_mode):
                continue
            seen.add(key)
            fd = os.open(entry, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
        except FileNotFoundError:
            continue
        try:
            opened = os.fstat(fd)
            if key != (opened.st_dev, opened.st_ino):
                raise ValueError("descriptor changed")
            for _ in range(5):
                try:
                    read_sample(fd)
                    return fd
                except ValueError:
                    time.sleep(0.004)
        except BaseException:
            os.close(fd)
            raise
        os.close(fd)
    raise RuntimeError("no validated Sim 720p mailbox arena, check --pid and both first frames")


def intervals_ms(seconds):
    if not seconds:
        return {"n": 0}
    ms = sorted(1000 * x for x in seconds)
    return {"n": len(ms), "p50": round(statistics.median(ms), 3),
            "p95": round(ms[math.ceil(len(ms) * .95) - 1], 3),
            "max": round(ms[-1], 3)}


def summarize(rows, duration):
    frames = rows[-1][1] - rows[0][1]
    gaps = []
    at = [0.0]
    invalid = 0
    for (t, seq, ts), (u, next_seq, next_ts) in zip(rows, rows[1:]):
        if next_seq <= seq:
            raise ValueError("mailbox sequence reset")
        at.append(u)
        if next_ts <= ts:
            invalid += 1
        elif next_seq == seq + 1:
            gaps.append(next_ts - ts)
    at.append(duration)
    return {
        "frames": frames, "fps": round(frames / duration, 3),
        "first_seq": rows[0][1], "last_seq": rows[-1][1],
        "unobserved_updates": frames - len(rows) + 1,
        "nonincreasing_stamps": invalid,
        "timestamp_intervals_ms": intervals_ms(gaps),
        "max_observed_gap_including_edges_ms": round(1000 * max(
            b - a for a, b in zip(at, at[1:])), 3),
    }


def collect(fd, seconds, period, raw):
    initial = read_sample(fd)
    rows = {key: [(0.0, *sample)] for key, sample in initial.items()}
    started = time.monotonic()
    wall_start = time.time()
    last = started
    skipped = 0
    longest_poll = 0.0
    while last - started < seconds:
        time.sleep(period)
        try:
            data = read_sample(fd)
        except ValueError:
            skipped += 1
            if time.monotonic() - last > 1:
                raise RuntimeError("mailbox metadata became invalid")
            continue
        now = time.monotonic()
        longest_poll = max(longest_poll, now - last)
        last = now
        for key, (seq, stamp) in data.items():
            events = rows[key]
            if events[-1][1] != seq:
                events.append((now - started, seq, stamp))
            elif events[-1][2] != stamp:
                events[-1] = (events[-1][0], seq, stamp)
    duration = last - started
    result = {
        "start_unix_s": wall_start, "duration_s": duration,
        "max_poll_ms": round(1000 * longest_poll, 3), "unstable_reads": skipped,
        "timestamp_clocks": {"camera": "snapshot Unix seconds",
                             "video": "mailbox publish monotonic seconds"},
        "streams": {k: summarize(v, duration) for k, v in rows.items()},
    }
    if raw:
        result["rows"] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seconds", nargs="?", type=float, default=30)
    parser.add_argument("--pid", type=int, default=1, help="Sim parent PID in its container")
    parser.add_argument("--period-ms", type=float, default=4)
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    if not (0 < args.seconds <= 3600 and 1 <= args.period_ms <= 1000 and args.pid > 0):
        parser.error("expected duration (0, 3600] s, period 1..1000 ms and positive PID")
    fd = open_mailbox(args.pid)
    try:
        result = collect(fd, args.seconds, args.period_ms / 1000, args.raw)
    finally:
        os.close(fd)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
