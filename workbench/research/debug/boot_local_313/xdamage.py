"""Measure EleSim X11 window redraw intervals, without accessing pixels.

The X server timestamps damage in milliseconds. Rectangles sharing a
timestamp are grouped. This does not measure monitor scanout or video decode.
"""

import argparse
import ctypes as c
import json
import math
import select
import statistics
import time


Window = c.c_ulong
Display = c.c_void_p


class Rectangle(c.Structure):
    _fields_ = [("x", c.c_short), ("y", c.c_short),
                ("width", c.c_ushort), ("height", c.c_ushort)]


class DamageNotify(c.Structure):
    _fields_ = [
        ("type", c.c_int), ("serial", c.c_ulong), ("send_event", c.c_int),
        ("display", Display), ("drawable", Window), ("damage", c.c_ulong),
        ("level", c.c_int), ("more", c.c_int), ("timestamp", c.c_ulong),
        ("area", Rectangle), ("geometry", Rectangle),
    ]


class Event(c.Union):
    _fields_ = [("damage", DamageNotify), ("padding", c.c_long * 24)]


def libraries():
    x = c.CDLL("libX11.so.6")
    damage = c.CDLL("libXdamage.so.1")

    def bind(fn, result, *parameters):
        fn.restype = result
        fn.argtypes = parameters

    intp = c.POINTER(c.c_int)
    wp = c.POINTER(Window)
    bind(x.XOpenDisplay, Display, c.c_char_p)
    bind(x.XCloseDisplay, c.c_int, Display)
    bind(x.XDefaultRootWindow, Window, Display)
    bind(x.XQueryTree, c.c_int, Display, Window, wp, wp, c.POINTER(wp), c.POINTER(c.c_uint))
    bind(x.XFetchName, c.c_int, Display, Window, c.POINTER(c.c_char_p))
    bind(x.XFree, c.c_int, c.c_void_p)
    bind(x.XSync, c.c_int, Display, c.c_int)
    bind(x.XConnectionNumber, c.c_int, Display)
    bind(x.XPending, c.c_int, Display)
    bind(x.XNextEvent, c.c_int, Display, c.POINTER(Event))
    bind(damage.XDamageQueryExtension, c.c_int, Display, intp, intp)
    bind(damage.XDamageQueryVersion, c.c_int, Display, intp, intp)
    bind(damage.XDamageCreate, c.c_ulong, Display, Window, c.c_int)
    return x, damage


def find_windows(x, display):
    def children(parent):
        root, parent_id = Window(), Window()
        data = c.POINTER(Window)()
        count = c.c_uint()
        if not x.XQueryTree(display, parent, c.byref(root), c.byref(parent_id),
                            c.byref(data), c.byref(count)):
            return []
        try:
            return data[:count.value] if data else []
        finally:
            if data:
                x.XFree(data)

    titles = {b"EleSim", b"Camera Views"}
    found = {}
    level = children(x.XDefaultRootWindow(display))
    # A reparenting window manager can insert a frame or decoration.
    for depth in range(3):
        next_level = []
        for window in level:
            text = c.c_char_p()
            if x.XFetchName(display, window, c.byref(text)):
                try:
                    if text.value in titles:
                        found[window] = text.value.decode()
                finally:
                    x.XFree(text)
            if window not in found and depth < 2:
                next_level.extend(children(window))
        level = next_level
    return found


def record(samples, event):
    area = event.area
    geom = event.geometry
    if not area.width or not area.height:
        return
    full = (area.width >= geom.width and area.height >= geom.height
            and area.x <= 0 and area.y <= 0)
    stamp = int(event.timestamp)
    if samples and samples[-1][0] == stamp:
        prev = samples[-1]
        samples[-1] = stamp, prev[1] or full, prev[2] + 1
    else:
        samples.append((stamp, full, 1))


def summarize(samples, duration):
    gaps = sorted((b[0] - a[0]) % (1 << 32) for a, b in zip(samples, samples[1:]))
    return {
        "redraws": len(samples), "fps": round(len(samples) / duration, 3),
        "full_window_redraws": sum(row[1] for row in samples),
        "rectangles": sum(row[2] for row in samples),
        "intervals_ms": {
            "n": len(gaps),
            "p50": statistics.median(gaps) if gaps else None,
            "p95": gaps[math.ceil(.95 * len(gaps)) - 1] if gaps else None,
            "max": gaps[-1] if gaps else None,
            "over_100ms": sum(gap > 100 for gap in gaps),
        },
    }


def collect(x, damage, display, seconds, ids, raw):
    base, error, major, minor = (c.c_int() for _ in range(4))
    if not (damage.XDamageQueryExtension(display, c.byref(base), c.byref(error))
            and damage.XDamageQueryVersion(display, c.byref(major), c.byref(minor))):
        raise RuntimeError("X DAMAGE extension unavailable")
    windows = {wid: "selected" for wid in ids} if ids else find_windows(x, display)
    if not windows:
        raise RuntimeError("no EleSim or Camera Views X11 window found")
    samples = {wid: [] for wid in windows}
    for wid in windows:
        # XDamageReportRawRectangles emits an event for every update.
        if not damage.XDamageCreate(display, wid, 0):
            raise RuntimeError(f"could not monitor {wid:#x}")
    # Discard the initial full-window damage generated on subscription.
    x.XSync(display, 1)
    fd = x.XConnectionNumber(display)
    event = Event()
    start = time.monotonic()
    wall = time.time()
    deadline = start + seconds
    while True:
        while x.XPending(display):
            x.XNextEvent(display, c.byref(event))
            notice = event.damage
            if notice.type == base.value and notice.drawable in samples:
                record(samples[notice.drawable], notice)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        select.select([fd], [], [], remaining)
    duration = time.monotonic() - start
    results = {}
    for wid, title in windows.items():
        stats = summarize(samples[wid], duration)
        stats["title"] = title
        if raw:
            stats["rows_server_ms_full_rectangles"] = samples[wid]
        results[hex(wid)] = stats
    return {"start_unix_s": wall, "duration_s": duration, "windows": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seconds", nargs="?", type=float, default=30)
    parser.add_argument("--xid", action="append", type=lambda value: int(value, 0),
                        help="specific window ID, may be repeated")
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600:
        parser.error("duration must be in (0, 3600] seconds")
    x, damage = libraries()
    display = x.XOpenDisplay(None)
    if not display:
        parser.error("unable to open the X11 display")
    try:
        report = collect(x, damage, display, args.seconds, args.xid, args.raw)
    except RuntimeError as exc:
        parser.error(str(exc))
    finally:
        x.XCloseDisplay(display)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
