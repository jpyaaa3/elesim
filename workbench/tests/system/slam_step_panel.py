"""Read-only ImGui rendering probe for the headless SLAM step trial.

Pilot's observer publishes a bounded status snapshot, with no operator DDS
session, target selection or authority. The separate measure_slam_ui trial
exercises the operator transport. All GL and PNG work stays in a spawn child.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch


_WIDTH, _HEIGHT = 576, 832
_MAX_DRAWS = 600
_PERIOD = .1


class _Feed:
    """One producer, one overwrite slot. Never wait on a slow or dead reader."""

    def __init__(self, ctx, source, boot):
        if not all(isinstance(v, str) and v and len(v) <= 128 for v in (source, boot)):
            raise ValueError("expected Sim source and boot")
        self.source, self.boot = source, boot
        self._lock = ctx.Lock()
        self._data = ctx.RawArray("B", 256 << 10)
        self._size = ctx.RawValue("I", 0)
        self._stamp = ctx.RawValue("d", 0.)
        self._seq = ctx.RawValue("Q", 0)
        self._due = 0.

    def _check(self, state):
        if (state.get("source"), state.get("boot")) != (self.source, self.boot):
            raise ValueError("unexpected SLAM panel source or boot")

    def submit(self, state):
        self._check(state)
        now = time.perf_counter()
        if (now < self._due or state.get("phase") not in ("tracking", "lost")
                or not state.get("points") or not state.get("path")):
            return False
        if (state.get("mode") != "lidar" or len(state["points"]) > 2048
                or len(state["path"]) > 512):
            raise ValueError("unexpected LiDAR preview")
        packet = json.dumps(state, allow_nan=False, separators=(",", ":")).encode()
        if len(packet) > len(self._data):
            raise ValueError("SLAM preview exceeds panel slot")
        if not self._lock.acquire(False):
            return False
        try:
            memoryview(self._data).cast("B")[:len(packet)] = packet
            self._size.value, self._stamp.value = len(packet), now
            self._seq.value += 1
        finally:
            self._lock.release()
        # Avoid accumulating the Pilot status poll jitter over a full walk.
        self._due = (self._due if now - self._due < _PERIOD else now) + _PERIOD
        return True

    def latest(self, previous):
        if not self._lock.acquire(False):
            return None
        try:
            seq = self._seq.value
            if seq <= previous:
                return None
            stamp = self._stamp.value
            data = bytes(memoryview(self._data).cast("B")[:self._size.value])
        finally:
            self._lock.release()
        state = json.loads(data)
        self._check(state)
        return seq, stamp, state


def _render(stack, output, feed, ready, stop, report):
    import cv2
    import imgui
    import numpy as np
    from elesim_ui.control_panel import ControlPanel
    from elesim_ui.operator import RemoteControlService, RemotePanelState
    from elesim_ui.panels import slam
    from elesim_ui.workspace import _draw_controls
    from workbench.tests.system.slam_ui_driver import _arrow_pixels, _graphics, _observe
    from workbench.tests.system.slam_ui_driver import _HEIGHT as canvas_height

    cv2.setNumThreads(1)
    defaults = {}
    services = dict(active_endpoint=feed.source, available_endpoints=[
        dict(endpoint_id=feed.source, instance_id=feed.boot, role="sim")])
    # Only implement the UI's snapshot readers. There is no submit method,
    # DDS peer, control lease, or simulated motion state.
    cache = SimpleNamespace(state_value=defaults.get, seed_state=defaults.update,
                            service_value=services.get,
                            status=SimpleNamespace(pilot_online=False, last_snapshot_age_s=0.))
    state = RemotePanelState(cache)
    panel = ControlPanel(state, RemoteControlService(cache, state), use_go2=True)
    panel._workspace_tab_request = "SLAM"
    gl, io, renderer = _graphics(stack, panel)
    report["renderer"] = gl.glGetString(gl.GL_RENDERER).decode()
    frame = {}
    _observe(stack, frame)
    edges = slam._path_edges

    def observe_path(track, status):
        for a, b in edges(track, status):
            frame["path_edges"] += 1
            yield a, b

    stack.enter_context(patch.object(slam, "_path_edges", observe_path))

    def draw():
        frame.clear()
        frame.update(centers={}, path_edges=0)
        io.delta_time = _PERIOD
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        imgui.new_frame()
        imgui.set_next_window_position(0., 0.)
        imgui.set_next_window_size(_WIDTH, _HEIGHT)
        imgui.begin("EleSim  /  Rendering only", flags=imgui.WINDOW_NO_COLLAPSE)
        try:
            _draw_controls(panel, 0., 0.)
        finally:
            imgui.end()
        imgui.render()
        renderer.render(imgui.get_draw_data())
        gl.glFinish()
        return time.perf_counter()

    # Tab selection and font upload happen before the Sim timing window.
    for _ in range(3):
        draw()
    if panel._workspace_tab != "SLAM":
        raise RuntimeError("SLAM tab did not open")
    ready.set()
    previous = 0
    rows = report["draws"]
    while len(rows) < _MAX_DRAWS:
        item = feed.latest(previous)
        if item is None:
            if stop.wait(.01):
                break
            continue
        seq, sampled, status = item
        services["slam_status"] = status
        age = time.perf_counter() - sampled
        cache.status.pilot_online = age <= 1.
        cache.status.last_snapshot_age_s = age
        end = draw()
        controller = panel._slam_panel
        if (controller.context != (feed.source, feed.boot, "sim") or controller.error
                or frame.get("pressed") or "panel" not in frame):
            raise RuntimeError(controller.error or "unexpected SLAM tab state")
        raw = gl.glReadPixels(0, canvas_height-_HEIGHT, _WIDTH, _HEIGHT, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        rgba = np.frombuffer(raw, np.uint8).reshape(_HEIGHT, _WIDTH, 4)[::-1]
        image = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
        # The tab draws the path cyan and the body arrow amber. Short paths
        # may be occluded by the arrow, so record segments and pixels separately.
        cyan = cv2.countNonZero(cv2.inRange(image, (242, 211, 56), (255, 227, 72)))
        arrow = _arrow_pixels(gl, frame.get("arrow"), None)
        name = f"ui-{len(rows):04d}.png"
        if not cv2.imwrite(str(output/name), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"failed to save {name}")
        rows.append(dict(file=name, t=end, sample_t=sampled, seq=seq, skipped=seq-previous-1,
                         source=status["source"], boot=status["boot"], phase=status["phase"],
                         frames=status["frames"], revision=status["revision"], stale=frame["stale"],
                         points=len(status["points"]), path=len(status["path"]),
                         path_edges=frame["path_edges"], path_pixels=cyan, arrow_pixels=arrow))
        previous = seq
        if stop.is_set():
            break
    report["capped"] = len(rows) == _MAX_DRAWS


def _worker(output, feed, ready, stop):
    # The Sim may explicitly bind its cameras to NVIDIA EGL. Override that
    # binding only in this child for the independent software UI framebuffer.
    os.environ.pop("__EGL_VENDOR_LIBRARY_FILENAMES", None)
    os.environ.pop("EGL_DEVICE_ID", None)
    os.environ.update(PYOPENGL_PLATFORM="egl", EGL_PLATFORM="surfaceless",
                      LIBGL_ALWAYS_SOFTWARE="1", LP_NUM_THREADS="1")
    report = dict(scope="rendering-only", source=feed.source, boot=feed.boot, width=_WIDTH,
                  height=_HEIGHT, renderer=None, completed=False, draws=[])
    try:
        with ExitStack() as stack:
            _render(stack, output, feed, ready, stop, report)
        report["completed"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"[:512]
        raise
    finally:
        with (output/"report.json").open("x") as stream:
            json.dump(report, stream, allow_nan=False, indent=2)


def _summary(report, stamps):
    start, end = (row["t"] for row in stamps["on"])
    rows = [r for r in report["draws"] if start <= r["t"] < end]
    if not report["completed"] or any((r["source"], r["boot"]) != (
            report["source"], report["boot"]) for r in rows):
        raise RuntimeError("incomplete or mismatched SLAM panel trial")
    live = [r for r in rows if r["phase"] == "tracking" and not r["stale"]
            and r["points"] and r["path_edges"] and r["arrow_pixels"]]
    revisions = len({r["revision"] for r in live})
    if revisions < 2:
        raise AssertionError("expected a changing live map, path and Go2 arrow")
    return dict(scope=report["scope"], report="panel/report.json", renderer=report["renderer"],
                draws=len(rows), live=len(live), revisions=revisions, hz=len(rows)/(end-start),
                visible_paths=sum(r["path_pixels"] > 0 for r in live), capped=report["capped"])


class Panel:
    """Parent-owned context manager. Pass only feed to the Pilot observer."""

    def __init__(self, ctx, output, source, boot):
        self.output = Path(output)/"panel"
        self.feed = _Feed(ctx, source, boot)
        self.ready, self.stop = ctx.Event(), ctx.Event()
        self.child = ctx.Process(target=_worker, name="slam-panel",
                                 args=(self.output, self.feed, self.ready, self.stop))

    def __enter__(self):
        self.output.mkdir()
        self.child.start()
        try:
            deadline = time.monotonic() + 30.
            while not self.ready.wait(.05):
                if self.child.exitcode is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"SLAM panel failed to start (exit {self.child.exitcode})")
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        self.stop.set()
        self.child.join(5.)
        if self.child.is_alive():
            self.child.terminate()
            self.child.join(2.)

    def __exit__(self, *exc):
        self.close()

    def report(self, stamps):
        self.close()
        if self.child.exitcode != 0:
            raise RuntimeError(f"SLAM panel failed (exit {self.child.exitcode})")
        report = json.loads((self.output/"report.json").read_text())
        if (report["source"], report["boot"]) != (self.feed.source, self.feed.boot):
            raise RuntimeError("unexpected SLAM panel report identity")
        return _summary(report, stamps)
