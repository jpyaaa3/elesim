"""Drive the ordinary SLAM tab in a spawned, headless DDS operator process."""
from __future__ import annotations

from contextlib import ExitStack
import ctypes
import json
import os
from pathlib import Path
import time


_WIDTH, _HEIGHT = 1280, 1440
_MODE = {"lidar": "LiDAR + RGB##slam-mode", "rgbd": "ZED RGB-D##slam-mode"}
_START, _FINISH = "Start mapping##slam", "Finish##slam"
_EXPORT, _REDUCE = "Export environment##slam", "Export reduced copy##slam"


def _graphics(stack, panel):
    import imgui
    from OpenGL import EGL, GL
    from imgui.integrations.opengl import ProgrammablePipelineRenderer

    display = EGL.eglGetDisplay(EGL.EGL_DEFAULT_DISPLAY)
    EGL.eglInitialize(display, ctypes.c_int(), ctypes.c_int())
    stack.callback(EGL.eglTerminate, display)
    config = (EGL.EGLConfig * 1)()
    count = ctypes.c_int()
    attrs = (ctypes.c_int * 13)(
        EGL.EGL_SURFACE_TYPE, EGL.EGL_PBUFFER_BIT, EGL.EGL_RENDERABLE_TYPE, EGL.EGL_OPENGL_BIT,
        EGL.EGL_RED_SIZE, 8, EGL.EGL_GREEN_SIZE, 8, EGL.EGL_BLUE_SIZE, 8, EGL.EGL_ALPHA_SIZE, 8,
        EGL.EGL_NONE)
    EGL.eglChooseConfig(display, attrs, config, 1, count)
    if not count.value:
        raise RuntimeError("no EGL OpenGL pbuffer configuration")
    EGL.eglBindAPI(EGL.EGL_OPENGL_API)
    surface = EGL.eglCreatePbufferSurface(display, config[0], (ctypes.c_int * 5)(
        EGL.EGL_WIDTH, _WIDTH, EGL.EGL_HEIGHT, _HEIGHT, EGL.EGL_NONE))
    stack.callback(EGL.eglDestroySurface, display, surface)
    context = EGL.eglCreateContext(display, config[0], EGL.EGL_NO_CONTEXT,
                                   (ctypes.c_int * 1)(EGL.EGL_NONE))
    stack.callback(EGL.eglDestroyContext, display, context)
    EGL.eglMakeCurrent(display, surface, surface, context)
    stack.callback(EGL.eglMakeCurrent, display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT)
    stack.callback(imgui.destroy_context, imgui.create_context())
    io = imgui.get_io()
    io.ini_file_name = None
    io.display_size = _WIDTH, _HEIGHT
    io.delta_time = 1 / 25
    panel._install_ui_font()
    panel._install_ui_style()
    renderer = ProgrammablePipelineRenderer()
    stack.callback(renderer.shutdown)
    GL.glViewport(0, 0, _WIDTH, _HEIGHT)
    GL.glClearColor(.94, .95, .96, 1.)
    return GL, io, renderer


def _observe(stack, frame):
    """Record actual hit boxes and presentation calls without changing their results."""
    import imgui
    from elesim_ui.panels import slam

    button, draw_map, triangle = slam._button, slam._map, slam._draw_triangle_filled

    def locate(label, disabled, *args):
        pressed = button(label, disabled, *args)
        if not disabled and imgui.is_item_visible():
            a, b = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            frame["centers"][label] = ((a.x + b.x) / 2, (a.y + b.y) / 2)
        if pressed:
            frame["pressed"] = label
        return pressed

    def mapping(controller, status, stale):
        frame["stale"] = bool(stale)
        # ImGui's SLAM child owns the actual on-screen bounds, including UI scale.
        x, y = imgui.get_window_position()
        w, h = imgui.get_window_size()
        frame["panel"] = (max(0, int(x)), max(0, int(y)),
                          min(_WIDTH, int(x + w)), min(_HEIGHT, int(y + h)))
        return draw_map(controller, status, stale)

    def arrow(draw, points, color):
        frame["arrow"] = points
        return triangle(draw, points, color)

    for name, observer in (("_button", locate), ("_map", mapping), ("_draw_triangle_filled", arrow)):
        stack.callback(setattr, slam, name, getattr(slam, name))
        setattr(slam, name, observer)


def _arrow_pixels(gl, triangle, capture):
    import numpy as np

    if triangle is None:
        return 0
    xy = np.asarray(triangle)
    x, y = np.maximum(0, np.floor(xy.min(axis=0)).astype(int))
    right, bottom = np.minimum([_WIDTH, _HEIGHT], np.ceil(xy.max(axis=0)).astype(int))
    if right <= x or bottom <= y:
        return 0
    if capture is None:
        data = gl.glReadPixels(int(x), int(_HEIGHT-bottom), int(right-x), int(bottom-y),
                               gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        rgba = np.frombuffer(data, np.uint8).reshape(-1, 4)
    else:
        rgba = np.frombuffer(capture, np.uint8).reshape(_HEIGHT, _WIDTH, 4)[::-1][y:bottom, x:right]
    rgb = rgba[..., :3].astype(int)
    return int(np.sum(np.max(abs(rgb - [255, 196, 56]), axis=-1) <= 8))


def _save(output, report, captures):
    if not captures:
        return
    import cv2
    import numpy as np

    for label, (draw, pixels, bounds) in captures.items():
        rgba = np.frombuffer(pixels, np.uint8).reshape(_HEIGHT, _WIDTH, 4)[::-1]
        if bounds is not None:
            left, top, right, bottom = bounds
            rgba = rgba[top:bottom, left:right]
        path = output / f"ui-{label}.png"
        if path.exists() or not cv2.imwrite(str(path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)):
            raise OSError(f"could not write new UI capture {path}")
        report["screens"][label] = dict(file=path.name, draw=draw)


def _run(stack, settings, pilot_id, ui_id, source, captures, mode, begin, sent, stop, export, report, icp_points):
    import imgui
    from elesim_ui.control_panel import ControlPanel
    from elesim_ui.operator import RemoteControlService, RemotePanelState
    from elesim_ui.operator_session import OperatorSession
    from elesim_ui.peer_runtime import UiPeerHub

    frame = {}

    class TimedSession(OperatorSession):
        cached = None, None

        def _complete(self, *args, **kwargs):
            with self._lock:
                super()._complete(*args, **kwargs)
                # The normal session clock is sampled before receive. Record
                # decoder completion separately, only on a new snapshot dict.
                if self._last_snapshot_at is not None and self.cached[0] is not self._service:
                    self.cached = self._service, time.monotonic()

    class TimedService(RemoteControlService):
        @property
        def slam_status(self):
            with self.session._lock:
                status = super().slam_status
                if "status" not in frame:
                    # The action handler may re-read the cache on release.
                    # Attribute the draw to the tab's first read instead.
                    service, stamp = self.session.cached
                    frame["cache_time"] = stamp if service is self.session._service else None
                    frame["status"] = status
                return status

    hub = UiPeerHub(endpoint_id=ui_id, settings=settings)
    stack.callback(hub.close)
    session = TimedSession(ui_id=ui_id, pilot_id=pilot_id, peer=hub.channel("operator"))
    stack.callback(session.close)
    state = RemotePanelState(session)
    service = TimedService(session, state)
    panel = ControlPanel(state, service, use_go2=True)
    panel._workspace_tab_request = "SLAM"
    panel._workspace_controls_width = 550.
    gl, io, renderer = _graphics(stack, panel)
    report["renderer"] = gl.glGetString(gl.GL_RENDERER).decode()
    _observe(stack, frame)

    def capture(label):
        if label in captures:
            return
        draw = len(report["draws"]) - 1
        pixels = gl.glReadPixels(0, 0, _WIDTH, _HEIGHT, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE)
        captures[label] = draw, pixels, None
        frame["pixels"] = pixels
        if label == "tracking" and "panel" in frame:
            captures["map"] = draw, pixels, frame["panel"]

    seen, clicked = set(), set()
    pressing = boot = finish_at = original = None
    deadline = time.monotonic() + 60.
    while not stop.is_set():
        if time.monotonic() > deadline:
            raise TimeoutError(f"UI timeout: {session.status}, last draw {report['draws'][-1:]}")
        started = time.monotonic()
        frame.clear()
        frame["centers"] = {}
        service.poll()
        panel._host_state = service.current_host_state()
        panel.sync_offset_drafts()
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        imgui.new_frame()
        panel._draw_controls_window()
        imgui.render()
        renderer.render(imgui.get_draw_data())
        gl.glFinish()
        now = time.monotonic()
        if sent.is_set() and finish_at is None:
            finish_at = now + .45
        if "status" in frame and panel._workspace_tab == "SLAM":
            status = frame["status"]
            controller = panel._slam_panel
            online = session.status.pilot_online
            phase = status.get("phase", "waiting")
            identity = status.get("source"), status.get("boot")
            revision = status.get("revision", 0)
            stale = frame.get("stale", not online)
            key = (*identity, revision, phase, stale)
            row = dict(time=now, cache_time=frame["cache_time"], phase=phase, revision=revision,
                       frames=status.get("frames", 0), source=identity[0], boot=identity[1],
                       recoveries=status.get("recoveries", 0), dropped=status.get("dropped", 0),
                       reason=status.get("reason", ""), tracking_hz=status.get("tracking_hz"),
                       recorded_bytes=status.get("recorded_bytes"), scan_points=status.get("scan_points"),
                       pair_skew_ms=status.get("pair_skew_ms"), accepted_loops=status.get("accepted_loops"),
                       stale=stale, points=len(status.get("points") or []),
                       path=len(status.get("path") or []), arrow_pixels=None)
            report["draws"].append(row)
            valid = (online and identity[0] == source and identity[1]
                     and controller.context[:2] == identity and controller.context[2] in ("sim", "robot"))
            if controller.error or phase == "failed":
                raise RuntimeError(controller.error or status.get("reason") or "SLAM failed")
            if boot and valid and identity[1] != boot:
                raise RuntimeError("source restarted during UI trial")
            target = None
            complete = False
            if pressing:
                if io.mouse_down[0]:
                    io.mouse_down[0] = False
                else:
                    if frame.get("pressed") != pressing:
                        raise RuntimeError(f"ImGui did not activate {pressing}")
                    report["clicks"].append(dict(label=pressing, time=now, xy=list(io.mouse_pos)))
                    clicked.add(pressing)
                    pressing = None
                    io.mouse_pos = (-10., -10.)
            elif valid and len(report["draws"]) >= 3 and not controller.pending:
                boot = identity[1]
                if mode == "off":
                    if phase != "idle":
                        raise RuntimeError("idle baseline entered mapping")
                    capture("idle")
                elif phase == "idle" and _START not in clicked:
                    if _MODE[mode] not in clicked:
                        target = _MODE[mode]
                    elif controller.mode == mode:
                        # Set only the UI draft. The actual Start click must carry
                        # the selection through the service to a separate Pilot.
                        if mode == "lidar" and controller.icp_points != icp_points:
                            if icp_points not in status.get("icp_point_options", ()):
                                raise RuntimeError("requested point limit unavailable")
                            controller.icp_points = icp_points
                        else:
                            target = _START
                elif phase in ("tracking", "lost"):
                    if _START not in clicked or status.get("mode") != mode:
                        raise RuntimeError("unexpected mapping route")
                    if mode == "lidar" and status.get("icp_points") != icp_points:
                        raise RuntimeError("incorrect LiDAR point limit")
                    if phase == "lost" and row["frames"] or phase == "tracking" and row["frames"] >= 10:
                        capture(phase)
                    if finish_at and now >= finish_at and _FINISH not in clicked:
                        target = _FINISH
                elif phase == "ready" and _FINISH in clicked:
                    capture("ready")
                    if not export:
                        complete = True
                    elif _EXPORT not in clicked:
                        target = _EXPORT
                elif phase == "exported" and _EXPORT in clicked:
                    digest = status.get("scene_revision")
                    if _REDUCE not in clicked:
                        original = digest
                        capture("exported")
                        if controller.patch_retry is None:
                            complete = True
                        else:
                            target = _REDUCE
                    elif digest and digest != original:
                        capture("reduced")
                        complete = True
                if not begin.is_set() and (mode == "off" or phase in ("tracking", "lost")):
                    report["begin_time"] = time.monotonic()
                    begin.set()
                    deadline = now + 300.
                if mode == "off" and finish_at and now >= finish_at:
                    complete = True
            if key not in seen:
                row["arrow_pixels"] = _arrow_pixels(gl, frame.get("arrow"), frame.get("pixels"))
                seen.add(key)
            if complete:
                return True
            if target and target in frame["centers"]:
                io.mouse_pos = frame["centers"][target]
                io.mouse_down[0] = True
                pressing = target
        stop.wait(max(0., .04 - (time.monotonic() - started)))
    return False


def run_ui(settings, pilot_id, ui_id, source, output: Path, mode: str, begin, sent, stop, export: bool,
           icp_points=6000):
    """Spawn target. Timing ends at the offscreen GL fence, before PNG encoding."""
    os.environ.update(PYOPENGL_PLATFORM="egl", EGL_PLATFORM="surfaceless", LIBGL_ALWAYS_SOFTWARE="1")
    output = Path(output)
    report = dict(mode=mode, renderer=None, draws=[], clicks=[], screens={}, completed=False)
    captures = {}
    try:
        with ExitStack() as stack:
            # Encode only after the peers are signalled and the UI has closed,
            # including any completed captures from a failed trial.
            stack.callback(_save, output, report, captures)
            try:
                if mode not in ("off", "lidar", "rgbd"):
                    raise ValueError("unknown UI trial mode")
                report["completed"] = _run(
                    stack, settings, pilot_id, ui_id, source, captures, mode, begin, sent, stop, export, report, icp_points)
            finally:
                stop.set()
    except Exception as exc:
        report.update(completed=False, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        with (output / "ui.json").open("x") as handle:
            json.dump(report, handle, allow_nan=False)
