"""Cached map presentation and explicit mapping intents. No sensor access here."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import imgui
import numpy as np

from elesim_protocol import SimulationCommandRequest
from elesim_protocol.environment_artifact import MAX_COLLISION_SHELLS
from elesim_protocol.scene_artifact import MAX_FACES
from elesim_ui.helpers import (
    _color_u32, _draw_line, _draw_rect_filled, _draw_text, _draw_triangle_filled,
    begin_disabled_ui, end_disabled_ui, scaled,
)


_INSPECTION = "lidar_inspection"
_MODES = {"auto": "Auto", "rgbd": "ZED RGB-D", "stereo": "ZED stereo", "lidar": "LiDAR + RGB",
          _INSPECTION: "LiDAR + wrist RGB-D inspection"}
_ICP_MODES = ("auto", "lidar", _INSPECTION)
_ICP_POINTS = (6000, 3072, 1536)
_PHASES = {
    "start": ("idle", "failed", "exported"),
    "pause": ("tracking", "lost"),
    "resume": ("paused",),
    "finish": ("tracking", "paused", "lost"),
    "cancel": ("tracking", "paused", "lost", "optimizing", "ready", "exporting"),
    "export": ("ready",),
}
_BLUE = (.08, .32, .58)
_AMBER = (.68, .32, .04)


def _number(value):
    return type(value) in (int, float) and -1e12 < value < 1e12


def _references(status):
    heading = ("Heading relative to initial Go2 body" if status.get("heading_reference") == "initial_body"
               else "Heading reference unavailable")
    vertical = ("Z aligned with gravity" if status.get("level") == "gravity"
                else "Vertical unverified. Check initial body tilt before placing the map in Sim.")
    return heading, vertical


def _geometry(rows, width, limit):
    """A malformed or oversized preview never drives map projection or drawing."""
    empty = np.empty((0, width))
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= limit:
        return empty
    if any(not isinstance(row, (list, tuple)) or len(row) != width for row in rows):
        return empty
    if not all(_number(x) for row in rows for x in row):
        return empty
    data = np.asarray(rows, float)
    if np.any(abs(data[:, :3]) > 1000):
        return empty
    if width == 6 and (np.any(data[:, 3:] < 0) or np.any(data[:, 3:] > 255)):
        return empty
    return data


def _recoveries(status):
    count = status.get("recoveries")
    return count if type(count) is int and 0 < count < 1e12 else 0


def _path_edges(track, status):
    # Old snapshots have neither field. If breaks are malformed or a
    # recovered path lacks them, show the map and pose without joining it.
    breaks = status.get("path_breaks", ())
    if (not isinstance(breaks, (list, tuple)) or len(breaks) >= len(track)
            or (_recoveries(status) and not breaks)):
        return
    previous = 0
    for index in breaks:
        if type(index) is not int or not previous < index < len(track):
            return
        previous = index
    skip = set(breaks)
    for i, edge in enumerate(zip(track, track[1:]), 1):
        if i not in skip:
            yield edge


def _supports_repeats(status):
    options = status.get("support_options")
    return isinstance(options, list) and options == [1, 3] and all(type(v) is int for v in options)


def _supports_icp_limit(status):
    options = status.get("icp_point_options")
    return (isinstance(options, list) and len(options) == len(_ICP_POINTS)
            and all(type(value) is int and value == expected for value, expected in zip(options, _ICP_POINTS)))


def _endpoint(service):
    name = service.active_endpoint
    descriptor = next((entry for entry in service.available_endpoints
                       if isinstance(entry, dict) and entry.get("endpoint_id") == name), {})
    return name, descriptor.get("instance_id"), descriptor.get("role")


def _different_source(status, context):
    return ((status.get("source") and status["source"] != context[0])
            or (status.get("boot") and status["boot"] != context[1]))


@dataclass(frozen=True)
class _PatchRetry:
    manifest: str
    revision: str
    placement: tuple[float, ...]
    limit: int
    kept: int
    omitted: int
    area: float
    minimum: float


def _collision_budget(status):
    """Return the load blocker and any explicit second-copy offer."""
    keys = ("collision_patches", "collision_limit", "omitted_patch_area_m2",
            "export_placement", "patch_retry")
    if not any(key in status for key in keys):
        return "", None
    total, limit = status.get("collision_patches"), status.get("collision_limit")
    area = status.get("omitted_patch_area_m2", 0.)
    placement = status.get("export_placement")
    positioned = (isinstance(placement, list) and len(placement) == 4
                  and all(_number(x) and abs(x) < 1e6 for x in placement))
    retry = status.get("patch_retry")
    if (type(total) is not int or not 0 < total <= MAX_FACES
            or type(limit) is not int or not 0 < limit <= MAX_COLLISION_SHELLS
            or not _number(area) or area < 0 or ("export_placement" in status and not positioned)
            or (total <= limit and retry is not None)):
        return "Cannot load this map. Invalid collision export details.", None
    if total <= limit:
        return "", None
    reason = f"Cannot load this map. It has {total} collision patches and Sim allows {limit}."
    if (not positioned or area or not isinstance(retry, dict)
            or set(retry) != {"kept_patches", "omitted_patches", "omitted_area_m2", "min_area_m2"}):
        return reason, None
    kept, omitted = retry["kept_patches"], retry["omitted_patches"]
    lost, minimum = retry["omitted_area_m2"], retry["min_area_m2"]
    if (type(kept) is not int or type(omitted) is not int or not 0 < kept <= limit
            or not 0 < omitted <= total or kept + omitted != total
            or not _number(lost) or not _number(minimum) or not 0 < lost <= minimum * omitted):
        return reason, None
    return reason, _PatchRetry(status.get("scene_reference"), status.get("scene_revision"),
                               tuple(map(float, placement)), limit, kept, omitted, lost, minimum)


class SlamPanel:
    """Retain display preferences and correlate responses with their originating boot."""

    def __init__(self, panel):
        self.panel = panel
        self.mode = "auto"
        self.require_repeats = False
        self.icp_points = _ICP_POINTS[0]
        self.pending = None
        self.patch_retry = None
        self.error = ""
        self.context = None
        self.loading = False
        self.placement = [0., 0., 0., 0.]
        self.follow = False
        self.center = None
        self.zoom = 1.

    def refresh(self):
        service = self.panel.service
        context = _endpoint(service)
        if self.context != context:
            self.context = context
            self.mode = "auto"
            self.require_repeats = False
            self.icp_points = _ICP_POINTS[0]
            self.center, self.zoom = None, 1.
            self.error = ""
            self.pending = None
            self.loading = False
            self.placement = [0., 0., 0., 0.]
        if self.pending and time.monotonic() >= self.pending[1]:
            self.pending = None
            self.error = "Mapping request timed out. Check Pilot status before retrying."
        status = service.slam_status
        if not _supports_icp_limit(status) or _different_source(status, context):
            self.icp_points = _ICP_POINTS[0]
        self.patch_retry = None if self._bundle_reason(status) else _collision_budget(status)[1]
        modes = status.get("modes")
        if (isinstance(modes, (list, tuple)) and self.mode not in modes
                and not _different_source(status, context)):
            # Extra wrist depth recording always needs an explicit selection.
            fallback = "auto" if self.mode == _INSPECTION else self.mode
            self.mode = next((m for m in modes if isinstance(m, str) and m in _MODES and m != _INSPECTION),
                             fallback)
        return status

    def blocked(self, status, action):
        if not self.panel.service.session.status.pilot_online:
            return "Pilot offline. Showing the last snapshot."
        if not status:
            return "Waiting for Pilot mapping status."
        if not self.context[0] or not self.context[1]:
            return "Select a live Robot or Sim."
        if _different_source(status, self.context):
            return "The map belongs to a different source or startup. Waiting for a fresh snapshot."
        if self.pending:
            return "Waiting for a reply from Pilot."
        if action == "load":
            return self._load_reason(status)
        if action == "retry":
            reason = self._bundle_reason(status)
            if reason:
                return reason
            if self.patch_retry is None or self.patch_retry != _collision_budget(status)[1]:
                return "No current proposal for a second copy."
            return ""
        if status.get("phase") not in _PHASES.get(action, ()):
            return "Unavailable in this mapping phase."
        modes = status.get("modes")
        if action == "start" and (not isinstance(modes, (list, tuple)) or self.mode not in modes):
            return "No supported sensor input is available."
        if action == "export" and not all(_number(x) for x in self.placement):
            return "Enter finite map coordinates and yaw."
        return ""

    def _bundle_reason(self, status):
        if status.get("phase") != "exported" or not status.get("scene_revision"):
            return "Export the environment before loading it in Sim."
        if (self.context[2] not in ("sim", "robot")
                or not all(isinstance(v, str) and v for v in self.context[:2])
                or (status.get("source"), status.get("boot")) != self.context[:2]):
            return "Waiting for a verified map source."
        try:
            SimulationCommandRequest._arguments("load_scene", {
                "manifest": status.get("scene_reference"), "expected_revision": status["scene_revision"]})
        except ValueError:
            return "Pilot did not provide a valid staged bundle reference and digest."
        return ""

    def _load_reason(self, status):
        reason = self._bundle_reason(status) or _collision_budget(status)[0]
        if reason:
            return reason
        servo = self.panel.servoing
        if self.context[2] == "sim" and (
                getattr(servo.session, "active_sim_id", "") != self.context[0]
                or getattr(servo.session, "active_sim_boot_id", "") != self.context[1]):
            return "Select the same live Sim that supplied this map."
        # Reuse the session, capability, idle and pending-command gates.
        return self._with_bundle(status, servo.reason)

    def _with_bundle(self, status, operation):
        servo = self.panel.servoing
        saved = servo.scene_reference, servo.scene_digest
        try:
            servo.scene_reference = status["scene_reference"]
            servo.scene_digest = status["scene_revision"]
            return operation("load_scene")
        finally:
            servo.scene_reference, servo.scene_digest = saved

    def perform(self, action):
        context, mode, offer = self.context, self.mode, self.patch_retry
        status = self.refresh()
        if context != self.context or mode != self.mode or self.blocked(status, action):
            return False
        if action == "retry" and (offer is None or offer != self.patch_retry):
            return False
        self.error = ""
        self.loading = action == "load"
        if self.loading:
            return self._with_bundle(status, self.panel.servoing.perform)
        request = (action, time.monotonic() + 6.)
        self.pending = request

        def done(value, *, error=False):
            if self.pending is not request:
                return
            self.pending = None
            if _endpoint(self.panel.service) != context:
                return
            if error or value is False:
                self.error = str(value) if error else "Pilot declined the mapping request."

        args = ()
        if action == "start":
            min_scans = 3 if self.require_repeats and _supports_repeats(status) else 1
            args = (self.mode, min_scans) if min_scans == 3 else (self.mode,)
            if (self.mode in _ICP_MODES and _supports_icp_limit(status)
                    and type(self.icp_points) is int and self.icp_points in _ICP_POINTS[1:]):
                args = (self.mode, min_scans, self.icp_points)
        if action == "export":
            args = tuple(float(x) for x in self.placement)
        if action == "retry":
            action = "export"
            args = (*offer.placement, offer.revision)
        try:
            self.panel.service.slam_async(action + "_slam", *args, on_result=done,
                                          on_error=lambda message: done(message, error=True))
        except (ValueError, RuntimeError) as error:
            done(error, error=True)
            return False
        return True


def _button(label, disabled, width=0.):
    token = begin_disabled_ui(disabled)
    if disabled and token is None:
        imgui.push_style_var(imgui.STYLE_ALPHA, imgui.get_style().alpha * .45)
    try:
        return imgui.button(label, width) and not disabled
    finally:
        if disabled and token is None:
            imgui.pop_style_var()
        end_disabled_ui(token)


def _controls(controller, status):
    phase = status.get("phase", "idle")
    if phase in _PHASES["start"]:
        width = max(1., (imgui.get_content_region_available_width() - imgui.get_style().item_spacing.x) / 2)
        modes = status.get("modes")
        for i, (mode, label) in enumerate(_MODES.items()):
            enabled = isinstance(modes, (list, tuple)) and mode in modes
            if mode == _INSPECTION and not enabled:
                continue
            if i % 2:
                imgui.same_line()
            selected = controller.mode == mode and enabled
            if selected:
                imgui.push_style_color(imgui.COLOR_BUTTON, *_BLUE, 1.)
                imgui.push_style_color(imgui.COLOR_TEXT, 1., 1., 1., 1.)
            if _button(label + "##slam-mode", not enabled or bool(controller.pending),
                       -1. if mode == _INSPECTION else width):
                controller.mode = mode
            if selected:
                imgui.pop_style_color(2)
            if not enabled and imgui.is_item_hovered():
                imgui.set_tooltip("This sensor mode is unavailable on the selected source.")
        if controller.mode == "auto" and isinstance(modes, (tuple, list)) and "auto" in modes:
            imgui.text_wrapped("Pilot checks LiDAR first, then ZED RGB-D. The range source stays fixed once mapping starts.")
        elif controller.mode == _INSPECTION and isinstance(modes, (tuple, list)) and _INSPECTION in modes:
            imgui.text_wrapped("Record up to 128 wrist depth frames where LiDAR cannot see, such as inside a duct. "
                               "Export adds verified surfaces for display only. Tracking and collisions use LiDAR.")
        elif controller.mode == "rgbd" and isinstance(modes, (tuple, list)) and "lidar" not in modes:
            imgui.text_wrapped("This source does not advertise LiDAR.")
        if (controller.mode in _ICP_MODES and _supports_icp_limit(status)
                and not controller.blocked(status, "start")):
            imgui.push_item_width(scaled(controller.panel, 110))
            try:
                changed, index = imgui.combo("LiDAR ICP limit##slam", _ICP_POINTS.index(controller.icp_points),
                                             [f"{n:,}" for n in _ICP_POINTS])
            finally:
                imgui.pop_item_width()
            if changed:
                controller.icp_points = _ICP_POINTS[index]
            if imgui.is_item_hovered():
                imgui.set_tooltip("Limits points per scan for LiDAR alignment. Full scans are still recorded.")
        if _supports_repeats(status):
            _, controller.require_repeats = imgui.checkbox(
                "Require 3 frames per cell in final map##slam", controller.require_repeats)
            if controller.require_repeats:
                imgui.text_wrapped("Scan slowly. Surfaces seen only once or twice will be omitted.")
    if phase == "ready":
        imgui.text_wrapped("Place the initial Go2 body origin and heading in the Sim world.")
        for i, label in enumerate(("World X (m)", "World Y (m)", "World Z (m)", "Yaw (deg)")):
            _, controller.placement[i] = imgui.input_float(
                label + "##slam", controller.placement[i], 0., 0., format="%.3f")
    actions = [("start", "Start mapping"), ("pause", "Pause"), ("resume", "Resume"),
               ("finish", "Finish"), ("export", "Export environment"), ("cancel", "Cancel")]
    shown = [item for item in actions if phase in _PHASES[item[0]]]
    for i, (action, label) in enumerate(shown):
        if i and imgui.get_content_region_available_width() > scaled(controller.panel, 250):
            imgui.same_line()
        reason = controller.blocked(status, action)
        if _button(label + "##slam", bool(reason), -1. if len(shown) == 1 else 0.):
            controller.perform(action)
    if shown:
        reason = controller.blocked(status, shown[0][0])
        if reason:
            imgui.text_wrapped(reason)
    if controller.error:
        imgui.text_wrapped(controller.error)


def _map(controller, status, stale):
    panel = controller.panel
    points = _geometry(status.get("points"), 6, 2048)
    path = _geometry(status.get("path"), 3, 512)
    pose = _geometry([status.get("pose")], 4, 1)
    camera = _geometry([status.get("camera_pose")], 4, 1)
    content = np.vstack([data[:, :2] for data in (points, path, pose, camera)])
    if not len(content):
        imgui.text_wrapped("Waiting for a tracked pose and surface observations.")
        return
    if imgui.button("Fit##slam"):
        controller.follow, controller.center, controller.zoom = False, None, 1.
    imgui.same_line()
    _, controller.follow = imgui.checkbox("Follow##slam", controller.follow)
    imgui.same_line()
    if imgui.button("-##slam-zoom"):
        controller.zoom = max(.25, controller.zoom / 1.5)
    imgui.same_line()
    if imgui.button("+##slam-zoom"):
        controller.zoom = min(32., controller.zoom * 1.5)
    width = max(1., imgui.get_content_region_available_width())
    height = scaled(panel, 258)
    left, top = imgui.get_cursor_screen_pos()
    imgui.invisible_button("##slam-pan", width, height)
    low, high = content.min(0), content.max(0)
    scale = .84 * min(width, height) * controller.zoom / max(1., np.max(high - low))
    if controller.follow and len(pose):
        controller.center = pose[0, :2].copy()
    center = controller.center if controller.center is not None else (high + low) * .5
    if imgui.is_item_active() and imgui.is_mouse_dragging(0):
        dx, dy = imgui.get_io().mouse_delta
        controller.follow = False
        controller.center = center = center + np.array([-dx, dy]) / scale
    ox, oy = left + width / 2 - center[0] * scale, top + height / 2 + center[1] * scale

    def project(data):
        return data[:, :2] * [scale, -scale] + [ox, oy]

    draw = imgui.get_window_draw_list()
    draw.push_clip_rect(left, top, left + width, top + height, True)
    try:
        _draw_rect_filled(draw, left, top, left + width, top + height, _color_u32(.05, .09, .14))
        step = 2. ** math.ceil(math.log2(scaled(panel, 35) / scale))
        spacing = step * scale
        grid = _color_u32(.14, .20, .26)
        for x in np.arange(left + (ox-left) % spacing, left + width, spacing):
            _draw_line(draw, x, top, x, top + height, grid)
        for y in np.arange(top + (oy-top) % spacing, top + height, spacing):
            _draw_line(draw, left, y, left + width, y, grid)
        r = scaled(panel, 2.)
        for (x, y), color in zip(project(points), points[:, 3:] / 255):
            if left-r <= x <= left+width+r and top-r <= y <= top+height+r:
                _draw_rect_filled(draw, x-r, y-r, x+r, y+r, _color_u32(*color, .45 if stale else .95))
        track = project(path)
        for a, b in _path_edges(track, status):
            _draw_line(draw, *a, *b, _color_u32(.25, .86, .98), r)
        fov = status.get("camera_hfov_rad")
        if len(camera) and _number(fov) and 0 < fov < math.pi:
            start = project(camera)[0]
            for angle in (camera[0, 3] - fov/2, camera[0, 3] + fov/2):
                end = start + .6 * scale * np.array([math.cos(angle), -math.sin(angle)])
                _draw_line(draw, *start, *end, _color_u32(.84, .91, 1.), r)
        if len(pose):
            p = project(pose)[0]
            heading = r * np.array([math.cos(pose[0, 3]), -math.sin(pose[0, 3])])
            side = heading[::-1] * [-1, 1]
            arrow = (p + 6*heading, p - 3*heading + 3*side, p - 3*heading - 3*side)
            _draw_triangle_filled(draw, arrow, _color_u32(1., .77, .22))
        legend = f"Grid {step:g} m   +X right   +Y up"
        _draw_text(draw, left+6, top+5, _color_u32(.9, .94, 1.), legend)
        if stale:
            _draw_text(draw, left+6, top+height-scaled(panel, 24), _color_u32(1., .7, .2), "LAST KNOWN MAP")
    finally:
        draw.pop_clip_rect()
    if imgui.is_item_hovered():
        x, y = imgui.get_io().mouse_pos
        imgui.set_tooltip(f"X {(x-ox)/scale:.2f} m   Y {(oy-y)/scale:.2f} m\nDrag to pan")
    if len(pose):
        x, y, z, yaw = pose[0]
        imgui.text_wrapped(f"Go2   {x:.2f}, {y:.2f}, {z:.2f} m    Yaw {math.degrees(yaw):.1f} deg")


def _inspection_status(status):
    frames = status.get("inspection_frames")
    label = "Wrist RGB-D inspection"
    if type(frames) is int and 0 <= frames < 1e12:
        label += f"    Depth frames recorded {frames:,}/128"
    imgui.text_wrapped(label)
    if status.get("phase") == "exported":
        faces = status.get("inspection_faces")
        if type(faces) is int and 0 <= faces <= MAX_FACES:
            imgui.text_wrapped(f"Wrist mesh added for display only ({faces:,} faces)." if faces
                               else "No wrist mesh was added.")
        else:
            imgui.text_wrapped("Wrist mesh export status unavailable.")
    elif status.get("phase") != "failed":
        imgui.text_wrapped("Verified wrist surfaces appear only in the exported visual mesh.")
    reason = status.get("inspection_reason")
    if isinstance(reason, str) and reason:
        imgui.text_wrapped(reason[:256])


def draw_slam_panel(panel):
    if not hasattr(panel, "_slam_panel"):
        panel._slam_panel = SlamPanel(panel)
    controller = panel._slam_panel
    status = controller.refresh()
    phase = status.get("phase", "idle")
    mode = _MODES.get(str(status.get("mode")), "Waiting for input")
    link = panel.service.session.status
    online = link.pilot_online
    age = status.get("age_s")
    cached = getattr(link, "last_snapshot_age_s", 0.)
    age = (age + cached if _number(age) and age >= 0 and _number(cached) and cached >= 0 else None)
    stale = (not online or _different_source(status, controller.context)
             or phase in ("lost", "paused", "failed")
             or (phase == "tracking" and (not _number(age) or age > 1.)))
    imgui.text_colored("ENVIRONMENT MAPPING", *_BLUE)
    imgui.text_wrapped(f"{str(phase).capitalize()}   /   {status.get('source') or controller.context[0] or 'No source'}")
    if phase not in ("idle", "failed"):
        imgui.text_wrapped(mode)
        heading, vertical = _references(status)
        imgui.text_wrapped(heading)
        imgui.text_wrapped(vertical)
    else:
        imgui.text_wrapped("Move the base and arm manually while Pilot records the environment.")
    _controls(controller, status)
    if status.get("requested_mode") == "auto" and status.get("selection_reason"):
        imgui.text_wrapped("Auto   /   " + str(status["selection_reason"])[:256])
    if phase != "idle" and status.get("requested_mode") == _INSPECTION and status.get("mode") == "lidar":
        _inspection_status(status)
    if status.get("reason"):
        imgui.text_wrapped(str(status["reason"]))
    if status.get("phase") and phase != "idle":
        imgui.separator()
        if stale:
            imgui.text_colored("Updates paused" if phase == "paused" else "Map is not live", *_AMBER)
        _map(controller, status, stale)
        imgui.text_wrapped(f"Frames {status.get('frames', 0)}    Dropped {status.get('dropped', 0)}"
                           f"    Revision {status.get('revision', 0)}")
        candidates = status.get("loops")
        if type(candidates) is int and 0 <= candidates <= 10000:
            accepted = status.get("accepted_loops")
            if type(accepted) is int and 0 <= accepted <= candidates:
                imgui.text_wrapped(f"Graph accepted {accepted} of {candidates} loop candidates")
            else:
                imgui.text_wrapped(f"Loop candidates {candidates}")
        recoveries = _recoveries(status)
        if recoveries:
            imgui.text_wrapped(f"Verified recoveries {recoveries}. The path during each gap was unobserved.")
        if status.get("mode") == "lidar":
            imgui.text_wrapped(f"Matched photos {status.get('rgb_frames', 0)}"
                               f"    Scans without RGB {status.get('missing_rgb', 0)}")
            limit = status.get("icp_points")
            if type(limit) is int and 60 <= limit <= _ICP_POINTS[0]:
                imgui.text_wrapped(f"LiDAR ICP limit {limit:,} points per scan")
            points, skew = status.get("scan_points"), status.get("pair_skew_ms")
            if type(points) is int and 0 <= points <= 1_000_000:
                scan = f"Scan {points:,} points"
                if status.get("rgb_available") is True and _number(skew) and 0 <= skew <= 10.:
                    scan += f"    Photo offset {skew:.2f} ms"
                imgui.text_wrapped(scan)
            if status.get("rgb_available") is False and phase == "tracking":
                imgui.text_colored("LiDAR tracking without a matched photo", *_AMBER)
        latency = status.get("latency_ms")
        metrics = []
        if _number(age):
            metrics.append(f"Last valid input {age:.2f} s ago")
        if _number(latency) and latency >= 0:
            metrics.append(f"Pilot processing {latency:.0f} ms")
        hz = status.get("tracking_hz")
        if phase in ("tracking", "lost") and _number(hz) and 0 <= hz <= 256 and not stale:
            metrics.append(f"Tracked {hz:.0f} fps")
        usable = status.get("usable_depth_fraction")
        if _number(usable):
            metrics.append(f"Usable depth {usable:.1%}")
        size = status.get("recorded_bytes")
        if type(size) is int and 0 <= size < 2**53:
            metrics.append(f"Sensors {size / (1 << 20):.2f} MiB")
        if metrics:
            imgui.text_wrapped("    ".join(metrics))
        if status.get("min_scans") == 3:
            imgui.text_wrapped("Final map requires 3 frames per cell. Live preview includes single hits.")
    if phase == "exported":
        imgui.separator()
        fraction = status.get("observed_area_fraction")
        if _number(fraction):
            imgui.text_wrapped(f"Textured surface {fraction:.1%}")
        imgui.text_wrapped(str(status.get("scene_reference") or "No bundle reference"))
        if not _collision_budget(status)[0]:
            omitted = status.get("omitted_patch_area_m2")
            if _number(omitted) and omitted > 0:
                imgui.text_wrapped(f"This copy omits {omitted:.4g} m². Small obstacles may be missing. "
                                   "The original export was retained.")
            imgui.text_wrapped("Place the complete bundle in the selected Sim import directory.")
        reason = controller.blocked(status, "load")
        if _button("Load staged environment in Sim##slam", bool(reason), -1.):
            controller.perform("load")
        if reason:
            imgui.text_wrapped(reason)
        offer = controller.patch_retry
        if offer is not None:
            imgui.text_wrapped(f"A second copy would keep {offer.kept} patches and omit {offer.omitted} "
                               f"below {offer.minimum:.4g} m² each ({offer.area:.4g} m² total). "
                               "Small obstacles may be lost. The original export will be retained.")
            if _button("Export reduced copy##slam", bool(controller.blocked(status, "retry")), -1.):
                controller.perform("retry")
        if controller.loading and (panel.servoing.error or panel.servoing.notice):
            imgui.text_wrapped(panel.servoing.error or panel.servoing.notice)
