from __future__ import annotations

import math
import time

import glfw
import imgui

from elesim_protocol import CAPABILITY_GO2_SIT
from elesim_ui.theme import BUTTON_GRAY, TOGGLE_YELLOW
from elesim_ui.helpers import (
    _button,
    _color_u32,
    _draw_line,
    _draw_rect_filled,
    _draw_text,
    _draw_triangle_filled,
    _imgui_scale,
    _xy,
    panel_header,
    scaled,
    ui_scale,
)


_PAD_MIN_CELL_W = 36.0
_PAD_MAX_CELL_W = 56.0
_SHAPE_ROUNDING = 6.0


def _calc_text_size(text: str) -> tuple[float, float]:
    calc = getattr(imgui, "calc_text_size", None)
    if callable(calc):
        return _xy(calc(str(text)))
    scale = _imgui_scale()
    return float(len(str(text)) * 8.0 * scale), 14.0 * scale


def _style_spacing_x() -> float:
    style = getattr(imgui, "get_style", lambda: None)()
    spacing = getattr(style, "item_spacing", None)
    if spacing is None:
        return 8.0 * _imgui_scale()
    if hasattr(spacing, "x"):
        return float(spacing.x)
    return float(spacing[0])


def _center_next_item(item_width: float, available_width: float) -> None:
    get_x = getattr(imgui, "get_cursor_pos_x", None)
    set_x = getattr(imgui, "set_cursor_pos_x", None)
    if not callable(get_x) or not callable(set_x):
        return
    offset = max(0.0, (float(available_width) - float(item_width)) * 0.5)
    set_x(float(get_x()) + offset)


def _draw_circle_filled(draw_list, x: float, y: float, radius: float, color: int) -> None:
    for args in (
        ((x, y), radius, color, 28),
        (x, y, radius, color, 28),
        ((x, y), radius, color),
        (x, y, radius, color),
    ):
        try:
            draw_list.add_circle_filled(*args)
            return
        except TypeError:
            continue


def _draw_stroked_polyline(
    draw_list,
    points: list[tuple[float, float]],
    color: int,
    thickness: float,
    *,
    cap_first: bool = True,
    cap_last: bool = True,
) -> None:
    radius = max(1.0, float(thickness) * 0.5)
    for p1, p2 in zip(points, points[1:]):
        _draw_line(draw_list, p1[0], p1[1], p2[0], p2[1], color, thickness)
    cap_points = points
    if not cap_first:
        cap_points = cap_points[1:]
    if not cap_last:
        cap_points = cap_points[:-1]
    for px, py in cap_points:
        _draw_circle_filled(draw_list, px, py, radius, color)


def _draw_arrow_head(
    draw_list,
    tip: tuple[float, float],
    prev: tuple[float, float],
    color: int,
    size: float,
    extension: float = 0.0,
) -> None:
    dx = tip[0] - prev[0]
    dy = tip[1] - prev[1]
    length = math.hypot(dx, dy)
    if length <= 0.001:
        return

    ux = dx / length
    uy = dy / length
    nx = -uy
    ny = ux
    head_len = size * 0.28
    head_width = size * 0.24
    tip = (tip[0] + ux * float(extension), tip[1] + uy * float(extension))
    base = (tip[0] - ux * head_len, tip[1] - uy * head_len)
    left = (base[0] + nx * head_width * 0.5, base[1] + ny * head_width * 0.5)
    right = (base[0] - nx * head_width * 0.5, base[1] - ny * head_width * 0.5)
    _draw_triangle_filled(draw_list, (tip, left, right), color)


def _draw_centered_text(draw_list, x: float, y: float, color: int, text: str) -> None:
    tw, th = _calc_text_size(str(text))
    _draw_text(draw_list, float(x) - tw * 0.5, float(y) - th * 0.5, color, str(text))


def _draw_space_symbol(draw_list, cx: float, cy: float, size: float, color: int, *, width: float | None = None) -> None:
    width = float(width) if width is not None else float(size) * 0.34
    height = float(size) * 0.10
    thickness = max(1.2, float(size) * 0.045)
    left = float(cx) - width * 0.5
    right = float(cx) + width * 0.5
    top = float(cy) - height * 0.5
    bottom = float(cy) + height * 0.5
    half = thickness * 0.5
    _draw_rect_filled(draw_list, left - half, top, left + half, bottom + half, color, 0.0)
    _draw_rect_filled(draw_list, left - half, bottom - half, right + half, bottom + half, color, 0.0)
    _draw_rect_filled(draw_list, right - half, top, right + half, bottom + half, color, 0.0)


def _draw_turn_arrow(draw_list, x: float, y: float, size: float, *, direction: str, color: int) -> None:
    cx = x + size * 0.5
    cy = y + size * 0.52
    radius = size * 0.32
    thickness = size * 0.095

    if direction == "left":
        start_deg, end_deg = 60.0, 300.0
    else:
        start_deg, end_deg = 120.0, -120.0

    points = []
    for i in range(57):
        t = i / 56.0
        a = math.radians(start_deg + (end_deg - start_deg) * t)
        points.append((cx + math.cos(a) * radius, cy + math.sin(a) * radius))

    _draw_stroked_polyline(draw_list, points, color, thickness, cap_first=False)

    tip = points[0]
    _draw_arrow_head(draw_list, tip, points[1], color, size, extension=thickness * 2.0)


def _draw_pad_icon(draw_list, kind, x, y, size, fg, bg):
    # Icon coordinates use the 56 px key as the reference at every UI scale.
    scale = size / 56.0

    def point(u, v):
        return x + u * scale, y + v * scale

    if kind == "ctrl":
        # Separate circular caps can land half a pixel off ImGui's line centres.
        cx, cy = point(28, 23)
        half = max(1, round(scale))
        for sign in (-1, 1):
            bar = cx + sign * round(16 * scale)
            _draw_rect_filled(draw_list, bar - half, cy - 10 * scale,
                              bar + half, cy + 10 * scale, fg)
            tip = cx + sign * 11 * scale
            wing = cx + sign * 5 * scale
            draw_list.path_line_to(wing, cy - 6 * scale)
            draw_list.path_line_to(tip, cy)
            draw_list.path_line_to(wing, cy + 6 * scale)
            draw_list.path_stroke(fg, 0, 2 * scale)
        _draw_rect_filled(draw_list, cx - 11 * scale, cy - half,
                          cx + 11 * scale, cy + half, fg)
        return

    sitting = kind == "sit"
    hip = (14, 23) if sitting else (17, 21)
    angle = -math.pi / 6 if sitting else 0.0
    cos, sin = math.cos(angle), math.sin(angle)

    def body(u, v):
        return hip[0] + u * cos - v * sin, hip[1] + u * sin + v * cos

    shoulder = body(22, 0)
    knees = ((27, 28), (35, 23.7)) if sitting else ((24.5, 30), (31.5, 30))
    ground = 34 if sitting else 30
    for joint, knee, sign in zip((hip, shoulder), knees, (-1, 1)):
        # Intersect the ground with a circle of radius one upper leg about the knee.
        length = math.dist(joint, knee)
        reach = math.sqrt(length**2 - (ground - knee[1])**2)
        foot = (knee[0] + sign * reach, ground)
        _draw_stroked_polyline(draw_list, [point(*p) for p in (joint, knee, foot)], fg, 3.6 * scale)

    # Both poses share the same rounded body and front sensor, rotated about the hip.
    for left, top, right, bottom, radius in ((-6, -5, 28, 4, 3), (26, -3, 30, 2, 1)):
        corners = ((right - radius, top + radius), (right - radius, bottom - radius),
                   (left + radius, bottom - radius), (left + radius, top + radius))
        for i, corner in enumerate(corners):
            start = angle + (i - 1) * math.pi / 2
            draw_list.path_arc_to(*point(*body(*corner)), radius * scale, start, start + math.pi / 2, 4)
        draw_list.path_fill_convex(fg)
    for joint in (hip, shoulder):
        _draw_circle_filled(draw_list, *point(*joint), 2 * scale, bg)


def _shape_button(
    panel,
    kind: str,
    widget_id: str,
    size: float,
    *,
    text: str = "",
    force_active: bool = False,
    enabled: bool = True,
    selected: bool = False,
) -> tuple[bool, bool]:
    enabled = enabled and getattr(panel, "_go2_sport_enabled", True)
    if not callable(getattr(imgui, "invisible_button", None)) or not callable(getattr(imgui, "get_window_draw_list", None)):
        clicked = bool(imgui.button(text or kind, float(size), float(size)))
        return enabled and clicked, enabled and (bool(imgui.is_item_active()) or force_active)

    x, y = _xy(imgui.get_cursor_screen_pos())
    clicked = bool(imgui.invisible_button(f"##{widget_id}", float(size), float(size)))
    active = bool(imgui.is_item_active()) or bool(force_active)
    hovered = bool(getattr(imgui, "is_item_hovered", lambda: False)())
    draw_list = imgui.get_window_draw_list()

    if selected:
        base = TOGGLE_YELLOW
        hover = (0.89, 0.77, 0.37)
        down = (0.82, 0.70, 0.30)
        glyph = text
    elif kind in ("stop", "ctrl", "toggle_pose", "sit"):
        base = BUTTON_GRAY
        hover = (0.85, 0.86, 0.89)
        down = (0.78, 0.80, 0.84)
        glyph = text or ("STOP" if kind == "stop" else "Ctrl")
    else:
        base = (0.86, 0.90, 0.95)
        hover = (0.78, 0.86, 0.98)
        down = (0.66, 0.78, 0.96)
        glyph = text

    if not enabled:
        clicked = active = hovered = False
    fill = down if active else hover if hovered else base
    fg = _color_u32(0.12, 0.14, 0.17, 1.0 if enabled else 0.45)
    bg = _color_u32(*fill, 1.0)
    _draw_rect_filled(draw_list, x, y, x + size, y + size, bg, scaled(panel, _SHAPE_ROUNDING))
    cutout = bg

    cx = x + size * 0.5
    cy = y + size * 0.5
    pad = size * 0.24
    if kind == "up":
        _draw_triangle_filled(draw_list, ((cx, y + pad), (x + size - pad, y + size - pad), (x + pad, y + size - pad)), fg)
        _draw_centered_text(draw_list, cx, y + size * 0.60, cutout, "W")
    elif kind == "down":
        _draw_triangle_filled(draw_list, ((x + pad, y + pad), (x + size - pad, y + pad), (cx, y + size - pad)), fg)
        _draw_centered_text(draw_list, cx, y + size * 0.40, cutout, "S")
    elif kind == "left":
        _draw_triangle_filled(draw_list, ((x + pad, cy), (x + size - pad, y + pad), (x + size - pad, y + size - pad)), fg)
        _draw_centered_text(draw_list, x + size * 0.60, cy, cutout, "A")
    elif kind == "right":
        _draw_triangle_filled(draw_list, ((x + pad, y + pad), (x + size - pad, cy), (x + pad, y + size - pad)), fg)
        _draw_centered_text(draw_list, x + size * 0.40, cy, cutout, "D")
    elif kind in ("turn_left", "turn_right"):
        _draw_turn_arrow(draw_list, x, y, size, direction="left" if kind == "turn_left" else "right", color=fg)
        _draw_centered_text(draw_list, cx, cy, fg, "Q" if kind == "turn_left" else "E")
    elif kind == "stop":
        _draw_centered_text(draw_list, cx, y + size * 0.42, fg, glyph)
        glyph_w, _ = _calc_text_size(glyph)
        _draw_space_symbol(draw_list, cx, y + size * 0.64, size, fg, width=glyph_w)
    elif kind in ("ctrl", "toggle_pose", "sit"):
        _draw_pad_icon(draw_list, kind, x, y, size, fg, bg)
        _draw_centered_text(draw_list, cx, y + size * 0.78, fg, glyph)
    else:
        tw, th = _calc_text_size(glyph)
        _draw_text(draw_list, cx - tw * 0.5, cy - th * 0.5, fg, glyph)

    return clicked, active


def _send_go2_velocity(
    panel,
    *,
    vx: float,
    vy: float,
    wz: float,
    force: bool = False,
    shift: str | None = None,
) -> bool:
    """Send teleop at a bounded cadence instead of once per ImGui frame.

    The Robot deadman only needs a modest keep-alive rate.  Rendering at
    display refresh (often 60--144 Hz) used to enqueue one DDS request for
    every frame, which competed with snapshots and made the UI feel sticky.
    ``force`` is reserved for the first command and the stop edge so a safety
    transition is never delayed by the rate limiter.
    """

    now = time.monotonic()
    period = max(
        0.01,
        float(getattr(panel, "_go2_send_period_s", 1.0 / 20.0)),
    )
    last = float(getattr(panel, "_go2_last_command_at", 0.0))
    if not force and now - last < period:
        return False
    panel.service.send_go2_velocity(
        vx=float(vx),
        vy=float(vy),
        wz=float(wz),
        **({"shift":shift} if shift else {}),
    )
    panel._go2_last_command_at = now
    return True


def _stop_go2(panel) -> None:
    panel._go2_ctrl_latched = False
    # Holding SPACE used to submit a zero command every render frame.  One
    # forced stop is sufficient; the next non-zero command starts a new
    # deadman interval and clears this edge marker.
    if not bool(getattr(panel, "_go2_stop_sent", False)) or bool(
        getattr(panel, "_go2_was_active", False)
    ):
        _send_go2_velocity(panel, vx=0.0, vy=0.0, wz=0.0, force=True)
    panel._go2_was_active = False
    panel._go2_stop_sent = True


def _respawn_blocks_teleop(panel, *, active: bool, key_stop: bool) -> bool:
    if not bool(getattr(panel, "_go2_respawn_blocked", False)):
        return False
    if active or key_stop:
        # Require held keys and pad buttons to be released before another
        # motion command can leave the UI after respawn.
        panel._go2_was_active = False
        panel._go2_stop_sent = True
        return True
    panel._go2_respawn_blocked = False
    return False


def _keyboard_teleop_enabled(panel) -> bool:
    window = getattr(panel, "_glfw_window", None)
    if window is None:
        return False
    try:
        if glfw.get_window_attrib(window, glfw.FOCUSED) != glfw.TRUE:
            return False
    except Exception:
        return False
    try:
        io = imgui.get_io()
        if bool(getattr(io, "want_text_input", False)):
            return False
    except Exception:
        pass
    return True


def _key_down(panel, key: int) -> bool:
    # GLFW keeps key state locally. Querying window focus can require a
    # round trip to the display server for every key, even while idle.
    try:
        window = getattr(panel, "_glfw_window", None)
        if window is None or glfw.get_key(window, int(key)) != glfw.PRESS:
            return False
    except Exception:
        return False
    return _keyboard_teleop_enabled(panel)


def _draw_pad_buttons(panel, width, held, key_ctrl, supports_sit, last_pose):
    spacing = _style_spacing_x()
    cell = max(scaled(panel, _PAD_MIN_CELL_W),
               min(scaled(panel, _PAD_MAX_CELL_W), (width - spacing * 4) / 5))

    def direction(key, kind, widget_id):
        _, active = _shape_button(panel, kind, widget_id, cell, force_active=key in held)
        if active:
            held.add(key)

    _center_next_item(cell * 5 + spacing * 4, width)
    imgui.begin_group()
    imgui.dummy(cell, cell)
    imgui.same_line()
    imgui.dummy(cell, cell)
    imgui.same_line()
    direction(glfw.KEY_W, "up", "go2_forward_shape")
    imgui.same_line()
    imgui.dummy(cell, cell)
    imgui.same_line()
    imgui.dummy(cell, cell)

    direction(glfw.KEY_Q, "turn_left", "go2_turn_left_shape")
    imgui.same_line()
    direction(glfw.KEY_A, "left", "go2_left_shape")
    imgui.same_line()
    clicked, active = _shape_button(panel, "stop", "go2_stop_shape", cell,
                                    force_active=glfw.KEY_SPACE in held)
    if clicked or active:
        held.add(glfw.KEY_SPACE)
    imgui.same_line()
    direction(glfw.KEY_D, "right", "go2_right_shape")
    imgui.same_line()
    direction(glfw.KEY_E, "turn_right", "go2_turn_right_shape")

    if getattr(panel, "_go2_sport_only", False):
        imgui.dummy(cell, cell)
    else:
        # A mouse can only hold one button. Arm Ctrl until the next movement ends.
        latched = getattr(panel, "_go2_ctrl_latched", False)
        ctrl_clicked, _ = _shape_button(panel, "ctrl", "go2_ctrl_shape", cell, force_active=key_ctrl or latched)
        if ctrl_clicked and not key_ctrl:
            panel._go2_ctrl_latched = not latched
    imgui.same_line()
    imgui.dummy(cell, cell)
    imgui.same_line()
    direction(glfw.KEY_S, "down", "go2_back_shape")
    imgui.same_line()
    click_c, _ = _shape_button(panel, "toggle_pose", "go2_c_shape", cell, text="C",
                               force_active=glfw.KEY_C in held and not key_ctrl, selected=last_pose == "stand_down")
    imgui.same_line()
    click_z, _ = _shape_button(panel, "sit", "go2_z_shape", cell, text="Z",
                               force_active=glfw.KEY_Z in held and not key_ctrl, enabled=supports_sit,
                               selected=last_pose == "sit_down")
    imgui.end_group()
    return click_c, click_z


_MOVE_KEYS = (glfw.KEY_W, glfw.KEY_S, glfw.KEY_A, glfw.KEY_D, glfw.KEY_Q, glfw.KEY_E)


def update_go2_input(panel, width: float | None = None) -> bool:
    """Merge keyboard input with the optional visible pad exactly once per frame."""
    if getattr(getattr(panel, '_host_state', None), 'go2_controller_fault', ''):
        _stop_go2(panel)
        return False
    held = {key for key in (*_MOVE_KEYS, glfw.KEY_SPACE, glfw.KEY_C, glfw.KEY_Z)
            if _key_down(panel, key)}
    key_ctrl = _key_down(panel, glfw.KEY_LEFT_CONTROL) or _key_down(panel, glfw.KEY_RIGHT_CONTROL)
    if width is None or getattr(panel, "_go2_respawn_blocked", False) or key_ctrl:
        panel._go2_ctrl_latched = False
    key_c, key_z = glfw.KEY_C in held, glfw.KEY_Z in held
    supports_sit = _target_supports(panel, CAPABILITY_GO2_SIT)
    last_target, last_pose = getattr(panel, "_go2_last_pose", (None, ""))
    if panel.service.active_endpoint != last_target:
        last_pose = getattr(getattr(panel, "_host_state", None), "go2_sport_pose", "")
    click_c = click_z = False
    if width is not None:
        click_c, click_z = _draw_pad_buttons(panel, width, held, key_ctrl, supports_sit, last_pose)
    key_stop = glfw.KEY_SPACE in held
    active = not held.isdisjoint(_MOVE_KEYS)

    # Consume edges even when blocked so a held key cannot trigger a delayed pose.
    prev_c, prev_z = getattr(panel, "_go2_pose_keys", (False, False))
    panel._go2_pose_keys = (key_c, key_z)
    if getattr(panel, "_go2_sport_only", False):
        # Never translate a shortcut or the release of its modifier into a walk.
        panel._go2_ctrl_latched = False
        if not panel._go2_sport_enabled or key_ctrl:
            if panel._go2_was_active:
                _stop_go2(panel)
            panel._go2_respawn_blocked = True
            return False
    toggle = click_c or (key_c and not prev_c and not key_ctrl)
    sit = supports_sit and (click_z or (key_z and not prev_z and not key_ctrl))
    blocked = getattr(panel, "_go2_respawn_blocked", False)

    if _respawn_blocks_teleop(panel, active=active, key_stop=key_stop):
        return False

    ctrl = key_ctrl or getattr(panel, "_go2_ctrl_latched", False)
    # Releasing Ctrl before the direction must never turn a small shift into a walk.
    released_ctrl = getattr(panel, "_go2_ctrl_active", False) and not ctrl
    panel._go2_ctrl_active = active and ctrl
    if key_stop or released_ctrl:
        _stop_go2(panel)
        panel._go2_respawn_blocked = active
        return False
    if not blocked and toggle != sit:
        requested = "sit_down" if sit else "stand_down"
        _send_posture(panel, "stand_up" if last_pose == requested else requested)
        panel._go2_respawn_blocked = active
        return False
    if active:
        # Send the first command of a new deadman interval immediately even
        # if the one-shot stop was emitted on the previous frame.
        vx = ((glfw.KEY_W in held) - (glfw.KEY_S in held)) * panel._go2_teleop_vx_mps
        vy = ((glfw.KEY_A in held) - (glfw.KEY_D in held)) * panel._go2_teleop_vy_mps
        wz = ((glfw.KEY_Q in held) - (glfw.KEY_E in held)) * panel._go2_teleop_wz_radps
        shift = None
        if ctrl:
            if bool(vx) != bool(vy) and not wz:
                shift = ("forward" if vx>0 else "backward") if vx else ("left" if vy>0 else "right")
            vx = vy = wz = 0.
        first_active = bool(getattr(panel, "_go2_stop_sent", False))
        _send_go2_velocity(
            panel,
            vx=float(vx),
            vy=float(vy),
            wz=float(wz),
            force=first_active,
            **({"shift":shift} if shift else {}),
        )
        panel._go2_was_active = True
        panel._go2_stop_sent = False
    elif panel._go2_was_active:
        _stop_go2(panel)
    return active


def _target_supports(panel, capability: str) -> bool:
    target = panel.service.active_endpoint
    return any(
        descriptor.get("endpoint_id") == target
        and capability in descriptor.get("capabilities", ())
        for descriptor in panel.service.available_endpoints
    )


def _send_posture(panel, pose: str) -> None:
    if getattr(panel, "_go2_sport_only", False) and not panel._go2_sport_enabled:
        return
    if panel.service.send_go2_sport_pose(pose=pose) is False:
        return
    panel._go2_was_active = False
    panel._go2_stop_sent = True
    panel._go2_ctrl_active = False
    panel._go2_ctrl_latched = False
    panel._go2_last_pose = (panel.service.active_endpoint, pose)


def _draw_posture(panel, width: float) -> None:
    supports_sit = _target_supports(panel, CAPABILITY_GO2_SIT)
    unlocked = getattr(panel, "_go2_sport_enabled", True)
    buttons = (
        ("Stand", "stand_up", unlocked),
        ("Lie", "stand_down", unlocked),
        ("Sit", "sit_down", unlocked and supports_sit),
    )
    available = width - (len(buttons) - 1) * _style_spacing_x()
    button_width = min(160.0, available / len(buttons) / ui_scale(panel))
    for index, (label, pose, enabled) in enumerate(buttons):
        if index:
            imgui.same_line()
        if not enabled:
            imgui.push_style_var(imgui.STYLE_ALPHA, imgui.get_style().alpha * 0.45)
        try:
            clicked = _button(panel, f"{label}##go2_{pose}", button_width)
        finally:
            if not enabled:
                imgui.pop_style_var()
        if enabled and clicked:
            _send_posture(panel, pose)


def draw_go2_panel(panel) -> None:
    if not panel._use_go2:
        if bool(getattr(panel, "_go2_was_active", False)):
            _stop_go2(panel)
        return
    if not panel._go2_header_init_open:
        cond = getattr(imgui, "ONCE", getattr(imgui, "FIRST_USE_EVER", 1))
        imgui.set_next_item_open(True, cond)
        panel._go2_header_init_open = True
    if not panel_header("GO2 Locomotion", visible=True)[0]:
        update_go2_input(panel)
        return

    width = max(scaled(panel, 220.0), float(imgui.get_content_region_available_width()))
    fault = str(getattr(getattr(panel, '_host_state', None), 'go2_controller_fault', ''))
    if fault:
        imgui.text_colored('GO2 controller stopped', 1., .3, .3)
        imgui.text_wrapped(fault)
        imgui.text_disabled('Reset simulation before retrying locomotion.')
    update_go2_input(panel, width)
    _draw_posture(panel, width)
