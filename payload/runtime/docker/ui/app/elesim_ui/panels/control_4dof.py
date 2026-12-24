from __future__ import annotations

import glfw
import imgui

import elesim_protocol.messages as proto
from elesim_ui.theme import TOGGLE_YELLOW
from elesim_ui.helpers import begin_disabled_ui, end_disabled_ui, panel_header, scaled, toggle_switch


_CONTROL_LABEL_W = 66.0
_COMMAND_LABEL_W = 96.0
_OFFSET_INPUT_W = 62.0
_ROW_GAP_W = 10.0
_MIN_SLIDER_W = 132.0
_OFFSET_BUTTON_W = 118.0
_SWITCH_W = 58.0
_WARN_W = 28.0
_EXTEND_ARM_W = 104.0
_RESPAWN_W = 84.0
_SLIDER_REPEAT_DELAY = 0.30
_SLIDER_REPEAT_PERIOD = 0.05


def _push_locked_slider_style() -> int:
    pushed = 0
    for color in (
        (imgui.COLOR_FRAME_BACKGROUND, 0.78, 0.80, 0.83, 1.0),
        (imgui.COLOR_FRAME_BACKGROUND_HOVERED, 0.78, 0.80, 0.83, 1.0),
        (imgui.COLOR_FRAME_BACKGROUND_ACTIVE, 0.78, 0.80, 0.83, 1.0),
        (imgui.COLOR_SLIDER_GRAB, 0.54, 0.56, 0.60, 1.0),
        (imgui.COLOR_SLIDER_GRAB_ACTIVE, 0.50, 0.52, 0.56, 1.0),
    ):
        try:
            imgui.push_style_color(*color)
            pushed += 1
        except Exception:
            break
    return pushed


def _control_label(panel, text: str) -> None:
    imgui.text(str(text))
    imgui.same_line(scaled(panel, _COMMAND_LABEL_W))


def _warn_button(panel, label: str) -> bool:
    pushed = 0
    for color in (
        (imgui.COLOR_BUTTON, 0.93, 0.48, 0.18, 1.0),
        (imgui.COLOR_BUTTON_HOVERED, 1.0, 0.56, 0.22, 1.0),
        (imgui.COLOR_BUTTON_ACTIVE, 0.78, 0.34, 0.10, 1.0),
    ):
        try:
            imgui.push_style_color(*color)
            pushed += 1
        except Exception:
            break
    try:
        return bool(imgui.button(f"!##{label}", scaled(panel, _WARN_W), 0.0))
    finally:
        if pushed:
            imgui.pop_style_color(pushed)


def _reload_offset_drafts(panel) -> None:
    linear_off, roll_off, s1_off, s2_off, rev = panel.state.offset_values()
    panel._offset_linear_draft = float(linear_off)
    panel._offset_roll_draft = float(roll_off)
    panel._offset_s1_draft = float(s1_off)
    panel._offset_s2_draft = float(s2_off)
    panel._offset_revision_seen = int(rev)


def _apply_offset_drafts(panel) -> None:
    current_linear, current_roll, current_s1, current_s2, _ = panel.state.offset_values()
    current = {
        "linear": float(current_linear),
        "roll": float(current_roll),
        "s1": float(current_s1),
        "s2": float(current_s2),
    }
    for axis, draft_attr in (
        ("linear", "_offset_linear_draft"),
        ("roll", "_offset_roll_draft"),
        ("s1", "_offset_s1_draft"),
        ("s2", "_offset_s2_draft"),
    ):
        value = float(getattr(panel, draft_attr))
        if abs(value - current[axis]) > 1e-9:
            panel.service.set_display_offset(axis, value)


def _draw_offset_input(panel, *, row_id: str, draft_attr: str, editing: bool) -> None:
    value = float(getattr(panel, draft_attr))
    input_w = scaled(panel, _OFFSET_INPUT_W)
    if not editing:
        pushed_colors = 0
        try:
            imgui.push_style_color(imgui.COLOR_BUTTON, 0.82, 0.84, 0.87, 1.0)
            pushed_colors += 1
            imgui.push_style_color(imgui.COLOR_BUTTON_HOVERED, 0.82, 0.84, 0.87, 1.0)
            pushed_colors += 1
            imgui.push_style_color(imgui.COLOR_BUTTON_ACTIVE, 0.82, 0.84, 0.87, 1.0)
            pushed_colors += 1
            imgui.push_style_color(imgui.COLOR_TEXT, 0.42, 0.44, 0.48, 1.0)
            pushed_colors += 1
        except Exception:
            pass
        disable_token = begin_disabled_ui(True)
        try:
            imgui.button(f"{value:.1f}##{row_id}_offset_disabled", input_w, 0.0)
        finally:
            end_disabled_ui(disable_token)
            if pushed_colors:
                imgui.pop_style_color(pushed_colors)
        return

    imgui.push_item_width(input_w)
    try:
        changed, new_value = imgui.input_float(
            f"##{row_id}_offset",
            value,
            0.0,
            0.0,
            format="%.1f",
        )
    finally:
        imgui.pop_item_width()
    if changed:
        setattr(panel, draft_attr, float(new_value))


def _held_slider_keys(panel) -> tuple[str | None, int]:
    window = getattr(panel, "_glfw_window", None)
    if window is None or glfw.get_window_attrib(window, glfw.FOCUSED) != glfw.TRUE:
        return None, 0
    io = imgui.get_io()
    if io.want_text_input or imgui.is_any_item_active() or io.key_ctrl or io.key_alt or io.key_super:
        return None, 0

    # The GLFW backend indexes ImGui's key state by GLFW key code.
    keypad = panel._num_lock_on and not io.key_shift
    axes = [axis for i, axis in enumerate(("linear", "roll", "s1", "s2"))
            if io.keys_down[glfw.KEY_1 + i] or (keypad and io.keys_down[glfw.KEY_KP_1 + i])]
    if len(axes) != 1:
        return None, 0
    left, right = io.keys_down[glfw.KEY_LEFT], io.keys_down[glfw.KEY_RIGHT]
    return axes[0], int(right) - int(left)


def _slider_shortcut(panel, enabled: bool) -> tuple[str | None, int]:
    axis, direction = _held_slider_keys(panel) if enabled else (None, 0)
    chord = (axis, direction)
    previous = getattr(panel, "_slider_chord", None)
    panel._slider_chord = chord
    if not direction:
        return axis, 0

    now = imgui.get_time()
    if chord != previous:
        panel._slider_repeat_at = now + _SLIDER_REPEAT_DELAY
    elif now < panel._slider_repeat_at:
        return axis, 0
    else:
        # Keep the cadence across frame boundaries without replaying missed steps.
        panel._slider_repeat_at = max(now, panel._slider_repeat_at + _SLIDER_REPEAT_PERIOD)
    return axis, direction


def _draw_control_row(
    panel,
    *,
    label: str,
    row_id: str,
    value: float,
    min_value: float,
    max_value: float,
    draft_attr: str | None,
    sliders_locked: bool,
    editing_offsets: bool,
    keyboard_selected: bool = False,
) -> tuple[bool, float, bool]:
    avail_w = max(1.0, float(imgui.get_content_region_available_width()))
    label_w = scaled(panel, _CONTROL_LABEL_W)
    input_w = scaled(panel, _OFFSET_INPUT_W) if draft_attr else 0.
    gap_w = scaled(panel, _ROW_GAP_W) if draft_attr else 0.
    slider_w = max(
        scaled(panel, _MIN_SLIDER_W),
        avail_w - label_w - input_w - gap_w,
    )
    input_x = label_w + slider_w + gap_w

    imgui.text(str(label))
    imgui.same_line(label_w)
    active = False
    disable_token = begin_disabled_ui(sliders_locked)
    pushed_slider_colors = _push_locked_slider_style() if sliders_locked else 0
    if keyboard_selected and not sliders_locked:
        for color in (imgui.COLOR_SLIDER_GRAB, imgui.COLOR_SLIDER_GRAB_ACTIVE):
            imgui.push_style_color(color, *TOGGLE_YELLOW, 1.0)
            pushed_slider_colors += 1
    imgui.push_item_width(slider_w)
    try:
        changed, new_value = imgui.slider_float(
            f"##{row_id}_slider",
            float(value),
            float(min_value),
            float(max_value),
            format="%.1f",
        )
        # Capture this before drawing the offset input, which changes ImGui's
        # current-item state.  The caller uses it to keep the local draft
        # alive until the mouse is released.
        active = bool(getattr(imgui, "is_item_active", lambda: False)())
    finally:
        imgui.pop_item_width()
        if pushed_slider_colors:
            imgui.pop_style_color(pushed_slider_colors)
        end_disabled_ui(disable_token)

    if draft_attr:
        imgui.same_line(input_x)
        _draw_offset_input(
            panel,
            row_id=row_id,
            draft_attr=draft_attr,
            editing=bool(editing_offsets),
        )
    return bool(changed), float(new_value), active


def _draw_lock_and_offset_row(panel, *, editing_offsets: bool) -> None:
    row_x = float(imgui.get_cursor_pos_x())
    row_w = max(1.0, float(imgui.get_content_region_available_width()))
    button_w = scaled(panel, _OFFSET_BUTTON_W)
    changed, locked = imgui.checkbox("Lock", bool(panel.state.controls_locked))
    if changed:
        panel.state.set_controls_locked(bool(locked))

    button_x = row_x + row_w - button_w
    current_x = float(imgui.get_cursor_pos_x())
    if button_x > current_x:
        imgui.same_line(button_x)
    else:
        imgui.same_line()
    if editing_offsets:
        if imgui.button("Apply Offset", button_w, 0.0):
            _apply_offset_drafts(panel)
            panel._offset_editing = False
            panel.sync_offset_drafts()
    else:
        if imgui.button("Change Offset", button_w, 0.0):
            _reload_offset_drafts(panel)
            panel._offset_editing = True


def _draw_gripper_row(panel) -> None:
    _control_label(panel, "Gripper")
    if any(d.get("endpoint_id") == getattr(panel.service, "active_endpoint", None)
           and proto.CAPABILITY_ARM_WITHOUT_CLAW in d.get("capabilities", ())
           for d in getattr(panel.service, "available_endpoints", ())):
        imgui.text_disabled("Not installed")
        return
    claw_closed = bool(panel.state.claw_closed)
    host = getattr(panel, "_host_state", None)
    measured = getattr(host, "claw_closed", None)
    if getattr(host, "connected", False) and type(measured) is bool:
        claw_closed = measured
    if toggle_switch(
        panel,
        "gripper_close_switch",
        claw_closed,
        on_color=TOGGLE_YELLOW,
        on_hover_color=(1.0, 0.88, 0.48),
    ):
        next_closed = not claw_closed
        panel.state.set_claw_closed(next_closed)
        panel.service.send_claw_command(closed=next_closed)
    imgui.same_line()
    if _warn_button(panel, "gripper_open_abort"):
        panel.state.set_claw_closed(False)
        panel.service.send_claw_command(closed=False)


def _draw_preset_row(panel) -> None:
    _control_label(panel, "Preset")
    if imgui.button("Home", scaled(panel, _SWITCH_W), 0.0):
        panel.service.home_controls()
    imgui.same_line()
    if imgui.button("Extend Arm", scaled(panel, _EXTEND_ARM_W), 0.0):
        panel.service.extend_arm_controls()


def _draw_respawn_row(panel) -> None:
    _control_label(panel, "Respawn")
    if imgui.button("Respawn", scaled(panel, _RESPAWN_W), 0.0):
        panel.respawn_simulation()


def _draw_manual_clearance(panel):
    session = panel.service.session
    live = getattr(session, "status", None)
    if live is not None and (not live.pilot_online or live.last_snapshot_age_s > .35):
        imgui.text_wrapped("Manual check unavailable. Wait for a fresh Pilot snapshot.")
        return
    status = session.service_value("arm_trajectory", {}) or {}
    if status.get('robot_hug_target'):
        imgui.text_wrapped('Manual arm checks cover the arm, Go2 and floor. '
                           'Extra world.yaml obstacles are excluded.')
    report = status.get('manual_clearance')
    if not report:
        return
    state = report['state']
    clipped = report.get('clipped')
    blocked = state != 'CLEAR'
    dispatch_error = report.get('cause') == 'DISPATCH'
    color = (1., .35, .3) if blocked or dispatch_error else ((1., .72, .15) if clipped else (.4, .8, .55))
    label = 'Blocked' if blocked else ('Limited' if clipped else 'Passed')
    action = report.get("action", "manual")
    cause = report.get("cause", "")
    imgui.text_colored(f"Last {action} check  {label}  {state} {cause}  {report['elapsed_ms']:.2f} ms", *color)
    for item in (report, report.get('limit')):
        if item and 'pair' in item:
            prefix = 'Limit  ' if item is not report else ''
            imgui.text_wrapped(f"{prefix}{item['pair']}  gap {item['gap_mm']:.2f} mm  "
                               f"required {item['margin_mm']:.2f} mm")
    if 'reason' in report:
        imgui.text_wrapped(report['reason'])
    if dispatch_error:
        imgui.text_wrapped("Dispatch failed. Check Status > Hardware for the request ID and Robot state before retrying. "
                           "Motion may continue.")
    elif blocked:
        imgui.text_wrapped("No new goal sent. A previous move may continue.")
        advice = {
            'TIMEOUT': 'Check Pilot load and current posture before retrying.',
            'INPUT': 'Check feedback and faults in Status > Hardware. Verify the Go2 pose and arm mount.',
            'CHECKER': 'Check the Pilot model bundle and native checker version.',
        }
        imgui.text_wrapped(advice.get(cause, 'Check the link pair and choose a different path.'))
    else:
        imgui.text_wrapped("Path check only. See Status > Hardware for Pilot send and Robot reply.")


def draw_control_4dof_panel(panel) -> None:
    if not panel._ctrl_header_init_open:
        cond = getattr(imgui, "ONCE", getattr(imgui, "FIRST_USE_EVER", 1))
        imgui.set_next_item_open(True, cond)
        panel._ctrl_header_init_open = True
    visible = panel_header("4-DOF Controls", visible=True)[0]
    update_arm_input(panel, visible=visible)
    if visible:
        _draw_gripper_row(panel)
        _draw_preset_row(panel)
        _draw_respawn_row(panel)
        if getattr(panel.service, 'session', None) and panel.service.session.status.pilot_online:
            _draw_manual_clearance(panel)


def update_arm_input(panel, *, visible=False) -> None:
    link_state = panel._host_state if panel._host_state is not None else None
    if link_state is not None and bool(link_state.torque_enabled) and bool(panel.state.torque_lock_bypass):
        panel.state.set_torque_lock_bypass(False)
    torque_lock_bypass = bool(
        panel.state.torque_lock_bypass
        and panel.service.has_client()
        and link_state is not None
    )
    controls_locked = bool(panel.state.controls_locked)
    sliders_locked = bool(
        controls_locked
        or (
            panel._use_hardware
            and (
                (not panel.service.has_client())
                or link_state is None
                or (not bool(link_state.torque_enabled) and not torque_lock_bypass)
            )
        )
    )
    editing_offsets = bool(getattr(panel, "_offset_editing", False))
    selected, step = _slider_shortcut(panel, enabled=not (sliders_locked or editing_offsets))
    if not visible and not step:
        panel._control_u_dragging = False
        panel.flush_control_u_draft(force=True)
        return

    draft = panel.sync_control_u_draft(panel.service.current_control_u())
    cfg = panel.service.control_mapping()
    partial = {}
    dragging = False
    for axis, label, lower, upper in (
        ("linear", "Linear", cfg.linear_u_min, proto.linear_motor_u_limit(cfg)),
        ("roll", "Roll", cfg.roll_u_min, cfg.roll_u_max),
        ("s1", "Seg1", cfg.seg_u_min, cfg.seg_u_max),
        ("s2", "Seg2", cfg.seg_u_min, cfg.seg_u_max),
    ):
        value = float(draft[axis])
        if axis == selected and step:
            value = min(upper, max(lower, value + step))
            if value != draft[axis]:
                partial[axis] = value
        if visible:
            changed, value, active = _draw_control_row(
                panel, label=label, row_id=axis, value=value,
                min_value=lower, max_value=upper, draft_attr=f"_offset_{axis}_draft",
                sliders_locked=sliders_locked, editing_offsets=editing_offsets,
                keyboard_selected=axis == selected,
            )
            dragging |= active
            if changed and not sliders_locked:
                partial[axis] = value

    if visible:
        _draw_lock_and_offset_row(panel, editing_offsets=editing_offsets)
    panel._control_u_dragging = dragging
    if partial:
        if panel.state.ik_running:
            panel.state.clear_ik_status()
        panel.update_control_u_draft(partial)
    panel.flush_control_u_draft(force=not dragging)
