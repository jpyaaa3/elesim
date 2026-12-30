from __future__ import annotations

import math
import threading
import time

import imgui

from elesim_ui.helpers import panel_header, scaled


_IK_LABEL_W = 82.0


def _valid_xyz(value) -> tuple[float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    try:
        xyz = tuple(float(component) for component in value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(math.isfinite(component) for component in xyz):
        return None
    return xyz


def _style_spacing_x(panel) -> float:
    style = getattr(imgui, "get_style", lambda: None)()
    spacing = getattr(style, "item_spacing", None)
    if spacing is None:
        return scaled(panel, 8.0)
    if hasattr(spacing, "x"):
        return float(spacing.x)
    return float(spacing[0])


def _draw_float3_input(
    panel,
    label: str,
    values: tuple[float, float, float],
    identifier: str,
    *,
    format: str,
) -> tuple[bool, tuple[float, float, float]]:
    imgui.text(str(label))
    imgui.same_line(scaled(panel, _IK_LABEL_W))
    width_getter = getattr(imgui, "get_content_region_available_width", None)
    available = max(1.0, float(width_getter()) if callable(width_getter) else scaled(panel, 260.0))
    spacing = _style_spacing_x(panel)
    component_w = max(scaled(panel, 40.0), (available - spacing * 2.0) / 3.0)

    changed_any = False
    out = [float(values[0]), float(values[1]), float(values[2])]
    for idx in range(3):
        if idx > 0:
            imgui.same_line()
        imgui.push_item_width(component_w)
        try:
            changed, new_value = imgui.input_float(
                f"##{identifier}_{idx}",
                float(out[idx]),
                0.0,
                0.0,
                format=format,
            )
        finally:
            imgui.pop_item_width()
        if changed:
            out[idx] = float(new_value)
            changed_any = True
    return changed_any, (float(out[0]), float(out[1]), float(out[2]))


def draw_ik_panel(panel) -> None:
    if not panel._ik_header_init_open:
        cond = getattr(imgui, "ONCE", getattr(imgui, "FIRST_USE_EVER", 1))
        imgui.set_next_item_open(True, cond)
        panel._ik_header_init_open = True

    if panel_header("Grasp & Hug", visible=True)[0]:
        changed, (x, y, z) = _draw_float3_input(
            panel,
            "Target xyz",
            (
                float(panel.state.target_x),
                float(panel.state.target_y),
                float(panel.state.target_z),
            ),
            "ik_target",
            format="%.4f",
        )
        if changed:
            panel.state.set_target(float(x), float(y), float(z))
            panel.service.send_current_target_meta(source="target")

        changed, direction = _draw_float3_input(
            panel, "Target dir",
            (panel.state.target_vx, panel.state.target_vy, panel.state.target_vz),
            "ik_target_dir", format="%.3f",
        )
        if changed:
            panel.state.set_target_dir(*direction)
            panel.service.send_current_target_meta(source="target")

        _draw_curobo(panel)


def _request_failure(action, reason):
    action["failed_at"] = time.strftime("%Y-%m-%d %H:%M:%S%z")
    action["pending"] = False
    fallback = type(reason).__name__ if isinstance(reason, Exception) else "No failure detail supplied"
    action["error"] = str(reason).strip() or fallback


def _path_request(panel, name, *args):
    dropped = threading.Event()
    action = {"name": name, "pending": True, "error": "", "started": time.monotonic(),
              "callback_dropped": dropped}
    panel._curobo_action = action
    def done(_result):
        action["pending"] = False
    def failed(reason):
        _request_failure(action, reason)
    try:
        request_id = getattr(panel.service, name)(*args, on_result=done, on_error=failed,
                                                  callback_dropped=dropped)
        if isinstance(request_id, str) and request_id:
            action["request_id"] = request_id
    except Exception as exc:
        failed(exc)


def _draw_request_error(action):
    if not action.get("error"):
        return
    name = action["name"]
    imgui.text_wrapped(f"{action['failed_at']} {name} [{action.get('request_id', 'ID unavailable')}]")
    label = "Outcome unconfirmed" if action.get("unconfirmed") else "Request failed"
    imgui.text_wrapped(f"{label}: " + action["error"])
    if name == "cancel_arm_trajectory":
        imgui.text_wrapped("Stop unconfirmed. Check motion and Robot faults in Status > Hardware before issuing another command.")
    else:
        imgui.text_wrapped("Check Pilot connectivity and Robot state in Status > Hardware before retrying.")


def _action_button(label, enabled, width):
    if not enabled:
        imgui.push_style_var(imgui.STYLE_ALPHA, imgui.get_style().alpha * 0.45)
    try:
        return imgui.button(label, width) and enabled
    finally:
        if not enabled:
            imgui.pop_style_var()


def _draw_hug_row(panel, button_width, enabled, *, robot=False):
    if getattr(panel, "_hug_demo", False):
        imgui.text("Demo Mode | Oct 27 Wrap RL | 100 mm")
        if _action_button("Plan Hug", enabled, button_width):
            _path_request(panel, "start_manual_hug", None, 100, robot, "oct27-wrap-100")
        return
    imgui.align_text_to_frame_padding()
    imgui.text("Target diameter")
    imgui.same_line()
    field_width = imgui.get_content_region_available_width() - button_width - _style_spacing_x(panel)
    imgui.push_item_width(max(1.0, field_width))
    try:
        diameter = getattr(panel, "_hug_diameter_mm", 100)
        _, index = imgui.slider_int(
            "##hug_diameter", (diameter - 50) // 5, 0, 30, format=f"{diameter} mm",
            flags=imgui.SLIDER_FLAGS_NO_INPUT,
        )
        panel._hug_diameter_mm = 50 + 5 * index
    finally:
        imgui.pop_item_width()
    imgui.same_line()
    if _action_button("Plan Hug" if robot else "Hug", enabled, button_width):
        xyz = [panel.state.target_x, panel.state.target_y, panel.state.target_z]
        if robot:
            _path_request(panel, "start_manual_hug", xyz, panel._hug_diameter_mm, True)
        else:
            _path_request(panel, "start_manual_hug", xyz, panel._hug_diameter_mm)


def _trajectory_action(panel):
    action = getattr(panel, "_curobo_action", {})
    dropped = action.get("callback_dropped")
    if action.get("pending") and dropped is not None and dropped.is_set():
        action["unconfirmed"] = True
        _request_failure(action, "UI callback queue full. Check the latest Pilot status.")
    return action


def _trajectory_stale(session):
    live = getattr(session, "status", None)
    return live is not None and (not live.pilot_online or live.last_snapshot_age_s > .35)


def _draw_curobo(panel):
    stale = _trajectory_stale(panel.service.session)
    status = panel.service.session.service_value("arm_trajectory", {}) or {}
    phase = str(status.get("phase", "idle"))
    available = bool(status.get("available"))
    active = phase in {"planning", "executing", "settling"}
    action = _trajectory_action(panel)
    pending = bool(action.get("pending"))
    stopping = pending and action["name"] == "cancel_arm_trajectory"
    can_plan = available and not active and not pending and status.get("can_plan", True)
    can_execute = phase == "ready" and bool(status.get("plan_id")) and not pending
    robot_plan = bool(status.get("robot_hug_plan")) and phase == "ready"
    if not stale and not status.get("hug_demo_available"):
        panel._hug_demo = False
    demo = getattr(panel, "_hug_demo", False)
    demo_plan = bool(status.get("hug_demo")) and phase == "ready"
    if demo and not demo_plan:
        can_execute = False
    if demo_plan:
        can_execute = (can_execute and demo and bool(status.get("preview"))
                       and status.get("hug_diameter_mm") == 100
                       and bool(status.get("hug_demo_sim")) != bool(status.get("robot_hug_target")))
    if robot_plan:
        can_execute = (can_execute and status.get("robot_hug_target")
                       and bool(status.get("hug_demo")) == demo
                       and status.get("hug_diameter_mm") == (100 if demo else getattr(panel, "_hug_diameter_mm", 100))
                       and bool(status.get("preview")))
    pending_motion = pending and action["name"] in {
        "plan_arm_to_target", "execute_arm_trajectory", "load_arm_trajectory", "start_manual_hug",
    }
    retry_stop = stale and action.get("name") == "cancel_arm_trajectory" and bool(action.get("error"))
    can_stop = not stopping and (active or phase == "ready" or pending_motion or retry_stop)

    width = max(1.0, (imgui.get_content_region_available_width() - 2 * _style_spacing_x(panel)) / 3)
    if _action_button("Plan", not stale and can_plan and not demo, width):
        _path_request(panel, "plan_arm_to_target")
    imgui.same_line()
    execute_label = "Execute Policy" if demo_plan else ("Execute Hug" if robot_plan else "Execute")
    if _action_button(execute_label, not stale and can_execute, width):
        extra = (status["hug_diameter_mm"],) if robot_plan or demo_plan else ()
        _path_request(panel, "execute_arm_trajectory", str(status["plan_id"]), *extra)
    imgui.same_line()
    if _action_button("Stop", can_stop, width):
        _path_request(panel, "cancel_arm_trajectory")

    if stale:
        imgui.text_wrapped("Pilot status unavailable. Motion is unconfirmed. Check the connection and wait for fresh data.")
        action = getattr(panel, "_curobo_action", {})
        if action.get("pending"):
            imgui.text_wrapped("Waiting for Pilot acknowledgement.")
        _draw_request_error(action)
        return

    _draw_hug_row(panel, width, status.get("can_hug", False) and not active and not pending and phase != "ready",
                  robot=bool(status.get("robot_hug_target")))
    if demo_plan:
        imgui.text_wrapped("Execute Policy moves the real arm." if robot_plan else "Execute Policy runs in Sim.")
        imgui.text_wrapped("Preview assumes ideal tracking. The policy uses live feedback. Stop cancels.")
    elif robot_plan:
        imgui.text_wrapped("Execute Hug moves the real arm. Confirm the cylinder and clear the workspace. "
                           "Stop discards this plan.")

    _draw_trajectory_report(panel, status, phase, active)
    if imgui.tree_node("Details##ik"):
        try:
            if status.get("hug_demo_available"):
                locked = active or phase == "ready" or action.get("pending")
                if locked:
                    imgui.text_disabled("Demo Mode " + ("ON" if demo else "OFF") + " (Stop to change)")
                else:
                    _, panel._hug_demo = imgui.checkbox("Demo Mode", demo)
                if getattr(panel, "_hug_demo", False):
                    imgui.text_wrapped("Hug ignores Target XYZ and diameter. Fixed 100 mm cylinder, "
                                       "Go2 frame (m) 0.368, 0.160, 0.550. Place the cylinder manually.")
            _draw_details(panel, status, phase, active or action.get("pending"))
        finally:
            imgui.tree_pop()


def draw_trajectory_status(panel):
    """Read-only report shared with Manual, independent of the Grasp & Hug header."""
    session = panel.service.session
    status = session.service_value("arm_trajectory", {}) or {}
    if _trajectory_stale(session) or not status:
        imgui.text_wrapped("cuRobo | Waiting for fresh Pilot status. Motion is unconfirmed.")
        _draw_request_error(_trajectory_action(panel))
        return
    phase = str(status.get("phase", "idle"))
    _draw_trajectory_report(panel, status, phase, phase in {"planning", "executing", "settling"})


def _draw_trajectory_report(panel, status, phase, active):
    available = bool(status.get("available"))
    action = _trajectory_action(panel)
    hug = status.get("hug_diameter_mm")
    summary = [phase]
    if status.get("returning_to_start") and (active or phase == "ready"):
        summary.append("Return to start")
    elif phase == "planning":
        summary.append(f"{status.get('elapsed_s', 0):.1f} s")
    elif phase in {"executing", "settling"}:
        summary.append(f"{status.get('waypoint', 0)}/{status.get('waypoints', 0)}")
    elif phase == "ready":
        summary.append(f"{status.get('duration_s', 0):.2f} s")
    elif hug is not None:
        if phase == "completed":
            hold = status.get("sim_hold")
            if hold and not status.get("robot_hug_target"):
                outcome = "passed" if hold["success"] else "failed"
                summary.append(f"Sim hold {outcome} ({hold['hold_s']:.2f} s)")
            else:
                summary.append("Grasp unverified")
    elif not available:
        summary.append("Unavailable")
    elif status.get("blocked_reason"):
        summary.append("Blocked")
    if action.get("pending"):
        summary.append("Stopping" if action["name"] == "cancel_arm_trajectory" else "Pending")
    elif action.get("error"):
        summary.append("Outcome unconfirmed" if action.get("unconfirmed") else "Request failed")
    label = f"Hug {hug:g} mm" if hug is not None else "Arm trajectory"
    if action.get("name") == "start_manual_hug" and (action.get("error") or action.get("pending")):
        label = "Hug"
        summary = ["Outcome unconfirmed" if action.get("unconfirmed") else
                   "Failed" if action.get("error") else "Starting"]
    imgui.text(label + " | " + " | ".join(summary))
    startup = status.get("planner_startup")
    if startup:
        stage = {"starting": "Starting worker", "cache": "Checking cache", "loading": "Loading model",
                 "joint_warmup": "Warming joint planner", "position_ik_warmup": "Warming position IK",
                 "ready": "Planner ready", "failed": "Startup failed", "stopped": "Worker stopped"}
        line = f"cuRobo | {stage.get(startup['stage'], startup['stage'])}  {startup['elapsed_s']:.1f} s"
        if startup.get("cache"):
            line += "  cache " + startup["cache"].replace("_", " ")
        imgui.text_wrapped(line)
        if startup.get("reason"):
            imgui.text_wrapped(startup["reason"])

        if startup['stage'] == 'failed':
            if startup.get("reason") == "CUDA disabled by Pilot device selection":
                imgui.text_wrapped("Select a GPU for Pilot in Connections. Apply it at the next system startup and check for Planner ready.")
            else:
                imgui.text_wrapped("Check Pilot GPU access, model files and cache permissions before planning.")
        elif startup['stage'] == 'stopped':
            imgui.text_wrapped("Planner worker exited after startup. Check Pilot and GPU status before replanning.")

    if action.get("pending"):
        imgui.text_wrapped(f"Waiting for Pilot acknowledgement ({time.monotonic()-action['started']:.1f} s)")
    _draw_request_error(action)
    if status.get("blocked_reason") and not hug and not active:
        imgui.text_wrapped("Planning unavailable: " + str(status["blocked_reason"]))
    if status.get("stage") and phase != "idle":
        line = f"Stage: {status['stage']}"
        if phase in {"executing", "settling"}:
            if "execution_elapsed_s" in status:
                line += f" | execution elapsed: {status['execution_elapsed_s']:.1f} s"
        elif phase in {"planning", "ready"} and "elapsed_s" in status:
            line += f" | planning elapsed: {status['elapsed_s']:.1f} s"
        imgui.text_wrapped(line)
    if status.get("reason"):
        imgui.text_wrapped(str(status["reason"]))
    if phase == "failed":
        origin = status.get("failure_origin")
        if origin:
            imgui.text_wrapped(f"Pilot failure {origin['failed_utc']} [{origin['request_id']}]")
        if status.get("stage") == "saved path preflight failed":
            imgui.text_wrapped("Check the saved path, model, world and motor mapping. Replan from the current posture.")
        else:
            imgui.text_wrapped("Check measured posture, faults and obstacles. Replan before executing.")


def _draw_details(panel, status, phase, busy):
    current_xyz = _valid_xyz(status.get("current_xyz"))
    if getattr(panel, "_hug_demo", False):
        imgui.text_wrapped("From Home, choose Plan Hug, review the preview, then Execute Policy. "
                           "One attempt only. Clear the workspace.")
    elif status.get("robot_hug_target"):
        imgui.text_wrapped("Plan Hug checks a stationary Robot path from Home. Use the measured world "
                           "centre of an upright 1.1 m cylinder. No external obstacles are sensed.")
    else:
        imgui.text_wrapped("Hug starts immediately in Sim from Home. Use Target XYZ for the upright "
                           "cylinder centre and select 50–200 mm in 5 mm steps. Stop cancels playback.")
    imgui.text_wrapped("For cuRobo Plan, Target XYZ is the 20 mm object centre in world metres. "
                       "The path places it between the open claws.")
    imgui.text_wrapped("Target dir is the preferred world approach direction. "
                       "Position takes priority (1 mm). Use 0, 0, 0 for position only.")
    if status.get("direction_error_deg") is not None:
        imgui.text(f"Planned direction error: {status['direction_error_deg']:.1f} deg")
    if status.get("preview"):
        imgui.text_wrapped("The green Ghost previews the path while the robot stays still.")
    if current_xyz is None:
        imgui.text_disabled("Use current XYZ (measured pose unavailable)")
    elif not busy and imgui.selectable("Use current XYZ")[0]:
        panel.state.set_target(*current_xyz)
        panel.service.send_current_target_meta(source="target")
    if status.get("storage_error"):
        imgui.text_wrapped(status["storage_error"])
    if not busy:
        if status.get("completion_id"):
            _, name = imgui.input_text("Path name", getattr(panel, "_path_name", ""), 65)
            panel._path_name = name
            if name.strip() and imgui.selectable("Save completed path")[0]:
                _path_request(panel, "save_arm_trajectory", name, status["completion_id"])
        paths = status.get("saved_paths", [])
        if paths:
            index = min(getattr(panel, "_saved_index", 0), len(paths)-1)
            _, index = imgui.combo("Saved path", index, [f"{v['name']} ({v['id'][:8]})" for v in paths])
            panel._saved_index = index
            if imgui.selectable("Load and validate")[0]:
                _path_request(panel, "load_arm_trajectory", paths[index]["id"])
    if status.get("go2_pose_source", "measured") != "measured":
        imgui.text_wrapped(f"GO2 pose unavailable ({status['go2_pose_source']}) {status.get('go2_pose_reason', '')}")
    residual = status.get("arm_residual")
    if residual:
        if residual.get("valid"):
            delta = math.dist(residual["estimated_grasp_xyz"], residual["nominal_grasp_xyz"])
            imgui.text_disabled(f"Arm residual (diagnostic) {delta*1000:.2f} mm")
        else:
            imgui.text_wrapped("Arm residual unavailable - " + str(residual.get("reason", "")))
    tracking = status.get("tracking")
    if tracking and tracking.get("error"):
        error = tracking["error"]
        imgui.text_wrapped(f"Tracking: Linear {error[0]*1000:.2f} mm | "
                          f"Roll {error[1]:.4f}, Bend1 {error[2]:.4f}, Bend2 {error[3]:.4f} rad")
    if tracking and tracking.get("goal_error"):
        error = tracking["goal_error"]
        imgui.text_wrapped(f"Goal residual: Linear {error[0]*1000:.2f} mm | "
                          f"Roll {error[1]:.4f}, Bend1 {error[2]:.4f}, Bend2 {error[3]:.4f} rad "
                          "(limit 8 mm / 0.12 rad)")
    for key, label in (("current_xyz", "Current XYZ"), ("target_xyz", "Object center XYZ"),
                       ("planned_xyz", "Planned claw-center XYZ")):
        xyz = _valid_xyz(status.get(key))
        if xyz is not None:
            imgui.text_wrapped(f"{label}: {xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f} m")
    if status.get("world"):
        imgui.text_wrapped(str(status["world"]))
    if not status:
        imgui.text_wrapped("Waiting for Pilot trajectory status.")
    elif not status.get("available") and not status.get("can_hug") and not status.get("hug_diameter_mm"):
        imgui.text_wrapped("Configure curobo_world on the Jetson Pilot to enable planning.")
