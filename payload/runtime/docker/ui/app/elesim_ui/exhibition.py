"""Exhibition profile of the existing EleSim workspace."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import os
from pathlib import Path

if os.environ.get("GALLIUM_DRIVER") == "d3d12":
    os.environ.setdefault("PYOPENGL_PLATFORM", "glx")

import glfw
import imgui

from elesim_protocol import SimMappingConfig
from elesim_protocol.exhibition import motion_target, ARM_CURRENT_LIMIT_MA, AXES, SPORT_LIMITS, TICKET_TTL_S
from .config import load_config
from .control_panel import ControlPanel
from .demo_session import DemoSession
from .helpers import begin_disabled_ui, end_disabled_ui, panel_header, scaled, toggle_switch
from .operator import RemoteControlService, RemotePanelState
from .panels.control_4dof import _control_label, _draw_control_row
from .panels.go2 import _draw_posture, _stop_go2, update_go2_input
from .peer_runtime import UiPeerHub
from .sim_session import UiSimSession
from .sim_view import SimView
from .theme import TOGGLE_YELLOW
from .workspace import _draw_workspace_body
from .zed_preview import ZedCameraPreview


GREEN = (.09, .43, .22)
AMBER = (.65, .30, .09)
RED = (.75, .13, .13)
MUTED = (.34, .40, .47)


def video_label(sim):
    if "observer" not in sim.connected_streams:
        return "Sim waiting for video", AMBER
    return {
        "independent": ("Independent Sim", MUTED),
        "measured": ("Robot mirror", GREEN),
        "held": ("FROZEN - last Robot pose", RED),
    }.get(sim.demo_mirror, ("Pose unconfirmed", AMBER))


class SportControls(RemoteControlService):
    """Route the standard pad through the same displayed-view guard as the arm."""

    def __init__(self, session, state, panel):
        super().__init__(session, state)
        self.panel = panel

    def send_go2_velocity(self, *, vx, vy, wz):
        if not any((vx, vy, wz)):
            return self.panel.submit("sport_stop")
        if self.panel._go2_sport_enabled and self.panel.ready:
            return self.panel.submit("sport_move", velocity=[vx, vy, wz])
        return False

    def send_go2_sport_pose(self, *, pose):
        if self.panel._go2_sport_enabled and self.panel.ready:
            return self.panel.submit("sport_pose", pose=pose)
        return False


class DemoPanel(ControlPanel):
    def __init__(self, session, camera, *, trial=False, sim_only=False):
        state = RemotePanelState(session)
        super().__init__(state, SportControls(session, state, self), use_hardware=True,
                         use_go2=True, go2_teleop_vx_mps=SPORT_LIMITS[0],
                         go2_teleop_vy_mps=SPORT_LIMITS[1], go2_teleop_wz_radps=SPORT_LIMITS[2],
                         workspace_tabs={"Manual": (DemoPanel.arm, DemoPanel.cycle, DemoPanel.sport),
                                         "Status": (DemoPanel.feedback, DemoPanel.diagnostics)})
        self._go2_sport_only = True
        self._go2_sport_enabled = False
        self._go2_respawn_blocked = True
        self._sim_view = camera
        self.session = session
        self.trial = trial
        self.sim_only = sim_only
        self.error = ""
        self.confirmed = ""
        self.generation = ""
        self.drafts = {}
        self._slider_active = None

    def _handle_respawn_key(self, *args, **kwargs):
        # Keep GLFW context handling for both windows, without the reset shortcut.
        return

    def flush_control_u_draft(self, *, force=False):
        # Tab changes and focus loss must never send a pending drag.
        self.drafts.clear()
        self._slider_active = None
        self.confirmed = ""

    def _sync_scene(self):
        self.link, self.data = self.session.view()
        self._host_state = self.data.get("current_host_state")
        self.path = self.data.get("arm_trajectory", {})
        self.phase = self.path.get("phase", "offline")
        generation = self.path.get("demo_generation", "")
        self.fault = (getattr(self._host_state, "safety_fault", "") if self.link.pilot_online else "")
        self.live = bool(self.link.pilot_online and not self.fault and generation and self._host_state is not None)
        self.ready = bool(self.live and self.data.get("demo_ticket"))
        free = self.phase not in ("planning", "ready", "executing", "settling")
        self.manual = bool(self.ready and free and not self.path.get("sport_moving") and not self._go2_was_active)
        self.reset_required = self.sim_only and self.path.get("reset_required", False)
        self.moving = bool(self.manual and self._host_state.torque_enabled and not self.reset_required)
        focused = not self._glfw_window or glfw.get_window_attrib(self._glfw_window, glfw.FOCUSED)
        self._go2_sport_enabled = bool(self.live and not self.sim_only and free and focused
                                       and self.path.get("sport_available"))
        if generation != self.generation or not self._go2_sport_enabled:
            if self._go2_was_active:
                _stop_go2(self)
            self._go2_respawn_blocked = True
            self._go2_last_pose = (None, "")
        if generation != self.generation or not self.ready or not focused:
            self.flush_control_u_draft()
        self.generation = generation

    def submit(self, action, **fields):
        self.flush_control_u_draft()
        if action in {"stop", "estop", "torque_off", "prepare"}:
            self._go2_sport_enabled = False
            self._go2_respawn_blocked = True
            self._go2_was_active = False
        try:
            self.session.command(action, displayed_generation=self.generation, **fields)
            self.error = ""
            return True
        except (ValueError, RuntimeError) as exc:
            self.error = str(exc)
            return False

    def button(self, label, action, enabled=True, **fields):
        token = begin_disabled_ui(not enabled)
        if not enabled:
            imgui.push_style_color(imgui.COLOR_TEXT, .47, .49, .52, 1.)
        try:
            if imgui.button(label) and enabled:
                self.submit(action, **fields)
        finally:
            if not enabled:
                imgui.pop_style_color()
            end_disabled_ui(token)

    def _draw_workspace(self):
        imgui.text("EleSim")
        imgui.same_line()
        if self.trial or self.sim_only:
            imgui.text_colored("SIM ONLY" if self.sim_only else "MOCK", *AMBER)
            imgui.same_line()
        if self.fault:
            imgui.text_colored("SAFETY STOP", *RED)
        else:
            imgui.text_colored("ONLINE" if self.live else "OFFLINE", *(GREEN if self.live else AMBER))
        imgui.same_line()
        torque = "ON" if self.live and self._host_state.torque_enabled else ("OFF" if self.live else "--")
        imgui.text("Arm Torque " + torque)
        if imgui.get_content_region_available_width() > scaled(self, 425):
            imgui.same_line()
        self.button("Arm Torque OFF##workspace-torque-off", "torque_off")
        imgui.same_line()
        self.button("Stop", "stop")
        imgui.same_line()
        imgui.push_style_color(imgui.COLOR_TEXT, *RED, 1.)
        self.button("Emergency Stop", "estop")
        imgui.pop_style_color()
        if imgui.get_content_region_available_width() > scaled(self, 110):
            imgui.same_line()
        changed, show = imgui.checkbox("Controls##workspace-controls", self._workspace_controls_visible)
        if changed:
            self.flush_control_u_draft()
            if self._go2_was_active:
                _stop_go2(self)
            self._go2_respawn_blocked = True
            self._workspace_controls_visible = show
            self._workspace_tab_request = self._workspace_tab
        if not self.link.pilot_online:
            imgui.text_colored("Pilot offline - commands unavailable. Use the local stop.", *RED)
        elif self.fault or self.path.get("blocked"):
            imgui.push_style_color(imgui.COLOR_TEXT, *(RED if self.fault else AMBER), 1.)
            imgui.text_wrapped(self.fault or self.path["blocked"])
            if self.fault:
                if self.fault.startswith("communication hold:"):
                    imgui.text_wrapped("Communication hold. Support the arm and verify each motor at the robot.")
                else:
                    imgui.text_wrapped("Arm torque OFF requested. Verify at the robot.")
            imgui.pop_style_color()
        if self.error or self.link.last_error:
            imgui.text_wrapped(self.error or self.link.last_error)
        imgui.separator()
        _draw_workspace_body(self)

    def _draw_camera_selector(self):
        view = self._sim_view
        show_sim = view.state.camera_source == "sim"
        if view.zed_preview is not None or view.zed_right_preview is not None:
            if imgui.button("Show ZED" if show_sim else "Show Sim"):
                view.state.camera_source = "zed" if show_sim else "sim"
                show_sim = not show_sim
            imgui.same_line()
        if show_sim:
            label, color = video_label(view.session)
            imgui.text_colored(label, *color)
        else:
            imgui.text("ZED Mini")

    def section(self, title):
        imgui.set_next_item_open(True, imgui.ONCE)
        return panel_header(title)[0]

    def arm(self):
        if not self.section("4-DOF Controls"):
            self.flush_control_u_draft()
            return
        host = self._host_state
        _control_label(self, "Torque")
        self.button("Arm Torque ON", "torque_on", self.manual and not host.torque_enabled and not self.reset_required)
        if self.sim_only:
            imgui.same_line()
            self.button("Reset Sim", "reset_sim", self.manual and not host.torque_enabled)
        self.sliders()
        _control_label(self, "Gripper")
        closed = host.claw_closed if self.live else None
        enabled = self.moving and type(closed) is bool
        token = begin_disabled_ui(not enabled)
        try:
            if toggle_switch(self, "gripper_close_switch", bool(closed), on_color=TOGGLE_YELLOW,
                             on_hover_color=(1., .88, .48)) and enabled:
                self.submit("open" if closed else "close")
        finally:
            end_disabled_ui(token)
        imgui.same_line()
        imgui.text("--" if closed is None else "Closed" if closed else "Open")
        _control_label(self, "Preset")
        self.button("Home", "home", self.moving)
        imgui.same_line()
        command = self.path.get("arm_command", {})
        limits = command.get("limits", {}) if self.live and command.get("fresh") else {}
        values = [limits.get(str(i)) for i in range(1, 5)]
        if not self.sim_only and all(value is not None for value in values):
            color = GREEN if all(value == ARM_CURRENT_LIMIT_MA for value in values) else AMBER
            text = str(values[0]) if len(set(values)) == 1 else "/".join(map(str, values))
            imgui.text_colored(f"Arm limit  {text} mA", *color)
        else:
            imgui.text_disabled("Release a slider to send.")

    def sliders(self):
        values = self.data.get("current_control_u")
        cfg = self.data.get("control_mapping") or SimMappingConfig()
        enabled = bool(self.moving and values)
        if not enabled:
            self.drafts.clear()
            self._slider_active = None
        bounds = [(cfg.linear_u_min, min(cfg.linear_u_max, cfg.linear_u_limit)),
                  (cfg.roll_u_min, cfg.roll_u_max), (cfg.seg_u_min, cfg.seg_u_max),
                  (cfg.seg_u_min, cfg.seg_u_max)]
        for axis, label, (low, high) in zip(AXES, ("Linear", "Roll", "Seg1", "Seg2"), bounds):
            changed, value, active = _draw_control_row(
                self, label=label, row_id=axis, min_value=low, max_value=high,
                value=self.drafts.get(axis, getattr(values, "u_" + axis, low)),
                draft_attr=None, editing_offsets=False, sliders_locked=not enabled)
            if enabled and imgui.is_item_activated():
                self._slider_active = axis
            if enabled and self._slider_active == axis:
                if changed:
                    self.drafts[axis] = value
                if not active:
                    if imgui.is_item_deactivated_after_edit() and axis in self.drafts:
                        self.submit("slider", axis=axis, value=self.drafts[axis])
                    self.drafts.clear()
                    self._slider_active = None

    def cycle(self):
        if not self.section("D100"):
            self.confirmed = ""
            return
        imgui.text("Cycle   " + (self.phase.upper() if self.link.pilot_online else "OFFLINE"))
        waypoints = self.path.get("waypoints")
        if waypoints and self.link.pilot_online:
            imgui.progress_bar(min(1., self.path["waypoint"]/waypoints), (-1, 8), " ")
        if self.link.pilot_online:
            imgui.text_wrapped(self.path.get("reason") or self.path.get("stage") or "")
        self.button("Prepare", "prepare", self.moving and self._host_state.claw_closed is False)
        plan = self.path.get("plan_id") if self.ready and self.phase == "ready" else ""
        if not plan or self.confirmed != plan:
            self.confirmed = ""
        imgui.same_line()
        self.button("Execute once" if self.trial or self.sim_only else "Execute once (real arm)", "execute",
                    bool(plan and self.confirmed), plan_id=plan)
        if plan:
            _, checked = imgui.checkbox("Placement checked and area clear", bool(self.confirmed))
            self.confirmed = plan if checked else ""
        if self.reset_required and self.manual:
            imgui.text_wrapped("Torque OFF, then Reset Sim to set up a new cylinder.")
        if self.sim_only and self.live:
            proof = self.path.get("sim_evidence", {})
            if proof:
                imgui.text("Lift %.0f mm    Hold %.2f s" % (max(0., proof.get("clearance_m", 0.)*1000),
                                                           proof.get("best_hold_s", 0.)))
                if proof.get("released"):
                    imgui.text_colored("Cylinder released on floor", *GREEN)

    def sport(self):
        if not self.section("GO2 Locomotion"):
            if self._go2_was_active:
                _stop_go2(self)
            self._go2_respawn_blocked = True
            return
        if self.sim_only:
            imgui.text_disabled("Sim only   /   Fixed stance")
        elif not self._go2_sport_enabled:
            imgui.text_disabled("Sport Mode locked")
        else:
            imgui.text("Sport Mode   Hold to move")
        width = max(scaled(self, 220.), float(imgui.get_content_region_available_width()))
        token = begin_disabled_ui(not self._go2_sport_enabled)
        try:
            update_go2_input(self, width)
            _draw_posture(self, width)
        finally:
            end_disabled_ui(token)

    def feedback(self):
        if not self.section("Simulation" if self.sim_only else "Hardware"):
            return
        command = self.path.get("arm_command", {})
        q = command.get("measured")
        if q and command.get("fresh") and self.live:
            imgui.text("Measured   %.1f mm   %.3f / %.3f / %.3f rad" % (q[0]*1000, *q[1:]))
            if self.sim_only:
                proof = self.path.get("sim_evidence", {})
                if proof:
                    imgui.text("Peak lift %.1f mm    Tilt %.1f deg" % (proof.get("peak_clearance_m", 0.)*1000,
                                                                       proof.get("tilt_deg", 0.)))
                    if proof.get("held"):
                        imgui.text("Hold contact %.0f%%    Slip %.1f mm" %
                                   (100*proof["held_fraction"], 1000*proof["held_slip_m"]))
            else:
                load = command.get("claw_load_permille")
                imgui.text("Gripper load   " + ("--" if load is None else f"{load/10:.1f}%"))
                currents = command.get("currents", {})
                imgui.text("mA   " + "    ".join(str(currents.get(str(i), "--")) for i in range(1, 5)))
        else:
            imgui.text_colored("No fresh Sim feedback" if self.sim_only else "No fresh Robot measurement", *AMBER)
        sent = command.get("sent")
        if sent:
            imgui.text_wrapped("Robot reply   " + str(sent["robot"]))
            if sent.get("reason"):
                imgui.text_wrapped(sent["reason"])
        report = self.path.get("manual_clearance", {})
        if report:
            imgui.text_wrapped("Manual check   " + str(report.get("state", "unknown"))
                               + ("   LIMITED" if report.get("clipped") else ""))
            if report.get("reason"):
                imgui.text_wrapped(report["reason"])
        if self.path.get("reason"):
            imgui.text_wrapped(self.path["reason"])
        if not self.sim_only and self.live and getattr(self._host_state, "go2_base_pos", None):
            base = self._host_state
            imgui.text("Go2    Height %.0f mm" % (base.go2_base_pos[2] * 1000))
            if base.go2_base_lin_vel_body and base.go2_base_ang_vel:
                imgui.text("Measured   %.2f / %.2f m/s    %.2f rad/s" %
                           (*base.go2_base_lin_vel_body[:2], base.go2_base_ang_vel[2]))

    def diagnostics(self):
        if not self.section("Connection"):
            return
        imgui.text("Pilot   " + ("ONLINE" if self.link.pilot_online else "OFFLINE"))
        imgui.text("Target   " + ((self.data.get("active_endpoint") or "--") if self.live else "--"))
        label, color = video_label(self._sim_view.session)
        imgui.text_colored(label, *color)
        if self.link.last_action:
            imgui.text_wrapped(self.link.last_action)
        if self.link.last_failure:
            imgui.text_wrapped("Last failure   " + self.link.last_failure)


def robot_previews(cfg, hub, stack):
    def identity():
        matches = [p.identity for p in hub.discover(role="robot")
                   if p.identity.endpoint_id == "robot-go2"]
        if len(matches) == 1:
            return matches[0].endpoint_id, matches[0].boot_id
        return None

    def preview(topic, name):
        if not topic or not cfg.show_zed_preview:
            return None
        camera = ZedCameraPreview(topic, endpoint_id=cfg.endpoint_id, settings=cfg.dds,
                                  stream_id=name, source_available=lambda: identity() is not None,
                                  source_identity=identity, max_age_s=.5)
        stack.callback(camera.close)
        camera.start()
        return camera

    return (preview(cfg.rgbd_topic, "zed-left-preview"),
            preview(cfg.rgbd_right_topic, "zed-right-preview"))


def main():
    parser = argparse.ArgumentParser(description="EleSim Demo UI")
    parser.add_argument("--config", type=Path, default=Path("/opt/elesim/config/installed.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    if (cfg.endpoint_id, cfg.pilot_id, cfg.sim_id) != ("ui-main", "pilot-main", "sim-default"):
        raise ValueError("D100 requires the standard UI, Pilot and Sim endpoints")
    with ExitStack() as stack:
        hub = UiPeerHub(endpoint_id=cfg.endpoint_id, settings=cfg.dds)
        stack.callback(hub.close)
        session = DemoSession(ui_id=cfg.endpoint_id, pilot_id=cfg.pilot_id, peer=hub.channel("operator"),
                              pilot_stale_s=TICKET_TTL_S, snapshot_period_s=.05)
        stack.callback(session.close)
        sim = UiSimSession(ui_id=cfg.endpoint_id, sim_id=cfg.sim_id, peer=hub.channel("sim"))
        stack.callback(sim.close)

        sim_only = motion_target(cfg.dds.system_id) == "sim-default"
        left, right = (None, None) if sim_only else robot_previews(cfg, hub, stack)
        view = SimView(sim, zed_preview=left, zed_right_preview=right, fixed_layout=True)
        view.state.camera_source = "sim"
        panel = DemoPanel(session, view, sim_only=sim_only)
        panel.run(window_title="EleSim Demo")


if __name__ == "__main__":
    main()
