"""Drive the actual Manual and Status widgets on the isolated D100 Sim only.

The test replaces pointer input inside its own ImGui context, never the OS
cursor. Widget rectangles come from the previous real draw. No direct calls
to the session command API, button return overrides, or physical route.
"""
from __future__ import annotations

from contextlib import ExitStack
from functools import wraps
import os
import time
from unittest.mock import patch

import glfw
import imgui
from imgui.integrations.glfw import GlfwRenderer

from elesim_protocol.exhibition import SIM_CAPABILITY, SIM_SYSTEM, TICKET_TTL_S
from elesim_ui.config import load_config
from elesim_ui.exhibition import DemoPanel
from elesim_ui.demo_session import DemoSession
from elesim_ui.peer_runtime import UiPeerHub
from elesim_ui.sim_session import SIMULATION_STREAMS, UiSimSession
from elesim_ui.sim_view import SimView


class PointerTrial(DemoPanel):
    def __init__(self, session, sim, hub):
        view = SimView(sim, fixed_layout=True)
        view.state.camera_source = "sim"
        super().__init__(session, view, sim_only=True)
        self.hub, self.sim = hub, sim
        self.items = {}
        self.requests = []
        self.position = (25., 24.)
        self.started = time.monotonic()
        self.inputs = self.sequence()
        self.done = False
        self.frames = 0
        self.last_status = None

    def log(self, text):
        print(f"[pointer] {time.monotonic()-self.started:.2f}s {text}", flush=True)

    def observe(self, draw):
        @wraps(draw)
        def capture(label, *args, **kwargs):
            value = draw(label, *args, **kwargs)
            lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            self.items[label] = (lo.x, lo.y, hi.x, hi.y)
            return value
        return capture

    def install(self, stack):
        for name in ("button", "checkbox", "invisible_button", "slider_float", "begin_tab_item"):
            stack.enter_context(patch.object(imgui, name, self.observe(getattr(imgui, name))))
        original = GlfwRenderer.process_inputs

        def pointer(renderer):
            original(renderer)
            if self.hub.discover(role="robot"):
                raise RuntimeError("Unexpected Robot in Sim-only graph")
            if self.frames and (self.error or self.link.last_failure):
                raise RuntimeError(self.error or self.link.last_failure)
            if self.frames:
                status = (self.phase, self.link.last_action, self.path.get("sim_reset_id"),
                          self.path.get("blocked", ""), self.path.get("reason", ""))
                if status != self.last_status:
                    print(f"[view] {time.monotonic()-self.started:.2f}s {status}", flush=True)
                    self.last_status = status
            self.frames += 1
            try:
                pos, down = next(self.inputs)
            except StopIteration:
                self._stop = self.done = True
                pos, down = (10.,10.), False
            io = imgui.get_io()
            io.mouse_pos, io.mouse_down[0] = pos, down
            io.mouse_draw_cursor = True
            self.items.clear()

        stack.enter_context(patch.object(GlfwRenderer, "process_inputs", pointer))

    def submit(self, action, **fields):
        # Only the UI's original widget callbacks may dispatch intents.
        self.log(f"widget fired {action} {fields}")
        self.requests.append((action, fields))
        return super().submit(action, **fields)

    def wait(self, name, predicate, seconds=7.):
        deadline = time.monotonic() + seconds
        report = time.monotonic() + 1.5
        while not predicate():
            if time.monotonic() >= deadline:
                raise TimeoutError((name, self.phase, self.path, list(self.items)))
            if time.monotonic() >= report:
                versions = [self.sim.frame_version(stream) for stream in SIMULATION_STREAMS]
                focus = glfw.get_window_attrib(self._glfw_window, glfw.FOCUSED)
                print(f"[wait] {name} frame={self.frames} focus={focus} ready={self.ready} "
                      f"videos={versions} age={self.link.last_snapshot_age_s:.3f} "
                      f"pending={self.link.pending_count} stage={self.path.get('stage')}", flush=True)
                report = time.monotonic() + 4.
            yield self.position, False

    def delay(self, seconds, *, down=False):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            yield self.position, down

    def click(self, name, expected=None, *, drag=None):
        yield from self.wait(name, lambda: name in self.items and self.ready)
        x0, y0, x1, y1 = self.items[name]
        size = imgui.get_io().display_size
        if not (0 <= x0 < x1 <= size.x and 0 <= y0 < y1 <= size.y):
            raise RuntimeError(f"Widget outside test window: {name}")
        if drag:
            # Match ImGui's slider grab inset to stay close to the displayed value.
            pad = imgui.get_style().grab_min_size * .5 + 2
            x0, x1 = x0+pad, x1-pad
        start, end = drag or (.5, .5)
        mid = (y0 + y1)*.5
        self.position = (x0 + start*(x1-x0), mid)
        yield from self.delay(.15)
        before = len(self.requests)
        self.log(f"press {name} at {self.position}")
        yield from self.delay(.14, down=True)
        if drag:
            self.position = (x0 + end*(x1-x0), mid)
            yield from self.delay(.20, down=True)
            assert len(self.requests) == before, "A slider sent motion before release"
        yield from self.delay(.17)
        if expected:
            assert len(self.requests) == before+1 and self.requests[-1][0] == expected, (name, self.requests[-1:])
        else:
            assert len(self.requests) == before

    def connected(self):
        peers = self.hub.discover(role="sim")
        return (self.ready and len(peers) == 1 and peers[0].identity.endpoint_id == "sim-default"
                and SIM_CAPABILITY in peers[0].descriptor.capabilities
                and self.data.get("active_endpoint") == "sim-default"
                and self.sim.demo_mirror == "independent"
                and all(self.sim.frame(s) is not None for s in SIMULATION_STREAMS)
                and glfw.get_window_attrib(self._glfw_window, glfw.FOCUSED))

    def measured(self):
        return self.path.get("arm_command", {}).get("measured") or ()

    def at_home(self):
        return self.ready and all(abs(v - ref) < tol for v, ref, tol in zip(
            self.measured(), (-.12, 0., -.593412, .593412), (.001, .04, .015, .015))) and len(self.measured()) == 4

    def sequence(self):
        yield self.position, False
        yield from self.wait("Sim and two live streams", self.connected, 150.)
        versions = {name: self.sim.frame_version(name) for name in SIMULATION_STREAMS}
        yield from self.wait("fresh frames", lambda: self.connected() and all(
            self.sim.frame_version(name) != version for name, version in versions.items()), 12.)
        self.log("both Sim videos refreshed")
        yield from self.delay(1.)
        if self._host_state.torque_enabled:
            yield from self.click("Arm Torque OFF##workspace-torque-off", "torque_off")
        yield from self.wait("torque off", lambda: self.ready and not self._host_state.torque_enabled)
        original = self.path["sim_reset_id"]
        yield from self.click("Reset Sim", "reset_sim")
        yield from self.wait("reset", lambda: self.at_home() and self.path["sim_reset_id"] == original + 1, 20.)
        yield from self.click("Arm Torque ON", "torque_on")
        yield from self.wait("torque on", lambda: self.moving)
        for index, (axis, home, value, span) in enumerate((
                ("linear", 240., 237., 260.), ("roll", 180., 183., 360.),
                ("s1", 10., 13., 360.), ("s2", 10., 13., 360.))):
            before = list(self.measured())
            yield from self.click(f"##{axis}_slider", "slider", drag=(home/span, value/span))
            assert self.requests[-1][1]["axis"] == axis
            yield from self.wait(axis, lambda: self.ready and abs(self.measured()[index]-before[index]) > 1.e-5)
            self.log(f"{axis} measured {self.measured()}")
        for action, closed in (("close", True), ("open", False)):
            yield from self.click("##gripper_close_switch", action)
            yield from self.wait(action, lambda: self.ready and self._host_state.claw_closed is closed)
        yield from self.click("Home", "home")
        yield from self.wait("manual Home", self.at_home)
        yield from self.click("Prepare", "prepare")
        yield from self.wait("prepared", lambda: self.ready and self.phase == "ready", 30.)
        assert self.at_home() and not self.confirmed
        yield from self.click("Placement checked and area clear")
        assert self.confirmed == self.path["plan_id"]
        yield from self.delay(.8)
        yield from self.click("Execute once", "execute")
        yield from self.wait("executing", lambda: self.phase == "executing")
        self.position = (275., 440.)
        yield from self.wait("completed", lambda: self.phase in ("completed", "failed", "cancelled"), 150.)
        proof = self.path["sim_evidence"]
        assert self.phase == "completed" and self.at_home() and proof["held"] and proof["released"]
        assert proof["floor"] and proof["held_fraction"] >= .8 and proof["held_slip_m"] <= .01
        assert proof["best_hold_s"] >= 5 and proof["peak_clearance_m"] >= .02
        assert proof["tick"] == 3469 and not proof["contact"] and not proof["forbidden"]
        self.log(f"completed {proof}")
        yield from self.delay(1.5)
        yield from self.click("Status")
        assert self._workspace_tab == "Status"
        yield from self.delay(1.5)
        yield from self.click("Arm Torque OFF##workspace-torque-off", "torque_off")
        yield from self.wait("final torque off", lambda: self.ready and not self._host_state.torque_enabled)
        assert self.phase == "completed" and self.path["sim_evidence"]["released"]
        yield from self.delay(1.)


def main():
    cfg = load_config("/opt/elesim/config/installed.yaml")
    if (cfg.dds.system_id != SIM_SYSTEM or cfg.dds.domain_id != 44 or cfg.endpoint_id != "ui-main"
            or os.environ.get("ELESIM_DEMO_SIM_ONLY") != "1"):
        raise RuntimeError("Pointer test requires independent Sim")
    with ExitStack() as stack:
        hub = UiPeerHub(endpoint_id=cfg.endpoint_id, settings=cfg.dds)
        stack.callback(hub.close)
        session = DemoSession(ui_id=cfg.endpoint_id, pilot_id=cfg.pilot_id, peer=hub.channel("operator"),
                              pilot_stale_s=TICKET_TTL_S, snapshot_period_s=.05)
        stack.callback(session.close)
        sim = UiSimSession(ui_id=cfg.endpoint_id, sim_id=cfg.sim_id, peer=hub.channel("sim"))
        stack.callback(sim.close)
        panel = PointerTrial(session, sim, hub)
        panel.install(stack)
        panel.run(window_title="EleSim Demo")
        if not panel.done:
            raise RuntimeError("Interrupted before torque off")
        panel.log(f"PASS {len(panel.requests)} intents from real widgets over {panel.frames} frames")


if __name__ == "__main__":
    main()
