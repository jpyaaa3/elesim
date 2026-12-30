"""Drive one independent Sim cycle while the installed GLFW UI renders.

This rehearsal never injects desktop mouse or keyboard events. It exercises
the same submission method as the buttons, exclusively in the isolated graph.
"""
from __future__ import annotations

from contextlib import ExitStack
import os
import time

from elesim_protocol.exhibition import SIM_CAPABILITY, SIM_SYSTEM, TICKET_TTL_S
from elesim_ui.config import load_config
from elesim_ui.exhibition import DemoPanel
from elesim_ui.demo_session import DemoSession
from elesim_ui.peer_runtime import UiPeerHub
from elesim_ui.sim_session import SIMULATION_STREAMS, UiSimSession
from elesim_ui.sim_view import SimView


class Screen(DemoPanel):
    def __init__(self, session, sim, hub):
        camera = SimView(sim, fixed_layout=True)
        camera.state.camera_source = "sim"
        super().__init__(session, camera, sim_only=True)
        self.hub = hub
        self.sim = sim
        self.stage = "connect"
        self.started = self.changed = time.monotonic()
        self.seen = set()
        self.previous = None
        self.gaps = []
        self.off = False
        self.version = {}
        self.frames = {s: 0 for s in SIMULATION_STREAMS}

    def advance(self, stage, action=None, **kwargs):
        if action:
            if not self.ready:
                return
            self.submit(action, **kwargs)
            if self.error:
                raise RuntimeError(self.error)
        self.stage, self.changed = stage, time.monotonic()
        print(f"[screen] {self.changed-self.started:.2f}s {stage} {action or ''}", flush=True)

    def _sync_scene(self):
        super()._sync_scene()
        now = time.monotonic()
        if self.previous is not None:
            self.gaps.append(now-self.previous)
        self.previous = now
        elapsed = now-self.changed
        if self.hub.discover(role="robot"):
            raise RuntimeError("Unexpected Robot on isolated UI graph")
        if now-self.started > 175 or self.link.last_failure or self.error:
            raise RuntimeError((self.stage, self.path, self.link.last_failure, self.error))
        for stream in SIMULATION_STREAMS:
            ident = self.sim.frame_version(stream)
            if self.version.get(stream) != ident:
                self.frames[stream] += 1
                self.version[stream] = ident
        if self.stage == "connect":
            peers = self.hub.discover(role="sim")
            if (self.ready and len(peers) == 1 and peers[0].identity.endpoint_id == "sim-default"
                    and SIM_CAPABILITY in peers[0].descriptor.capabilities
                    and self.data.get("active_endpoint") == "sim-default" and min(self.frames.values()) >= 8
                    and self.sim.demo_mirror == "independent"):
                if self._host_state.torque_enabled:
                    self.advance("off", "torque_off")
                else:
                    self.advance("off")
        elif self.stage == "off" and elapsed >= .5 and self.ready and not self._host_state.torque_enabled:
            self.reset_id = self.path["sim_reset_id"]
            self.advance("scene", "reset_sim")
        elif (self.stage == "scene" and elapsed > 3 and self.manual and not self.reset_required
              and self.path["sim_reset_id"] == self.reset_id+1 and not self._host_state.torque_enabled):
            self.advance("torque", "torque_on")
        elif self.stage == "torque" and elapsed > 1. and self.moving:
            self.advance("prepare", "prepare")
        elif self.stage == "prepare" and self.phase == "ready" and self.ready:
            self.plan = self.path["plan_id"]
            self.advance("approving")
        elif self.stage == "approving" and self.phase == "ready" and self.ready:
            assert self.plan and self.plan == self.path["plan_id"]
            self.confirmed = self.plan
            if elapsed > 2:
                self.advance("running", "execute", plan_id=self.plan)
        elif self.stage == "running":
            name = self.path.get("stage")
            if name and name not in self.seen:
                self.seen.add(name)
                print(f"[screen] {now-self.started:.2f}s {self.phase} {name}", flush=True)
            if self.phase == "completed":
                result = self.path["sim_evidence"]
                assert result["held"] and result["released"] and result["tick"] == 3469
                print("[screen] solved", result, flush=True)
                self.advance("done")
        elif self.stage == "done" and elapsed > 2.:
            self._workspace_tab_request = "Status"
            self.advance("status")
        elif self.stage == "status" and elapsed > 3. and self.ready:
            self.advance("finished", "torque_off")
        elif self.stage == "finished" and elapsed > 2. and self.ready and not self._host_state.torque_enabled:
            self.off, self._stop = True, True
        if self.stage in ("prepare", "approving", "running") and self.phase in ("failed", "cancelled"):
            raise RuntimeError(self.path)


def main():
    cfg = load_config("/opt/elesim/config/installed.yaml")
    if (cfg.dds.system_id != SIM_SYSTEM or cfg.dds.domain_id != 44 or cfg.endpoint_id != "ui-main"
            or os.environ.get("ELESIM_DEMO_SIM_ONLY") != "1"):
        raise RuntimeError("The visible rehearsal only runs in isolated Sim-only mode")
    with ExitStack() as stack:
        hub = UiPeerHub(endpoint_id=cfg.endpoint_id, settings=cfg.dds)
        stack.callback(hub.close)
        session = DemoSession(ui_id=cfg.endpoint_id, pilot_id=cfg.pilot_id,
                              peer=hub.channel("operator"), pilot_stale_s=TICKET_TTL_S, snapshot_period_s=.05)
        stack.callback(session.close)
        sim = UiSimSession(ui_id=cfg.endpoint_id, sim_id=cfg.sim_id, peer=hub.channel("sim"))
        stack.callback(sim.close)
        screen = Screen(session, sim, hub)
        screen.run(window_title="EleSim Demo")
        if not screen.off:
            raise RuntimeError("Screen rehearsal interrupted")
        print("[screen] PASS", len(screen.gaps), "max UI frame interval", max(screen.gaps), screen.frames)


if __name__ == "__main__":
    main()
