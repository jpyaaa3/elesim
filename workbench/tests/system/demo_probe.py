"""Drive the installed UI session in a closed rehearsal with a fake arm."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import math
import os
from statistics import median
import time

from elesim_protocol.exhibition import AXES, SIM_CAPABILITY, SIM_SYSTEM, TICKET_TTL_S
from elesim_ui.config import load_config
from elesim_ui.demo_session import DemoSession
from elesim_ui.peer_runtime import UiPeerHub
from elesim_ui.sim_session import SIMULATION_STREAMS, UiSimSession


HOME = (-.12, 0., -math.radians(34.), math.radians(34.))


def log(message):
    print(f"[probe] {time.monotonic():.3f} {message}", flush=True)


class Trial:
    mirror = "measured"
    def __init__(self, hub, session, sim, previews=()):
        self.hub, self.ui, self.sim = hub, session, sim
        self.previews = previews
        self.rtt = []
        self.robot = None
        self.stages = set()

    def fixture(self):
        robots = self.hub.discover(role="robot")
        if len(robots) != 1:
            return False
        peer = robots[0]
        if peer.identity.endpoint_id != "robot-go2" or "demo.fixture.v1" not in peer.descriptor.capabilities:
            raise RuntimeError("Only the non-actuating fixture may participate")
        if self.robot is None:
            self.robot = peer.identity
        return peer.identity == self.robot

    def wait(self, description, predicate, timeout=6):
        end = time.monotonic()+timeout
        while True:
            self.status, self.data = self.ui.view()
            self.host = self.data.get("current_host_state")
            self.path = self.data.get("arm_trajectory", {})
            self.q = self.path.get("arm_command", {}).get("measured")
            self.phase = self.path.get("phase")
            self.generation = self.path.get("demo_generation")
            stage = self.path.get("stage")
            if stage and stage not in self.stages:
                log(f"{self.phase} {stage} index={self.path.get('waypoint')}")
                self.stages.add(stage)
            if self.status.last_failure:
                raise RuntimeError(self.status.last_failure)
            if predicate():
                return
            if time.monotonic() > end:
                raise TimeoutError(f"{description} {self.status} {self.phase} {self.q} "
                                   f"{self.path.get('reason')} {self.path.get('blocked')} "
                                   f"{self.sim.connected_streams} {self.sim.demo_mirror}")
            time.sleep(.015)

    def ready(self):
        return (self.status.pilot_online and self.data.get("demo_ticket") and self.host
                and self.generation and self.data.get("active_endpoint") == "robot-go2"
                and getattr(self.host, "device", "") == "trial-no-hardware" and self.fixture())

    def send(self, action, **kwargs):
        self.wait("fresh rehearsal fixture", self.ready, 12)
        start = time.monotonic()
        request = self.ui.command(action, displayed_generation=self.generation, **kwargs)
        self.wait("Pilot acceptance", lambda: request in self.status.last_action
                  and "Pilot accepted request" in self.status.last_action)
        elapsed = 1000*(time.monotonic()-start)
        self.rtt.append(elapsed)
        log(f"{action} {kwargs} ui_to_pilot_ack_ms={elapsed:.1f}")
        ack = time.monotonic()
        self.wait("snapshot following ACK", lambda: self.status.last_snapshot_age_s < time.monotonic()-ack)
        return start

    def home(self):
        return self.q and all(abs(a-b) < 1e-5 for a,b in zip(self.q, HOME))

    def media(self):
        def frames():
            return (self.sim.demo_mirror == self.mirror and all(self.sim.frame(s) is not None
                    for s in SIMULATION_STREAMS))
        self.wait("remote streams", frames, 45)
        first = [self.sim.frame_version(s) for s in SIMULATION_STREAMS]
        self.wait("video refresh", lambda: frames() and all(self.sim.frame_version(s) != v
                  for s, v in zip(SIMULATION_STREAMS, first)))
        log(f"remote {self.mirror} {[(s, self.sim.frame(s).shape) for s in SIMULATION_STREAMS]}")
        if self.previews:
            before = [c.frame_version for c in self.previews]
            self.wait("stereo preview", lambda: all(c.status == "LIVE" and c.frame_version > n
                      for c,n in zip(self.previews, before)), 18)
            for index, camera in enumerate(self.previews):
                assert camera.source_id == "robot-go2" and camera.frame.shape == (480, 640, 3)
                assert camera.frame[:, :, index*2].mean() > 150
                assert camera.frame[:, :, 2-index*2].mean() < 60
            log("stereo 640x480 left B / right R in correct order")

    def manual(self):
        if not self.host.torque_enabled:
            self.send("torque_on")
            self.wait("torque", lambda: self.ready() and self.host.torque_enabled)
        if not self.home():
            self.send("home")
            self.wait("start at home", self.home)
        for index, (name, value) in enumerate(zip(AXES, (239., 181., 11., 11.))):
            initial = self.q
            started = self.send("slider", axis=name, value=value)
            self.wait(name, lambda: self.ready() and self.q and abs(self.q[index]-initial[index]) > 1e-6)
            assert all(abs(q-old) < 1e-5 for j,(q,old) in enumerate(zip(self.q,initial)) if j != index)
            log(f"{name} feedback_ms={1000*(time.monotonic()-started):.1f} q={self.q}")
        for closed in (True, False):
            self.send("close" if closed else "open")
            self.wait("claw", lambda: self.ready() and self.host.claw_closed is closed)
        self.send("home")
        self.wait("measured home", self.home)

    def cycle(self, *, stop=False, fault=None):
        self.stages.clear()
        self.send("prepare")
        self.wait("ready", lambda: self.phase in {"ready", "failed", "cancelled"}, 60)
        if self.phase != "ready":
            raise RuntimeError(self.path)
        generation = self.generation
        self.send("execute", plan_id=self.path["plan_id"])
        self.wait("streaming", lambda: self.phase in {"failed", "cancelled"}
                  or self.phase == "executing" and self.path["waypoint"] >= 20)
        if self.phase != "executing":
            raise RuntimeError(self.path)
        if fault:
            boot = self.robot
            if fault == "ui":
                # Stop repainting while the DDS session thread remains connected.
                time.sleep(1.65)
            self.wait("automatic interruption", lambda: self.phase in ("failed","cancelled"), 9)
            log(f"{fault} interrupted at {self.path['waypoint']} reason={self.path.get('reason')}")
            assert 20 <= self.path["waypoint"] < 180
            if fault == "restart":
                self.robot = None
                if self.previews:
                    self.wait("stale cameras", lambda: all(c.status != "LIVE" for c in self.previews))
                    log("old camera frames marked stale")
            settle_at = time.monotonic() + 1.2
            self.wait("fresh feedback after fault", lambda: time.monotonic() > settle_at and self.ready()
                      and generation != self.generation, 18)
            if fault == "restart":
                assert self.robot != boot and not self.host.torque_enabled
                if self.previews:
                    self.media()
                self.send("torque_on")
                self.wait("torque", lambda: self.ready() and self.host.torque_enabled)
            settled = tuple(self.q)
            until = time.monotonic()+.7
            def still():
                if self.phase not in ("failed", "cancelled") or not self.q or tuple(self.q) != settled:
                    raise RuntimeError("Feedback lost or changed before new approval")
                return time.monotonic() > until
            self.wait("no replay", still)
            self.send("home")
            self.wait("home after fault", self.home)
            log(f"{fault} recovered with no replay")
            return
        if stop:
            self.send("stop")
            self.wait("new authority after explicit stop", lambda: self.ready()
                      and generation != self.generation and self.phase in ("cancelled","failed"), 12)
            self.send("home")
            self.wait("home after stop", self.home)
            log("stop and fresh lease")
            return
        self.wait("cycle complete", lambda: self.phase in {"failed","cancelled","completed"}, 150)
        if self.phase != "completed" or not self.home():
            raise RuntimeError(self.path)
        assert {"Approach", "Hold", "Lower and unwrap", "Checked return to Home"} <= self.stages
        log("cycle returned to measured Home" if self.mirror == "independent"
            else "cycle returned to measured fixture Home")

    def run(self, args):
        self.wait("initial fixture", self.ready, 20)
        log(f"connected q={self.q}")
        if not args.skip_media:
            self.media()
        assert self.path["sport_available"] and self.fixture()
        for pose in ("stand_up", "stand_down", "stand_up", "sit_down", "stand_up"):
            self.send("sport_pose", pose=pose)
        for velocity in ([.8, 0., 0.], [-.8, 0., 0.], [0., .35, 0.], [0., -.35, 0.],
                         [0., 0., .8], [0., 0., -.8]):
            def velocity_is(expected):
                if not self.ready():
                    return False
                return [*self.host.go2_base_lin_vel_body[:2], self.host.go2_base_ang_vel[2]] == expected

            # A held key streams latest-only commands. A Pilot ACK alone
            # cannot prove reception by the non-actuating Robot peer.
            for _ in range(4):
                self.send("sport_move", velocity=velocity)
                if velocity_is(velocity):
                    break
            self.wait("fixture velocity", lambda: velocity_is(velocity), .22)
            self.send("sport_stop")
            self.wait("fixture zero", lambda: velocity_is([0.]*3), .27)
            log(f"fixture confirmed velocity {velocity} then zero")
        assert not self.path["sport_moving"]
        self.manual()
        for fault in args.faults:
            self.cycle(fault=fault)
        if args.interrupt:
            self.cycle(stop=True)
        for _ in range(args.cycles):
            self.cycle()
        self.send("torque_off")
        self.wait("off", lambda: self.ready() and not self.host.torque_enabled)
        log(f"PASS actions={len(self.rtt)} median_ack_ms={median(self.rtt):.1f} "
            f"max_ack_ms={max(self.rtt):.1f}")


class SimTrial(Trial):
    """Three installed roles. Never select a Robot or accept mock telemetry."""

    mirror = "independent"

    def ready(self):
        if self.hub.discover(role="robot"):
            raise RuntimeError("Unexpected Robot on the isolated Sim graph")
        peers = self.hub.discover(role="sim")
        return (self.status.pilot_online and self.data.get("demo_ticket") and self.host and self.generation
                and self.data.get("active_endpoint") == "sim-default" and len(peers) == 1
                and peers[0].identity.endpoint_id == "sim-default"
                and SIM_CAPABILITY in peers[0].descriptor.capabilities)

    def home(self):
        return self.q and all(abs(a-b) <= limit for a,b,limit in zip(
            self.q, HOME, (.001, math.radians(4.), .015, .015)))

    def reset(self):
        if self.host.torque_enabled:
            self.send("torque_off")
            self.wait("Sim torque off", lambda: self.ready() and not self.host.torque_enabled)
        reset_id = self.path["sim_reset_id"]
        self.send("reset_sim")
        self.wait("Sim reset", lambda: self.ready() and not self.host.torque_enabled
                  and self.path.get("sim_reset_id") == reset_id+1 and not self.path.get("reset_required")
                  and self.home() and self.host.claw_closed is False, 20)
        self.send("torque_on")
        self.wait("Sim torque enabled", lambda: self.ready() and self.host.torque_enabled)

    def interrupt(self, *, ui=False):
        self.send("prepare")
        self.wait("prepare for interruption", lambda: self.phase in {"ready","failed","cancelled"}, 60)
        if self.phase != "ready":
            raise RuntimeError(self.path)
        generation = self.generation
        self.send("execute", plan_id=self.path["plan_id"])
        self.wait("running", lambda: self.phase in {"failed","cancelled"} or self.path["waypoint"] >= 40, 10)
        assert self.phase == "executing", self.path
        if ui:
            time.sleep(1.65)
        else:
            self.send("stop")
        self.wait("control revoked", lambda: self.ready() and self.generation != generation
                  and self.phase in {"failed","cancelled"} and not self.host.torque_enabled, 15)
        index = self.path["waypoint"]
        assert 40 <= index < 170, self.path
        end = time.monotonic()+1.
        self.wait("no replay", lambda: time.monotonic() > end)
        assert self.path["waypoint"] == index and not self.host.torque_enabled
        assert self.path["reset_required"]
        log(f"{'UI loss' if ui else 'stop'} at {index}, Sim torque off, no replay")
        self.reset()

    def run(self, args):
        self.wait("isolated Sim feedback", self.ready, 130)
        log(f"sim-only connected q={self.q}")
        if not args.skip_media:
            self.media()
        self.reset()
        self.manual()
        if args.interrupt:
            self.interrupt()
        if "ui" in args.faults:
            self.interrupt(ui=True)
        for cycle in range(args.cycles):
            if cycle:
                self.reset()
            start = time.monotonic()
            self.cycle()
            proof = self.path["sim_evidence"]
            assert proof["held"] and proof["released"] and proof["floor"] and not proof["contact"]
            assert proof["tick"] == 3469 and proof["held_fraction"] >= .8 and proof["held_slip_m"] <= .01
            assert proof["best_hold_s"] >= 5 and proof["peak_clearance_m"] >= .02
            log(f"Sim cycle {cycle+1} elapsed_s={time.monotonic()-start:.2f} evidence={proof}")
        self.send("torque_off")
        self.wait("off", lambda: self.ready() and not self.host.torque_enabled)
        log(f"PASS Sim cycles={args.cycles} actions={len(self.rtt)} "
            f"median_ack_ms={median(self.rtt):.1f} max_ack_ms={max(self.rtt):.1f}")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--sim-only", action="store_true")
    parser.add_argument("--interrupt", action="store_true")
    parser.add_argument("--skip-media", action="store_true")
    parser.add_argument("--stereo", action="store_true")
    parser.add_argument("--faults", nargs="*", choices=("stale","silent","restart","ui"), default=[])
    args = parser.parse_args()
    cfg = load_config("/opt/elesim/config/installed.yaml")
    if args.sim_only:
        if (os.environ.get("ELESIM_DEMO_SIM_ONLY") != "1" or cfg.dds.system_id != SIM_SYSTEM
                or cfg.dds.domain_id != 44 or cfg.endpoint_id != "ui-main"
                or args.stereo or set(args.faults) - {"ui"}):
            raise RuntimeError("Sim probe requires isolated Sim-only without Robot")
    elif (os.environ.get("ELESIM_DEMO_TRIAL") != "1" or cfg.dds.system_id != "elesim_demo_trial"
          or cfg.dds.domain_id != 43 or cfg.endpoint_id != "ui-main"):
        raise RuntimeError("Refusing to run outside an isolated UI rehearsal")
    with ExitStack() as stack:
        hub = UiPeerHub(endpoint_id=cfg.endpoint_id, settings=cfg.dds)
        stack.callback(hub.close)
        session = DemoSession(ui_id=cfg.endpoint_id, pilot_id=cfg.pilot_id,
                              peer=hub.channel("operator"), pilot_stale_s=TICKET_TTL_S, snapshot_period_s=.05)
        stack.callback(session.close)
        sim = UiSimSession(ui_id=cfg.endpoint_id, sim_id=cfg.sim_id, peer=hub.channel("sim"))
        stack.callback(sim.close)
        previews = ()
        if args.stereo:
            from elesim_ui.exhibition import robot_previews
            previews = robot_previews(cfg, hub, stack)
        (SimTrial if args.sim_only else Trial)(hub, session, sim, previews).run(args)


if __name__ == "__main__":
    run()
