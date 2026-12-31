"""Extra, explicitly selected loopback load for the Genesis SLAM step probe.

A separate Pilot control client owns the lease. The mapping process never
receives a lease, the control peer's telemetry or any evaluation transforms.
"""
from contextlib import closing
from pathlib import Path
from threading import Event
import json
import time

import numpy as np
from scipy.spatial.transform import Rotation


def _save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False)
        f.write("\n")


def _target(initial, sim_time):
    # Four-second out-and-back. Zero velocity at both turning points.
    a = .5 - .5*np.cos(2*np.pi*sim_time/4.)
    return initial + a*np.array([.015, .25, .03, -.025])


def _check_feedback(body, now, *, walking=False):
    stamp = body["measurement_time_s"]
    mono = body["measurement_monotonic_s"]
    q = np.asarray(body["q"], float)
    if (body["q_source"] != "simulated" or q.shape != (4,) or not np.isfinite(q).all()
            or not 0 <= now-mono < .35 or not np.isfinite(stamp) or stamp != body["go2_base_timestamp_s"]
            or body["sim_time_s"] != body["go2_base_sim_time_s"]
            or (not walking and (not np.linalg.norm(body["go2_base_lin_vel_body"]) <= .01
                                 or not np.linalg.norm(body["go2_base_ang_vel"]) <= .05))
            or body.get("safety_fault") or body.get("go2_controller_fault")):
        mode = "walking" if walking else "stationary"
        raise ValueError(f"missing coherent {mode} Sim arm/base feedback")
    return q


def _client(settings, source, boot, pilot_id, output, mapping, mount, moving, ready, stop,
            phase_start=None, vent=False, floor=False):
    from elesim_pilot.connection import PilotConnection
    from elesim_pilot.pick.client import ControlClient
    from elesim_pilot.robot.arm.manual_collision import ManualArmCollision
    from elesim_protocol import default_start_sim_q

    walk = insertion = None
    if vent and floor:
        raise ValueError("choose one wrist trajectory")
    if phase_start is not None or vent or floor:
        from workbench.tests.system.slam_step_walk import Walk, require_loopback
        require_loopback(settings, source, pilot_id)
        if not moving or phase_start is None:
            raise ValueError("phased trial requires simultaneous arm control and a clock")
        if not (vent or floor):
            walk = Walk(phase_start)

    # Axis four is reversed by the deployed assembly relative to bare protocol defaults.
    start = default_start_sim_q(mapping)
    initial = np.array([start.linear_m, start.roll_rad, start.theta1_rad, start.theta2_rad])
    if vent:
        from workbench.tests.system.slam_step_insertion import Insertion
        insertion = Insertion(phase_start, initial)
    if floor:
        from workbench.tests.system.slam_step_floor import FloorScan
        insertion = FloorScan(phase_start, initial)
    body_from_arm = np.eye(4)
    body_from_arm[:3, 3] = mount
    guard = ManualArmCollision(Path("payload/data/models/planning/zed-mini"))
    conn = PilotConnection(pilot_id=pilot_id, initial_target=source, mapping=mapping,
                           state_sink=ControlClient(cfg=mapping), dds_settings=settings)
    received, sent, errors = [], [], []
    previous = initial
    selected = admitted_at = None
    last = -1

    def tick():
        nonlocal selected, admitted_at, previous, last
        if errors or stop.is_set():
            return
        try:
            route = conn.motion_route()
            if selected is not None and route != selected:
                raise RuntimeError("control route changed")
            if not all(route):
                return
            if route[:2] != (source, boot) or conn.manual_target_role(route) != "sim":
                raise RuntimeError("refusing a different Sim boot or non-Sim route")
            if selected is None:
                selected = route
                admitted_at = time.monotonic()
            # Sim measurements are deliberately distinct from hardware q.
            if conn._arm_frame_route != route:
                return
            body = conn.trajectory_telemetry
            step = body.get("sim_step_count")
            if step is None or step == last or body.get("measurement_monotonic_s", 0) < admitted_at:
                return
            now = time.monotonic()
            q = _check_feedback(body, now, walking=walk is not None)
            if step < last:
                raise RuntimeError("simulation restarted")
            last = step
            stamp = body["measurement_monotonic_s"]
            feedback, velocity = {}, {}
            if phase_start is not None:
                if received and stamp <= received[-1]["stamp"]:
                    raise RuntimeError("simulation measurement clock did not advance")
            if walk is not None:
                speed, feedback = walk.sample(body)
                velocity = dict(go2_vel=speed)
            if insertion is not None:
                goal, feedback = insertion.sample(body, q)
            received.append(dict(t=now, step=step, sim=body["sim_time_s"], stamp=stamp,
                                 q=q.tolist(), **feedback))
            if moving:
                if insertion is None:
                    goal = _target(initial, body["sim_time_s"])
                base = np.eye(4)
                base[:3, 3] = body["go2_base_pos"]
                base[:3, :3] = Rotation.from_euler("xyz", body["go2_base_rpy"]).as_matrix()
                guard.require_path(q, goal, base @ body_from_arm, body_from_arm, previous=previous)
                # One certified target keeps the simultaneous manual inputs
                # on the same lease and preserves Sim's .5 s teleop expiry.
                origin = "go2_teleop" if walk is not None else "slider"
                target = dict(command="target", source=origin, q=goal.tolist(), **velocity)
                conn.send_manual_arm(target, route, deadline=stamp+.35)
                sent.append(dict(t=time.monotonic(), step=step, q=goal.tolist(), **velocity))
                previous = goal
            if insertion is None or insertion.ready:
                ready.set()
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

    try:
        with closing(conn):
            conn.control_tick = tick
            conn.start()
            while not stop.wait(.05):
                if errors or not conn.thread.is_alive():
                    raise RuntimeError(errors or "control peer died")
    finally:
        _save(output/"control.json", dict(received=received, sent=sent, errors=errors,
                                           source=source, boot=boot, peer=pilot_id))


class Trial:
    """Own only the simulation motion client and the Sim DDS endpoint."""

    vent = False
    floor = False

    def __init__(self, stack, args, bundle, ctx, settings, source, topic, cfg):
        from elesim_sim.control_state import SimulationStateSource
        from elesim_sim.endpoint import SimEndpoint
        from elesim_sim.main import _rgbd_descriptor
        from elesim_sim.simulation.arm_clearance import ArmClearance
        from elesim_sim.simulation.operator_control import SimulationOperatorMailbox
        from elesim_sim.telemetry import RuntimeTelemetry

        self.phase_start = None
        self.vent = args.control == "vent"
        self.floor = args.control == "floor"
        peer = "pilot_" + settings.system_id
        if args.control == "walk" or self.vent or self.floor:
            from workbench.tests.system.slam_step_walk import require_loopback
            if self.floor:
                from workbench.tests.system.slam_step_floor import require_profile
            elif self.vent:
                from workbench.tests.system.slam_step_insertion import require_profile
            else:
                from workbench.tests.system.slam_step_walk import require_profile
            require_loopback(settings, source, peer)
            require_profile(args, bundle, cfg)
            self.phase_start = ctx.Value("q", -1)
        elif (args.control not in ("feedback", "arm") or not args.fixed
                or settings.network_interface != "lo" or settings.static_peers != ("127.0.0.1",)
                or source != "sim_" + settings.system_id or not settings.system_id.startswith("slam_step_")):
            raise ValueError("the arm probe requires a fixed isolated synthetic Sim")
        self.moving = args.control in ("arm", "walk", "vent", "floor")
        self.output = args.output
        self.commands = []
        self.ready, self.stop = ctx.Event(), ctx.Event()
        self.scene_ready = Event()
        commands = self.commands

        class Endpoint(SimEndpoint):
            def _apply_motion_locked(self, message):
                if message.source_id != peer:
                    return False, "unexpected_probe_source"
                ok, reason = super()._apply_motion_locked(message)
                velocity = (dict(go2_vel=message.payload["go2_vel"]) if "go2_vel" in message.payload else {})
                commands.append(dict(t=time.monotonic(), seq=message.seq, ok=ok,
                                     reason=reason, q=message.payload.get("q"), **velocity))
                return ok, reason

        data = Path("payload/data/models")
        clearance = ArmClearance(data/"planning/zed-mini", bundle.spawn_config,
                                  assembly=data/"assemblies/zed-mini")
        state = SimulationStateSource(bundle.mapping_config, arm_clearance=clearance,
                                      linear_velocity_enabled=True,
                                      home_gait_enabled=bundle.go2_locomotion_config.home_gait_enabled)
        mailbox = SimulationOperatorMailbox()
        self.media = None
        options = dict(streams={})
        if getattr(args, "media", False):
            from workbench.tests.system.slam_step_media import Media
            self.media = Media(stack, ctx, settings, source, args.output, cfg,
                               record=getattr(args, "panel", False))
            options = self.media.endpoint_options
        options["streams"]["rgbd"] = _rgbd_descriptor(topic=topic, secure=False, format="encoded-rgbd-v1")
        endpoint = Endpoint(endpoint_id=source, state=state, settings=settings, lidar_enabled=True,
            simulation_session_ready_provider=lambda: (self.scene_ready.is_set(), "building"),
            operator_mailbox=mailbox, **options)
        stack.callback(endpoint.close)
        endpoint.start()
        self.boot = endpoint.peer_identity.boot_id
        self.options = dict(state_source=state, operator_mailbox=mailbox,
                            runtime_ready_event=self.scene_ready,
                            feedback_publisher=RuntimeTelemetry(endpoint.publish_telemetry),
                            simulation_status_publisher=endpoint.publish_simulation_status)
        if self.media is not None:
            self.media.begin(self.boot)
            self.options.update(video_mailboxes=self.media.video_mailboxes)
        self.client = ctx.Process(target=_client, args=(settings, source, self.boot, peer,
            args.output, bundle.mapping_config, bundle.spawn_config.go2_mount_offset_m, self.moving,
            self.ready, self.stop, self.phase_start, self.vent, self.floor))
        self.client.start()
        stack.callback(self.close)

    def set_phase(self, phase, sim_step_count):
        if self.phase_start is not None:
            active = ("on",) if self.vent or self.floor else ("quiet", "off", "on")
            self.phase_start.value = sim_step_count if phase in active else -1

    def close(self):
        self.stop.set()
        self.client.join(6.)
        if self.client.is_alive():
            self.client.terminate()
            self.client.join(3.)
        _save(self.output/"motion.json", self.commands)
        if self.client.exitcode:
            raise RuntimeError(f"control peer exited {self.client.exitcode}")

    def report(self, stamps):
        self.stop.set()
        self.client.join(6.)
        if self.client.exitcode != 0:
            raise RuntimeError("control peer failed to stop cleanly")
        log = json.loads((self.output/"control.json").read_text())
        if log["errors"] or any(not c["ok"] for c in self.commands):
            raise AssertionError("control or Sim admission failed")
        result = {}
        for phase, (start, end) in stamps.items():
            def window(rows):
                return [item for item in rows if start["t"] <= item["t"] < end["t"]]
            samples, commands = window(log["received"]), window(self.commands)
            if len(samples) < 2 or (self.moving and len(commands) < 2):
                raise AssertionError("missing measured motion or feedback")
            span = np.ptp([s["q"] for s in samples], axis=0)
            if self.moving and not (self.vent or self.floor) and (span[0] < .005 or span[1] < .10):
                raise AssertionError(f"arm did not follow the excursion: {span}")
            result[phase] = dict(received=len(samples), sent=len(window(log["sent"])),
                admitted=len(commands), span=span.tolist(),
                age_ms=np.percentile([1000*(s["t"]-s["stamp"]) for s in samples], [50,95,99,100]).tolist())
            if self.floor:
                from workbench.tests.system.slam_step_floor import summarize
                result[phase]["floor"] = summarize(phase, samples, commands)
            elif self.vent:
                from workbench.tests.system.slam_step_insertion import summarize
                result[phase]["vent"] = summarize(phase, samples, commands)
            elif getattr(self, "phase_start", None) is not None:
                from workbench.tests.system.slam_step_walk import summarize
                result[phase]["walk"] = summarize(phase, samples, commands)
        return result
