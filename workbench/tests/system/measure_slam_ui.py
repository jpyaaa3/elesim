"""ROS 2 localhost sensor to ImGui framebuffer timing for a passive mapping session.

Separate Sim sensor peer, Pilot and UI processes. The test-only composition
leaves out actuator workflows, motion senders, WebRTC and physics. It uses
real DDS discovery, the simulated motion authority, Pilot's camera relay,
operator request/response path and the desktop UI's shared peer and panel.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import resource
import time
from uuid import uuid4


def _log(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _sim(settings, pilot_id, source, sensors, output, mode, begin, sent, stop):
    from elesim_protocol import (
        CAPABILITY_LIDAR, CAPABILITY_STREAM_RGBD, EndpointDescriptor, MediaStreamDescriptor,
        MEDIA_KIND_RGBD, MEDIA_SECURITY_NONE, MEDIA_TRANSPORT_DDS, PeerClient,
    )
    from workbench.tests.system.measure_slam_pacing import _send

    topic = f"/{settings.system_id}/sim/rgbd"
    stream = MediaStreamDescriptor(MEDIA_TRANSPORT_DDS, MEDIA_KIND_RGBD, topic,
                                   MEDIA_SECURITY_NONE, "encoded-rgbd-v1")
    descriptor = EndpointDescriptor(source, "sim", (CAPABILITY_STREAM_RGBD, CAPABILITY_LIDAR),
                                    streams={"rgbd": stream})
    with (closing(PeerClient(descriptor, settings=settings)) as peer,
          ThreadPoolExecutor(max_workers=1) as publishers):
        boot = peer.node.identity.boot_id
        target, epoch, expiry = "", None, None
        granted, renewals, commands = [], [], 0
        job = None
        next_update = time.monotonic()
        while not stop.is_set():
            peer.heartbeat()
            for item in peer.receive(timeout_ms=5):
                if item.message_type == "lease_granted":
                    if item.payload["pilot_id"] != pilot_id or granted:
                        raise AssertionError("unexpected pilot or repeated grant")
                    target = item.lease_id
                    granted.append(time.monotonic())
                elif item.message_type == "motion_command":
                    commands += 1
                    raise AssertionError("passive mapping issued a motion command")
            if not target:
                continue
            now = time.monotonic()
            lease = peer._motion_authority.active(now=now)
            if lease is None or (epoch is not None and epoch != lease.epoch):
                raise RuntimeError("Sim authority lost during measurement")
            if expiry is not None and expiry != lease.expires_at:
                renewals.append(now)
            epoch, expiry = lease.epoch, lease.expires_at
            if now >= next_update:
                # Independent idle health samples, no actuation or ground truth.
                peer.send("telemetry", target_id=pilot_id, lease_id=target,
                          payload={"device": "sim", "torque_enabled": False})
                next_update = now + .05
            if begin.is_set() and job is None:
                job = publishers.submit(
                    _send, sensors, output, topic, settings.system_id, settings.domain_id, source,
                    boot, "lidar" if mode == "off" else mode, False, require_scan_reader=mode != "off")
            if job is not None and job.done() and not sent.is_set():
                job.result()
                sent.set()
        _log(output/"sim.json", dict(source=source, boot=boot, grants=granted, epoch=epoch,
                                     renewals=renewals, commands=commands))


class _PassiveService:
    """Expose just the mapping session and read-only operator state to the dispatcher."""

    gaze_config = None

    def __init__(self, connection, session):
        self.connection, self.session = connection, session
        self.reader = None
        self.relays = []
        self.start_slam = session.start
        self.pause_slam = session.pause
        self.resume_slam = session.resume
        self.cancel_slam = session.cancel
        self.finish_slam = session.finish
        self.export_slam = session.export

    def selected(self, descriptor):
        from elesim_pilot.slam.laser import LidarSource
        from elesim_pilot.slam.session import Route
        from elesim_pilot.slam.source import available_modes, BrokerSource
        from elesim_pilot.vision.rgbd import DdsRgbdRelay
        from workbench.tests.system.measure_slam_pacing import _Observed

        self.close()
        source, boot, role = (descriptor[k] for k in ("endpoint_id", "instance_id", "role"))
        modes = available_modes(descriptor)
        if role != "sim" or set(modes) != {"lidar", "rgbd"}:
            raise ValueError("unexpected synthetic sensor capabilities")
        settings = self.connection.dds_settings
        topic = descriptor["streams"]["rgbd"]["endpoint"]
        broker = self.connection.rgbd_topic
        for destination, strip in ((broker, False), (broker+"_left", True)):
            relay = DdsRgbdRelay(topic, destination, source_format="encoded-rgbd-v1",
                                 endpoint_id=self.connection.pilot_id + ("-left" if strip else ""),
                                 settings=settings, expected_source_id=source,
                                 expected_boot_id=boot, strip_depth=strip)
            self.relays.append(relay)
            relay.start()

        def open_source(mode):
            lidar = mode == "lidar"
            read = LidarSource if lidar else BrokerSource
            self.reader = _Observed(read(broker+"_left" if lidar else broker, settings, source, boot,
                                         role=role, wrist_digest=self.session.wrist.digest))
            return self.reader

        self.session.bind(Route(source, boot, role, modes, open_source))

    def close(self):
        self.session.bind(None)
        while self.relays:
            self.relays.pop().close()

    @property
    def slam_status(self):
        return self.session.status()

    @property
    def active_endpoint(self):
        return self.connection.active_target

    @property
    def available_endpoints(self):
        return self.connection.endpoints

    def refresh_host_state(self):
        return self.connection.state_sink.snapshot(tx_seq=0)

    def has_client(self):
        return bool(self.active_endpoint)

    def current_control_u(self):
        from elesim_protocol import ControlU
        return ControlU(0., 0., 0., 0.)

    def control_mapping(self):
        return self.connection.mapping

    def _pick_config_effective(self):
        return None

    def pick_e2e_running(self):
        return False

    def wrap_grasp_running(self):
        return False

    def wrap_grasp_result(self):
        return None


def _pilot(settings, pilot_id, source, output, wrist, children, stop):
    from elesim_pilot.connection import PilotConnection
    from elesim_pilot.operator import OperatorDispatcher
    from elesim_pilot.pick.state import PanelState
    from elesim_pilot.remote_state import RemoteState
    from elesim_pilot.slam.session import SlamSession
    from elesim_protocol import SimMappingConfig

    mapping = SimMappingConfig()
    conn = PilotConnection(pilot_id=pilot_id, initial_target=source, mapping=mapping,
                           state_sink=RemoteState(mapping), dds_settings=settings,
                           rgbd_topic=f"/{settings.system_id}/pilot/rgbd")
    ticks, requests, telemetry, states = [], [], [], []
    with ExitStack() as stack:
        session = stack.enter_context(closing(SlamSession(output, wrist)))
        service = stack.enter_context(closing(_PassiveService(conn, session)))
        dispatcher = OperatorDispatcher(PanelState(), service)

        def dispatch(payload):
            start = time.monotonic()
            result = dispatcher.handle(payload)
            call = payload.get("name") or payload["operation"]
            state = result.get("result", {})
            view = state.get("service", {}).get("slam_status", {}) if isinstance(state, dict) else {}
            requests.append(dict(time=start, end=time.monotonic(), op=call, ok=result["ok"],
                                 frames=view.get("frames"), revision=view.get("revision")))
            return result

        conn.on_target_selected = service.selected
        conn.on_target_changed = lambda name: None if name else service.close()
        conn.operator_handler = dispatch
        conn.control_tick = lambda: ticks.append(time.monotonic())
        conn.telemetry_observer = lambda *args, **kwargs: telemetry.append(time.monotonic())
        stack.callback(conn.close)
        conn.start()
        deadline = time.monotonic()+360.
        previous = None
        while not stop.wait(.004):
            if time.monotonic() > deadline or not conn.thread.is_alive():
                raise TimeoutError("Pilot connection stopped or workflow timeout")
            if any(child.exitcode is not None for child in children):
                raise RuntimeError("UI or Sim peer stopped early")
            state = session.status()
            key = (state["phase"], state["revision"], state.get("rgb_frames"), state.get("missing_rgb"))
            if key != previous:
                states.append(dict(time=time.monotonic(), phase=state["phase"], frames=state["frames"],
                                   revision=state["revision"], reason=state["reason"],
                                   seen=(key[2] or 0)+(key[3] or 0)))
                previous = key
            if state["phase"] == "failed":
                raise RuntimeError(state["reason"])
        _log(output/"pilot.json", dict(states=states, ticks=ticks, telemetry=telemetry,
                                      requests=requests, relays=[vars(r._publisher.stats()) for r in service.relays],
                                      observations=service.reader.rows if service.reader else []))


def _score(output, fixture, mode, wrist, icp_points=6000):
    from workbench.tests.system.measure_slam_pacing import _stats, _score as score_sensor

    def read(name):
        return json.loads((output/f"{name}.json").read_text())

    sim, pilot, ui, wire = map(read, ("sim", "pilot", "ui", "wire"))
    times = {r["seq"]: r["due"] for r in wire["frames"]}
    first, last = min(times.values()), max(times.values())
    if not ui["completed"] or not all(r["ok"] and r["image_ok"] for r in wire["frames"]):
        raise AssertionError("incomplete UI or sensor publication")
    if len(sim["grants"]) != 1 or sim["grants"][0] >= ui["begin_time"] or sim["commands"]:
        raise AssertionError("unexpected motion authority or commands")

    def intervals(timestamps, start=first, end=last):
        # Keep any stall crossing a measurement boundary.
        return _stats([1000*(b-a) for a, b in zip(timestamps, timestamps[1:]) if a < end and b > start])

    service_calls = [r["op"] for r in pilot["requests"] if r["op"] != "view_snapshot"]
    if any(not r["ok"] for r in pilot["requests"]):
        raise AssertionError("operator request rejected")
    if (mode == "off" and service_calls) or (mode != "off" and service_calls[:2] != ["start_slam", "finish_slam"]):
        raise AssertionError(f"unexpected UI requests: {service_calls}")
    updates = [r for r in pilot["requests"] if r["op"] == "view_snapshot" and first <= r["time"] <= last]
    summary = dict(mode=mode, digest=wire["digest"], renderer=ui["renderer"], calls=service_calls,
                   session_draws=len(ui["draws"]), input_count=len(times), session_renewals=len(sim["renewals"]),
                   sensor_window_draws=sum(first <= r["time"] <= last for r in ui["draws"]),
                   sensor_window_renewals=sum(first <= t <= last for t in sim["renewals"]),
                   control_ms=intervals(pilot["ticks"]), telemetry_ms=intervals(pilot["telemetry"]),
                   display_ms=intervals([r["time"] for r in ui["draws"]]),
                   snapshot_ms=_stats([1000*(r["end"]-r["time"]) for r in updates]),
                   snapshot_interval_ms=intervals([r["time"] for r in pilot["requests"]
                                                   if r["op"] == "view_snapshot"]))
    if not all(summary[k] for k in ("control_ms", "telemetry_ms", "snapshot_ms", "display_ms")):
        raise AssertionError("incomplete control or UI timing")
    if mode == "off":
        if pilot["observations"] or any(output.glob("slam-*")):
            raise AssertionError("idle trial captured observations")
        return summary
    directory, = output.glob("slam-*")
    sensor = score_sensor(fixture, directory, wrist, mode, pilot["observations"], wire, icp_points)
    # The sensor-only helper's status polling is disabled for this trial.
    for k in ("processing_ms", "due_to_preview_ms"):
        sensor.pop(k)
    _log(output/"sensor.json", sensor)
    accepted = sensor["tracked_seq"]
    presented = {}
    lost = []
    for draw in ui["draws"]:
        revision = draw["revision"]
        if not revision:
            continue
        if (draw["source"], draw["boot"]) != (sim["source"], sim["boot"]):
            raise AssertionError("map displayed for the wrong source")
        if draw["phase"] == "lost":
            if not draw["stale"]:
                raise AssertionError("lost tracking was drawn as live")
            lost.append(draw)
        if draw["phase"] != "tracking" or draw["stale"] or revision in presented:
            continue
        if not (0 < revision == draw["frames"] <= len(accepted)
                and 0 < draw["points"] <= 768 and 0 < draw["path"] <= 256):
            raise AssertionError("inconsistent live preview")
        seq = accepted[revision-1]
        present, cache = draw["time"], draw["cache_time"]
        due = times[seq]
        if cache is None or not due <= cache <= present:
            raise AssertionError(f"bad timestamps for seq {seq}")
        if not draw["tracking_hz"] or not draw["recorded_bytes"] or mode == "lidar" and not draw["scan_points"]:
            raise AssertionError("missing live tracking measurements")
        presented[revision] = dict(seq=seq, revision=revision, time=present, due_to_display_ms=1000*(present-due),
                                   cache_to_display_ms=1000*(present-cache), arrow=draw["arrow_pixels"])
    if not presented or not any((r["arrow"] or 0) > 0 for r in presented.values()):
        raise AssertionError("no rendered live Go2 marker")
    size = sum(p.stat().st_size for p in (directory/"sensors").iterdir())
    loops = len(sensor["accepted_loops"])
    if not any(r["phase"] == "ready" and r["revision"] == len(accepted)+1 and r["points"]
               and r["frames"] == len(accepted) and r["recorded_bytes"] == size and r["accepted_loops"] == loops
               for r in ui["draws"]):
        raise AssertionError("missing optimized preview, loop decisions or recording size")
    summary.update(recorded_bytes=size, accepted_loops=loops, candidate_loops=len(sensor["loops"]))
    if sensor["case"] == "range_outage":
        recovery, = sensor["recoveries"]
        before = accepted.index(recovery["previous_seq"]) + 1
        during = [d for d in lost if d["revision"] == before and d["dropped"] and not d["recoveries"]]
        recovered = [d for d in ui["draws"] if d["phase"] == "tracking" and not d["stale"]
                     and d["revision"] > before and d["recoveries"] == 1 and d["arrow_pixels"]]
        if not during or not recovered or during[-1]["time"] >= recovered[0]["time"]:
            raise AssertionError("no visible loss followed by a fresh pose after range recovery")
        summary.update(outage_draws=len(during), recovery_seq=recovery["seq"],
                       recovery_display_seq=accepted[recovered[0]["revision"]-1],
                       recovery_display_ms=1000*(recovered[0]["time"]-times[recovery["seq"]]))
    if "export_slam" in service_calls:
        start = next(r["time"] for r in pilot["requests"] if r["op"] == "export_slam")
        end = ui["draws"][-1]["time"]
        summary.update(export_control_ms=intervals(pilot["ticks"], start, end), export_s=end-start,
                       export_telemetry_ms=intervals(pilot["telemetry"], start, end))
        if not summary["export_control_ms"] or not summary["export_telemetry_ms"]:
            raise AssertionError("no dispatch or telemetry during export")
    views = list(presented.values())
    _log(output/"presented.json", views)
    summary.update(recorded=sensor["recorded"], missed=sensor["missed"], tracked=len(accepted),
                   displayed_revisions=len(views), stale_lost_draws=len(lost),
                   markers=sum(bool(r["arrow"]) for r in views),
                   display_latency_ms=_stats([r["due_to_display_ms"] for r in views]),
                   cache_to_display_ms=_stats([r["cache_to_display_ms"] for r in views]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("off", "lidar", "rgbd"), default="lidar")
    parser.add_argument("--domain", type=int, default=188)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--icp-points", type=int, choices=(6000, 3072, 1536), default=6000)
    args = parser.parse_args()
    if args.mode != "lidar" and args.icp_points != 6000:
        parser.error("a custom point limit requires LiDAR")
    if args.export and args.mode == "off":
        parser.error("export requires mapping")
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    import cv2
    from elesim_pilot.slam.geometry import Wrist
    from elesim_protocol import DdsRuntimeSettings
    from workbench.research.experiments.slam.perturb_rooms import PLATE
    from workbench.tests.system.slam_ui_driver import run_ui
    from workbench.tests.system.smoke_slam_broker import _LOOPBACK

    cv2.setNumThreads(1)
    ctx = multiprocessing.get_context("spawn")
    output = args.output.absolute()
    output.mkdir(parents=True)
    (output/"dds.xml").write_text(_LOOPBACK)
    system = "mapui_" + uuid4().hex[:10]
    peer, source, ui = "pilot_"+system, "sim_"+system, "ui_"+system
    settings = DdsRuntimeSettings(system_id=system, domain_id=args.domain, vendor_config=str(output/"dds.xml"))
    data = Path("payload/data")
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json", PLATE)
    begin, sent, stop = (ctx.Event() for _ in range(3))
    shared = output, args.mode, begin, sent, stop
    children = []
    try:
        for target, params in (
                (_sim, (settings, peer, source, args.fixture/"sensors", *shared)),
                (run_ui, (settings, peer, ui, source, *shared, args.export, args.icp_points))):
            process = ctx.Process(target=target, args=params)
            process.start()
            children.append(process)
        _pilot(settings, peer, source, output, wrist, children, stop)
    finally:
        stop.set()
        for process in children:
            process.join(12.)
            if process.is_alive():
                process.terminate()
                process.join()
    if any(p.exitcode for p in children):
        raise RuntimeError(f"trial failed, child exit codes {[p.exitcode for p in children]}")
    resources = {}
    for label, target in (("pilot", resource.RUSAGE_SELF), ("children", resource.RUSAGE_CHILDREN)):
        usage = resource.getrusage(target)
        resources[label] = dict(cpu_s=usage.ru_utime + usage.ru_stime, max_rss_kib=usage.ru_maxrss)
    summary = _score(output, args.fixture, args.mode, wrist, args.icp_points)
    if args.mode == "lidar":
        summary["icp_points"] = args.icp_points
    summary["resources"] = resources
    _log(output/"summary.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
