"""Measure headless Genesis physics deadlines alongside a separate live SLAM process.

Use the Go2+ZED model, runtime loop, latest-only virtual sensors and ROS 2
loopback. No hardware. Only the opt-in control probe requests a Sim motion lease.
The fixed-base diagnosis excludes locomotion control. The optional walk trial
uses the configured free base with an isolated manual client. Both mapping
phases publish the same sensor streams. The optional quiet phase keeps the
workers running but submits no sensor requests. The vent trial retains
synchronized optional wrist depth while tracking the fixed body with LiDAR.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from dataclasses import replace
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import time
from unittest.mock import patch
from uuid import uuid4


def _native_cpu_loop(run, torch):
    """Measure the CPU solver without PyTorch's per-call device override."""
    def loop(runtime):
        device = torch.get_default_device()
        if device != torch.device("cpu") or torch.empty(0).device != device:
            raise RuntimeError("native CPU trial requires the Genesis CPU default")
        # Genesis has already initialized its CPU device on this thread.
        # Keep the explicit setting outside the timed loop, even on a fault.
        torch.set_default_device(None)
        try:
            if torch.empty(0).device != device:
                raise RuntimeError("implicit tensor allocation moved off CPU")
            return run(runtime)
        finally:
            torch.set_default_device(device)

    return loop


def _save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


class _WalkTruth:
    """Collect the exact pose used for ray casting on the sensor worker.

    Scan and publish run sequentially in the same LidarWorker. A failed
    publication or an invalidated scene must never create a truth node.
    The evaluator file is written only after the separate Pilot exits.
    """

    def __init__(self, source, boot, names):
        self.source, self.boot = source, boot
        self.names = tuple(names)
        self.pending = self.mount = self.calibration = None
        self.samples = []
        self.errors = []

    def rendered(self, sample):
        self.pending = sample

    def published(self, scan):
        sample, self.pending = self.pending, None
        if (sample is None or (scan.source_id, scan.source_boot_id) != (self.source, self.boot)
                or scan.ts != sample.capture_time_s or scan.raw_time_s != scan.ts
                or (self.samples and scan.seq <= self.samples[-1]["seq"])):
            self.errors.append("published scan has no unique source snapshot")
            return
        mount = scan.body_from_lidar.tolist()
        if self.mount is None:
            self.mount, self.calibration = mount, scan.calibration_id
        if (self.mount != mount or scan.calibration_id != self.calibration
                or sample.robot_joint_positions is None
                or len(sample.robot_joint_positions) != len(self.names)):
            self.errors.append("changed sensor calibration or joint layout")
            return
        self.samples.append(dict(seq=scan.seq, capture_time_s=sample.capture_time_s,
            sim_time_s=sample.sim_time_s, sim_step=sample.sim_step, epoch=sample.epoch,
            root_pos=sample.root_pos, root_quat_wxyz=sample.root_quat_wxyz,
            robot_joint_positions=sample.robot_joint_positions, arm_q=sample.arm_q))

    def save(self, output, publications):
        _save(output/"truth.json", dict(source=self.source, boot=self.boot,
            robot_joint_names=self.names, T_BL=self.mount, lidar_calibration=self.calibration,
            samples=self.samples))
        if (self.errors or not self.samples or
                [s["seq"] for s in self.samples] != [p["seq"] for p in publications if p["ok"]]):
            raise AssertionError(f"missing or inconsistent ground truth: {self.errors[:2]}")


def _wrist_rate(args, default_hz, inspection):
    """Set equal capture periods without changing either association tolerance."""
    return args.lidar_hz if inspection or getattr(args, "match_wrist_rate", False) else default_hz


def _inspection_schedule(args):
    """Reserve one second for admission before the requested motion window."""
    if getattr(args, "control", None) == "floor":
        if (not args.fixed or args.rgb_only or args.inspection_room or getattr(args, "painted", False)
                or args.steps < 1200 or not 5. <= args.lidar_hz <= 9.
                or (args.steps + 100) * .01 * args.lidar_hz > 128):
            raise ValueError("floor scan needs fixed base, room, depth, >=1200 steps and 5-9 Hz within 128 images")
        return True
    if getattr(args, "control", None) != "vent":
        if getattr(args, "painted", False):
            raise ValueError("painted fixture requires vent insertion")
        return False
    if not args.fixed or args.inspection_room or args.rgb_only:
        raise ValueError("vent requires a fixed body, the open duct scene and wrist depth")
    if args.steps < 600 or args.lidar_hz < 5.:
        raise ValueError("vent requires at least 600 steps and LiDAR at 5 Hz or faster")
    if (args.steps + 100) * .01 * args.lidar_hz > 128:
        raise ValueError("vent exceeds the 128 depth exposure budget including admission")
    return True


def _pilot(settings, source, boot, topic, output, icp_points, ready, start, tracked, stop, panel_feed=None,
           inspection=False):
    import cv2
    import numpy as np
    from elesim_pilot.slam.geometry import Wrist
    from elesim_pilot.slam.laser import LidarSource
    from elesim_pilot.slam.session import Route, SlamSession
    from elesim_pilot.vision.rgbd import DdsRgbdRelay, edge

    cv2.setNumThreads(1)
    data = Path("payload/data")
    plate = np.eye(4)
    plate[:3, 3] = (.315, 0., .087)
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json", plate)
    left = f"/{settings.system_id}/pilot/rgbd_left"
    with ExitStack() as stack:
        relay = stack.enter_context(closing(DdsRgbdRelay(
            topic, left, source_format="encoded-rgbd-v1", endpoint_id="pilot_step",
            settings=settings, expected_source_id=source, expected_boot_id=boot, strip_depth=not inspection)))
        # Inspect transport before the preview relay strips depth. These are
        # encoded payload bytes, excluding middleware headers and retransmits.
        wire = dict(samples=0, with_depth=0, color_bytes=0, depth_bytes=0)
        downstream = relay._publisher.submit if inspection else edge._without_depth_for_preview

        def count_payload(frame):
            wire["samples"] += 1
            wire["with_depth"] += int(frame.has_depth)
            wire["color_bytes"] += len(frame.color_payload)
            wire["depth_bytes"] += len(frame.depth_payload)
            return downstream(frame)

        if inspection:
            stack.enter_context(patch.object(relay._publisher, "submit", count_payload))
        else:
            stack.enter_context(patch.object(edge, "_without_depth_for_preview", count_payload))
        relay.start()
        session = stack.enter_context(closing(SlamSession(output, wrist, icp_points=icp_points)))
        reader = LidarSource(left, settings, source, boot, role="sim", wrist_digest=wrist.digest,
                             inspection=inspection)
        request = "lidar_inspection" if inspection else "lidar"
        modes = ("lidar", "rgbd", request) if inspection else (request,)

        def open_reader(mode):
            if mode != request:
                raise ValueError("unexpected SLAM capture mode")
            return reader

        session.bind(Route(source, boot, "sim", modes, open_reader))
        ready.set()
        while not start.wait(.1):
            if stop.is_set():
                return
        session.start(request)
        rows = []
        previous = None
        try:
            while not stop.wait(.01):
                state = session.status()
                if panel_feed is not None:
                    panel_feed.submit(state)
                key = (state["phase"], state["frames"], state["dropped"])
                if key != previous:
                    rows.append(dict(t=time.perf_counter(), **{
                        k: state.get(k) for k in ("phase", "frames", "dropped", "reason", "rgb_frames",
                                                  "scan_points", "pair_skew_ms", "latency_ms", "tracking_hz",
                                                  "missing_rgb", "recoveries", "inspection_frames")}))
                    previous = key
                if state["phase"] == "failed":
                    raise RuntimeError(state["reason"])
                if state["phase"] == "tracking" and state["frames"] >= 3 and state.get("rgb_frames", 0):
                    tracked.set()
            session.finish()
            deadline = time.monotonic() + 90.
            while session.status()["phase"] != "ready":
                state = session.status()
                if state["phase"] == "failed" or time.monotonic() > deadline:
                    raise RuntimeError(f"could not finish SLAM: {state['reason']}")
                time.sleep(.05)
        finally:
            _save(output/"pilot.json", dict(rows=rows, wire=dict(wire), reader=reader.diagnostics,
                                            relay=vars(relay._publisher.stats())))
        root, = output.glob("slam-*")
        meta = json.loads((root/"sensors/manifest.json").read_text())
        if (("depth_m" in meta["channels"]) != inspection or
                not {"bgr", "lidar"}.issubset(meta["channels"])):
            raise AssertionError("unexpected SLAM recording channels")


class _FixtureContacts:
    """Count unordered robot / imported geometry pairs at each solved step."""

    def __init__(self, app):
        self.details = []
        self.names = {}
        self.robot = app.sim_scene.mover.entity
        self.solver = self.robot._solver
        entities = app.imported_scene_entities
        # Neither visual layer has contact geometry. Schema 3 adds the wrist layer.
        expected = {"environment_visual", "environment_collision"}
        if set(entities) in (expected, expected | {"environment_inspection"}):
            self.fixture = (entities["environment_collision"],)
            self.names = {link.idx: link.name for link in self.robot.links}
        else:
            self.fixture = tuple(entities.values())
        if (not self.fixture or self.solver.n_envs != 0
                or any(e._solver is not self.solver or e.geom_start >= e.geom_end
                       for e in (self.robot, *self.fixture))):
            raise ValueError("missing unbatched collision geometry for the duct or robot")

    def count(self, *, terrain=False, raw=None):
        import numpy as np

        if raw is None:
            raw = self.solver.collider.get_contacts(as_tensor=True, to_torch=True, is_padded=False)
        a, b = (np.asarray(raw[name]) for name in ("geom_a", "geom_b"))
        if a.shape != b.shape or a.ndim != 1 or a.dtype.kind not in "iu" or b.dtype.kind not in "iu":
            raise ValueError("unexpected contact geometry index layout")

        def inside(e, col):
            return (e.geom_start <= col) & (col < e.geom_end)

        left, right = inside(self.robot, a), inside(self.robot, b)
        hit = np.zeros(a.shape, bool)
        for e in self.fixture:
            hit |= (left & inside(e, b)) | (right & inside(e, a))
        self.details = []
        if not self.names or not np.any(hit):
            return int(hit.sum())

        # In the painted fixture the floor is an imported mesh, too. Count
        # only the four named foot links in the central floor patch as support.
        idx = np.flatnonzero(hit)
        links = np.where(left, np.asarray(raw["link_a"]), np.asarray(raw["link_b"]))
        points = np.asarray(raw["position"])
        if links.shape != a.shape or points.shape != (len(a), 3) or not np.isfinite(points[idx]).all():
            raise ValueError("missing contact witness")
        if terrain:
            forces = np.asarray(raw["force"])
            if forces.shape != points.shape or not np.isfinite(forces[idx]).all():
                raise ValueError("invalid terrain contact force")
        # Apply the patch test in one batch, retaining NumPy's scalar
        # promotion at the .01 and .60 boundaries (including float32).
        xyz = points[idx]
        dtype = np.result_type(xyz[0, 0], .60)
        bounds = np.array((.60, .60, .01), dtype=dtype)
        inside_patch = (np.abs(xyz).astype(dtype, copy=False) < bounds).all(axis=1)
        obstacle = 0
        for link, point, inside_floor in zip(links[idx].tolist(), xyz.tolist(), inside_patch.tolist()):
            name = self.names[int(link)]
            floor = inside_floor and name in {"FL_foot", "FR_foot", "RL_foot", "RR_foot"}
            obstacle += int(not floor)
            self.details.append(dict(link=name, xyz=point, foot_floor=floor))
        if terrain:
            # Keep the per-vector dot reduction of norm(v). Reducing along
            # an array axis can change the last bits of a force witness.
            if forces.dtype in (np.float32, np.float64):
                norms = np.sqrt([v.dot(v) for v in forces[idx]]).tolist()
            else:
                norms = [float(np.linalg.norm(forces[i])) for i in idx]
            for detail, norm in zip(self.details, norms):
                detail["force_norm"] = norm
        return obstacle


def _stats(values):
    import numpy as np
    a = np.asarray(values)
    p50, p95, p99 = np.percentile(a, (50, 95, 99))
    return dict(p50=float(p50), p95=float(p95), p99=float(p99), max=float(a.max()),
                over_10ms=int((a > 10.).sum()))


_ARM_CALLS = ("get_dofs_velocity", "get_dofs_position", "set_dofs_force_range",
              "control_dofs_position", "control_dofs_position_velocity")


def summarize(rows, stamps, extra_ms=()):
    result = {}
    for phase, pair in stamps.items():
        sample = [r for r in rows if r["phase"] == phase]
        if not sample:
            continue
        start, end = pair
        elapsed = end["t"] - start["t"]
        metrics = {name: _stats([r[name] for r in sample if name in r])
                   for name in ("work", "interval", "physics", "camera", "observer_pre",
                                "lidar", "sync", "feedback", "tip_readback", "command", "pacing",
                                "genesis_step", "standing_or_walk_control", "contact_capture",
                                "go2_pympc_solve",
                                "late_before_pacing", "late_at_end", *_ARM_CALLS, *extra_ms)
                   if any(name in r for r in sample)}
        counts = {key: end[key]-start[key] for key in start if key != "t"}
        result[phase] = dict(steps=len(sample), elapsed_s=elapsed, hz=len(sample)/elapsed,
                             ms=metrics, counts=counts, start_lag_ms=sample[0]["start_lag"],
                             end_lag_ms=sample[-1]["late_at_end"])
    return result


def _thread_usage():
    import resource

    stat = resource.getrusage(resource.RUSAGE_THREAD)
    return dict(user_ms=stat.ru_utime*1000., kernel_ms=stat.ru_stime*1000., minor=stat.ru_minflt,
                major=stat.ru_majflt, voluntary=stat.ru_nvcsw, involuntary=stat.ru_nivcsw)


class _Timing:
    """Implement SimRuntime's timing sink without changing physics or queue policies."""
    enabled = True

    def __init__(self, app, args, events, child):
        self.scene, self.args, self.child = app.sim_scene, args, child
        self.terrain = getattr(args, "terrain", None) is not None
        self.terrain_read = None
        self.fixture_app = app if self.terrain or getattr(args, "control", None) in ("vent", "floor") else None
        self.trace = []
        self.contacts = None
        self.ready, self.start, self.tracked, self.stop = events
        self.rows, self.stamps = [], {}
        self.phase, self.ticks = "warmup", 0
        self.deadline = 0.
        self.done = False
        self.last = None
        self.current = {}
        self.probes = ExitStack()
        self.extra_ms = []
        self.pacing_return = None
        self.started_cpu = None
        if getattr(args, "profile_thread", False):
            self.extra_ms.extend(("loop_setup", "late_after_pacing", "pacing_to_next_start"))
        self.actuation = None
        self.packet = None
        self.readback_report = None
        self.collections = None
        self.scheduler = None
        self.scheduler_workers = None
        if getattr(args, "profile_scheduler", False):
            if not args.separate_workers or args.physics_core is None or not args.profile_thread:
                raise ValueError("scheduler sampling needs a dedicated physics CPU and thread counters")
            self.scheduler_workers = frozenset(os.sched_getaffinity(0)) - {args.physics_core}
            if not self.scheduler_workers:
                raise ValueError("no worker CPU for scheduler sampling")
        self.staged_calls = {"set_dofs_force_range": 0, "control_dofs_position_velocity": 0}
        self.in_command = False
        self.trial = None

    def _time_actuation(self):
        entity = self.scene.mover.entity

        def timed(method, name):
            def measure(target, *args, **kwargs):
                if not self.in_command or target is not entity:
                    return method(target, *args, **kwargs)
                now = time.perf_counter()
                value = method(target, *args, **kwargs)
                delta = (time.perf_counter()-now)*1000.
                self.current[name] = self.current.get(name, 0.) + delta
                if name in self.staged_calls:
                    buffers = getattr(getattr(self.scene.mover, "_actuator", None), "_cpu_inputs", None)
                    index = 0 if name == "set_dofs_force_range" else 2
                    if (buffers is not None and len(args) >= 2
                            and args[0] is buffers[index] and args[1] is buffers[index + 1]):
                        self.staged_calls[name] += 1
                return value
            return measure

        for name in _ARM_CALLS:
            method = getattr(type(entity), name, None)
            if callable(method):
                self.probes.enter_context(patch.object(type(entity), name, timed(method, name)))

        strategy = getattr(self.args, "actuation", "stock")
        if strategy != "stock":
            from workbench.tests.system.slam_step_actuation import MOTOR_FIELDS, efficient_actuation

            self.actuation = self.probes.enter_context(efficient_actuation(self, verify=strategy == "verify"))
            self.extra_ms.extend(MOTOR_FIELDS)

    def _profile_call(self, target, method, label):
        """Measure synchronous calls on the physics thread, including stalls."""
        import resource

        original = getattr(target, method)

        def measured(*args, **kwargs):
            before = resource.getrusage(resource.RUSAGE_THREAD)
            cpu = time.thread_time()
            start = time.perf_counter()
            result = original(*args, **kwargs)
            elapsed = time.perf_counter() - start
            used = time.thread_time() - cpu
            after = resource.getrusage(resource.RUSAGE_THREAD)
            row = self.current.setdefault("calls", {})
            stats = row.setdefault(label, dict(count=0, wall_ms=0., cpu_ms=0.,
                                               voluntary=0, involuntary=0))
            stats["count"] += 1
            stats["wall_ms"] += elapsed * 1000.
            stats["cpu_ms"] += used * 1000.
            stats["voluntary"] += after.ru_nvcsw - before.ru_nvcsw
            stats["involuntary"] += after.ru_nivcsw - before.ru_nivcsw
            return result

        self.probes.enter_context(patch.object(target, method, measured))

    def reset_loop(self):
        now = time.perf_counter()
        # One boundary sample closes the previous interval and opens this
        # one. Keep accounting off the short path from wake-up to loop start.
        cpu = time.thread_time()
        usage = _thread_usage() if getattr(self.args, "profile_thread", False) else None
        if self.last is not None:
            row = self.rows[-1]
            row["interval"] = (now - self.last) * 1000.
            if self.pacing_return is not None:
                row["pacing_to_next_start"] = (now - self.pacing_return) * 1000.
                self.pacing_return = None
            self._finish_cpu(cpu, usage)
        self.started_cpu, self.usage = cpu, usage
        if not self.deadline:
            cpu = getattr(self.args, "physics_core", None)
            if cpu is not None:
                if os.sched_getaffinity(0) != {cpu}:
                    raise AssertionError("simulation thread affinity was not applied")
                print("[step] physics thread CPU", os.sched_getaffinity(0), flush=True)
            if self.fixture_app is not None:
                self.contacts = _FixtureContacts(self.fixture_app)
                if self.terrain:
                    mode = getattr(self.args, "terrain_read", "public")
                    if mode != "public":
                        from workbench.tests.system.slam_step_terrain import TerrainRead

                        self.terrain_read = TerrainRead(self.contacts.robot, verify=mode == "verify")
                    self.foot_ids = {link.name: i for i, link in enumerate(self.contacts.robot.links)
                                     if link.name in {"FL_foot", "FR_foot", "RL_foot", "RR_foot"}}
                    if len(self.foot_ids) != 4:
                        raise ValueError("terrain probe needs all four foot links")
                self.extra_ms.append("fixture_read")
            if getattr(self.args, "profile_calls", False):
                self._profile_call(self.scene.go2, "step", "control")
                self._profile_call(self.scene.scene, "step", "genesis")
                if self.contacts is not None:
                    self._profile_call(self.contacts, "count", "contacts")
                if self.terrain_read is not None:
                    self._profile_call(self.terrain_read, "read", "terrain")
            if self.args.profile_arm:
                self._time_actuation()
            if self.scheduler_workers is not None:
                from workbench.tests.system.slam_step_scheduler import observe_scheduler
                self.scheduler = self.probes.enter_context(observe_scheduler(self.scheduler_workers))
            if getattr(self.args, "profile_gc", False):
                from workbench.tests.system.slam_step_gc import observe_gc

                self.collections = self.probes.enter_context(observe_gc(self))
            packet = getattr(self.args, "packet", "stock")
            if packet != "stock":
                from workbench.tests.system.slam_step_packet import direct_packet

                self.packet = self.probes.enter_context(direct_packet(self, verify=packet == "verify"))
            readback = getattr(self.args, "readback", "stock")
            if readback != "stock":
                from workbench.tests.system.slam_step_readback import readback_trial

                self.readback_report = self.probes.enter_context(readback_trial(self, readback))
            if getattr(self.args, "profile_solver", False):
                from workbench.tests.system.slam_step_solver import SOLVER_FIELDS, profile_solver

                self.probes.enter_context(profile_solver(self))
                self.extra_ms.extend(SOLVER_FIELDS)
            self.deadline = now + max(150., (self.args.steps * (3 if self.args.quiet else 2)
                                           + self.args.warmup) * .1 + 30.)
        if self.child.exitcode is not None or now > self.deadline:
            raise RuntimeError(f"{self.phase} timed out or Pilot exited ({self.child.exitcode})")
        if self.trial is not None and self.trial.client.exitcode is not None:
            raise RuntimeError(f"Sim control probe failed ({self.trial.client.exitcode})")
        media = self.trial.media if self.trial is not None else None
        if media is not None and media.client.exitcode is not None:
            raise RuntimeError(f"Sim video probe failed ({media.client.exitcode})")
        if (self.phase == "warmup" and self.ticks >= self.args.warmup and self.ready.is_set()
                and (self.trial is None or self.trial.ready.is_set())
                and (media is None or media.ready.is_set())):
            self._transition("drain" if self.args.quiet else "off", now)
        elif self.phase == "drain" and self.ticks >= 100:
            self._transition("quiet", now)
        elif self.phase == "quiet" and self.ticks >= self.args.steps:
            self.stamps["quiet"].append(self._counters(now))
            self._transition("restart", now)
        elif self.phase == "restart" and self.ticks >= 100:
            self._transition("off", now)
        elif self.phase == "off" and self.ticks >= self.args.steps:
            self.stamps["off"].append(self._counters(now))
            self.start.set()
            self._transition("admission", now)
        elif self.phase == "admission" and self.ticks >= 100 and self.tracked.is_set():
            self._transition("on", now)
        elif self.phase == "on" and self.ticks >= self.args.steps:
            self.stamps["on"].append(self._counters(now))
            self.done = True
            if self.trial is not None:
                self.trial.stop.set()
                if self.trial.media is not None:
                    self.trial.media.stop.set()
            self.stop.set()
            raise KeyboardInterrupt
        self.last = now
        self.current = dict(t=now, phase=self.phase, start_lag=self._lag(now),
                            sim_step=self.scene.sim_step_count,
                            stage=getattr(self.scene.go2, "locomotion_stage", "fixed"))
        if self.usage is not None:
            self.current["loop_setup"] = (time.perf_counter() - now) * 1000.

    def _lag(self, now):
        if not self.scene.sim_step_count:
            return 0.
        return (now-self.scene._sim_wall_start_s-self.scene.sim_time_s(.01))*1000.

    def _transition(self, phase, now):
        self.phase, self.ticks = phase, 0
        if self.trial is not None and self.args.control in ("walk", "vent", "floor"):
            self.trial.set_phase(phase, self.scene.sim_step_count)
        if phase == "admission" and getattr(self.args, "panel", False):
            self.trial.media.capture.set()
        if phase in ("on", "off", "quiet"):
            self.stamps[phase] = [self._counters(now)]
        print("[step]", phase, self.scene.sim_step_count, flush=True)

    @property
    def requests_paused(self):
        return self.phase in ("drain", "quiet")

    def _counters(self, now):
        out = {name: self.scene.frame_hub.version(name) for name in ("hand_eye_preview", "observer")}
        pub = self.scene.camera_publisher
        return dict(t=now, **out, rgbd_published=pub.published, rgbd_dropped=pub.dropped,
                    **self.scene.lidar_worker.diagnostics())

    def section(self, name, started):
        now = time.perf_counter()
        self.current[name] = (now-started)*1000.
        if name == "physics" and self.contacts is not None:
            if self.terrain_read is not None:
                raw, base, positions, orientation = self.terrain_read.read(self.current)
                self.current["fixture_contacts"] = self.contacts.count(terrain=True, raw=raw)
            else:
                self.current["fixture_contacts"] = self.contacts.count(terrain=True) if self.terrain else self.contacts.count()
            self.current["imported_contacts"] = self.contacts.details
            if self.terrain:
                robot = self.contacts.robot
                if self.terrain_read is None:
                    base, positions, orientation = robot.get_pos(), robot.get_links_pos(), robot.get_quat()
                xyz = base.tolist()
                feet = {name: positions[i].tolist() for name, i in self.foot_ids.items()}
                self.trace.append(dict(step=int(self.current["sim_step"]), phase=self.phase, feet=feet,
                                       stage=self.current["stage"], xyz=xyz, quat=orientation.tolist(),
                                       contacts=self.contacts.details))
                if not self.contacts.names or not .18 <= xyz[2] <= .5 or any(
                        c["link"] not in {"FL_foot", "FR_foot", "RL_foot", "RR_foot"}
                        for c in self.contacts.details):
                    raise RuntimeError("terrain probe lost body clearance or expected collision model")
            self.current["fixture_read"] = (time.perf_counter()-now)*1000.
        if name in ("go2", "command"):
            self.in_command = name == "go2"
        if name == "camera" and self.args.fence:
            import torch
            torch.cuda.synchronize()
            self.current["sync"] = (time.perf_counter()-now)*1000.

        if name == "pacing":
            # The completed tick has one absolute deadline. Derive all three
            # lags from the same sample without rereading the simulation clock.
            lag = self._lag(started)
            self.current["late_before_pacing"] = lag
            self._pacing_start = started
            if self.usage is not None:
                self.pacing_return = now
                self.current["late_after_pacing"] = lag + self.current["pacing"] if self.scene.sim_step_count else 0.

    def observe(self, name, duration_s):
        if name == "go2_pympc_solve":
            self.current[name] = self.current.get(name, 0.) + duration_s * 1000.

    def mark_step(self, stepped, dt):
        if not stepped or dt != .01:
            raise AssertionError("expected active 10 ms simulation")
        self.ticks += 1

    def report_if_due(self):
        now = time.perf_counter()
        self.current["work"] = (now-self.last)*1000. - self.current["pacing"]
        self.current["late_at_end"] = (self.current["late_before_pacing"] + (now-self._pacing_start)*1000.
                                       if self.scene.sim_step_count else 0.)
        self.rows.append(self.current)

    def _finish_cpu(self, cpu, usage):
        row = self.rows[-1]
        if self.started_cpu is not None and "thread_cpu" not in row:
            row["thread_cpu"] = (cpu - self.started_cpu) * 1000.
            if usage is not None:
                row["usage"] = {k: v-self.usage[k] for k, v in usage.items()}

    def close(self):
        # An interrupted run can end between report_if_due and reset_loop.
        if self.rows and "thread_cpu" not in self.rows[-1]:
            self._finish_cpu(time.thread_time(), _thread_usage() if self.usage is not None else None)
        self.stop.set()
        self.probes.close()
        _save(self.args.output/"steps.json", dict(stamps=self.stamps, rows=self.rows, extra_ms=self.extra_ms))


def run(args):
    from elesim_sim.simulation.physics_cpu import worker_affinity

    core = getattr(args, "physics_core", None)
    with ExitStack() as owners:
        owners.enter_context(worker_affinity(-1 if core is None else core,
                                            isolate_workers=getattr(args, "separate_workers", False)))
        return _run(args, owners)


def _run(args, owners):
    import cv2
    import torch
    import genesis as gs
    from elesim_protocol import DdsRuntimeSettings
    from elesim_sim import runtime
    from elesim_sim.config import load_app_config
    from elesim_sim.control_state import SimulationStateSource
    from elesim_sim.simulation import lidar_geometry
    from elesim_sim.simulation.lidar_worker import LidarWorker
    from elesim_sim.vision.frame_hub import FrameHub
    from workbench.tests.system.smoke_slam_broker import _LOOPBACK
    from workbench.tests.system.smoke_slam_sim_lidar import _scene

    cv2.setNumThreads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select a single GPU before running")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    data = Path("payload/data").absolute()
    room = output/"room"
    room.mkdir()
    inspection = _inspection_schedule(args)
    painted = getattr(args, "painted", False)
    if getattr(args, "terrain", None) is not None:
        from hashlib import sha256
        from types import SimpleNamespace
        from workbench.tests.system.smoke_slam_sim_lidar import movable_urdf_joint_names

        manifest = args.terrain.resolve(strict=True)
        raw = manifest.read_bytes()
        if sha256(raw).hexdigest() != args.revision or json.loads(raw)["schema_version"] not in (2, 3):
            raise ValueError("expected the pinned reconstructed environment")
        model = str(data / "models/assemblies/zed-mini/robot.physics.urdf")
        spec = SimpleNamespace(scene_manifest=str(manifest), scene_revision=args.revision,
                               robot_joint_names=movable_urdf_joint_names(model))
    elif painted:
        from workbench.tests.system.slam_step_painted import painted_room
        spec = painted_room(room, data)
    elif inspection and args.control == "vent":
        from workbench.tests.system.slam_step_vent import vent_room
        spec = vent_room(room, data)
    elif getattr(args, "inspection_room", False):
        from workbench.tests.system.slam_step_room import inspection_room
        spec = inspection_room(room, data)
    else:
        spec = _scene(room, data)
    (output/"dds.xml").write_text(_LOOPBACK)
    system = "slam_step_" + uuid4().hex[:8]
    settings = DdsRuntimeSettings(system_id=system, domain_id=args.domain, vendor_config=str(output/"dds.xml"))
    source, boot, topic = "sim_"+system, uuid4().hex, f"/{system}/sim/rgbd"
    b = load_app_config("payload/config/sim/config.yaml", mode="remote")
    core = getattr(args, "physics_core", None)
    cfg = replace(b.sim_config, lidar_hz=args.lidar_hz, scene_manifest=spec.scene_manifest,
                  physics_core=-1 if core is None else core,
                  physics_isolate_workers=getattr(args, "separate_workers", False),
                  lidar_stride=getattr(args, "lidar_stride", 1),
                  lidar_process=getattr(args, "lidar_process", False),
                  cpu_physics=getattr(args, "cpu_physics", False))
    cfg = replace(cfg, sim_camera_max_hz=_wrist_rate(args, cfg.sim_camera_max_hz, inspection))
    if args.rgb_only:
        cfg = replace(cfg, sim_camera_depth=False)
    if inspection:
        from workbench.tests.system.slam_step_vent import OBSERVER, LOOK_AT

        if not cfg.sim_camera_depth:
            raise ValueError("enable depth on the virtual wrist for the inspection trial")
        if args.control == "vent":
            cfg = replace(cfg, sim_observer_camera_pos=OBSERVER, sim_observer_camera_lookat=LOOK_AT)
    if getattr(args, "go2_front", False):
        if not (inspection and args.control == "vent" and args.fixed and args.media):
            raise ValueError("the simulated front mount requires the fixed vent media trial")
        # Reuse the second WebRTC encoder. Only a fixed body makes a world
        # camera equivalent to this rigid mount just ahead of Head_upper.
        cfg = replace(cfg, sim_observer_camera_pos=(.34, 0., .33),
                      sim_observer_camera_lookat=(1.34, 0., .33), sim_observer_camera_fov_deg=75.)
    if args.small_observer:
        cfg = replace(cfg, sim_observer_camera_width=640, sim_observer_camera_height=360,
                      sim_observer_camera_max_hz=10.)
    if args.startup_timeout is not None:
        cfg = replace(cfg, camera_first_frame_timeout_s=args.startup_timeout)
    if cfg.use_hardware or not cfg.use_gpu or not cfg.use_go2 or cfg.camera_execution != "async_process":
        raise ValueError("requires the headless Go2 simulation profile")
    if not (cfg.sim_camera_enable and cfg.sim_observer_camera_enable and b.sim_param.dt == .01
            and b.sim_param.substeps == 4 and b.sim_param.realtime and b.sim_param.realtime_factor == 1.):
        raise ValueError("need both cameras, 10 ms dt and four substeps at realtime pacing")
    ctx = multiprocessing.get_context("spawn")
    trial = None
    if getattr(args, "control", None):
        from workbench.tests.system.slam_step_control import Trial
        settings = replace(settings, discovery_mode="static", static_peers=("127.0.0.1",), network_interface="lo")
        trial = Trial(owners, args, b, ctx, settings, source, topic, cfg)
        boot = trial.boot
        options = trial.options
    else:
        options = dict(state_source=SimulationStateSource(b.mapping_config))
    events = [ctx.Event() for _ in range(4)]
    panel = None
    if getattr(args, "panel", False):
        from workbench.tests.system.slam_step_panel import Panel
        panel = owners.enter_context(Panel(ctx, output, source, boot))
    pilot = ctx.Process(target=_pilot, args=(settings, source, boot, topic, output, args.icp_points,
                                           *events, panel.feed if panel else None, inspection))
    app = runtime.GenesisApp(
        params=b.sim_param, cfg=cfg, limit=b.joint_limit, model=b.spawn_config,
        urdf_export_cfg=b.urdf_export_config, go2_locomotion_config=b.go2_locomotion_config,
        mapping_cfg=b.mapping_config, **options,
        frame_hub=FrameHub(["rgbd", "hand_eye_preview", "observer"]),
        rgbd_topic=topic, rgbd_endpoint_id=source, rgbd_boot_id=boot, rgbd_wire_format="encoded-rgbd-v1",
        dds_settings=settings)
    timings = _Timing(app, args, events, pilot)
    timings.trial = trial
    init = runtime.RuntimePrep.init_genesis
    capture = LidarWorker.capture
    scans = []
    if cfg.lidar_process:
        from elesim_sim.simulation.lidar_process import LidarProcess as geometry_type
    else:
        geometry_type = lidar_geometry.LidarGeometry
    scan = geometry_type.scan
    from elesim_protocol.lidar import DdsLidarPublisher

    split_writer = getattr(args, "writer_process", False)
    publisher_type = DdsLidarPublisher
    if split_writer:
        from workbench.tests.system.slam_step_writer import ProcessWriter
        publisher_type = ProcessWriter
        worker_init = LidarWorker.__init__

        def with_writer(worker, *values, **kwargs):
            # Keep the parent worker's measurement clock, authority checks,
            # and invalidation fence through completion of the child write.
            return worker_init(worker, *values, publisher_factory=ProcessWriter, **kwargs)

    publish = publisher_type.publish
    publications = []
    truth = (_WalkTruth(source, boot, spec.robot_joint_names)
             if getattr(args, "control", None) == "walk" or panel is not None or inspection else None)

    def timed_publish(owner, sample):
        # The sensor thread waits for an ACK in the optional process trial.
        # Its thread CPU then excludes ROS serialization in the child.
        start, cpu = time.perf_counter(), time.thread_time()
        ok = publish(owner, sample)
        elapsed, cost = time.perf_counter() - start, time.thread_time() - cpu
        publications.append(dict(t=start, seq=sample.seq, elapsed_ms=1000.*elapsed,
                                 thread_ms=1000.*cost, points=len(sample.xyz_m), ok=ok))
        if ok and truth is not None:
            truth.published(sample)
        return ok

    def timed_scan(geometry, sample):
        t = time.perf_counter()
        points = scan(geometry, sample)
        scans.append(dict(t=t, elapsed_ms=1000.*(time.perf_counter()-t), points=len(points)))
        if truth is not None:
            truth.rendered(sample)
        return points

    def prepare(prep, *values, **kwargs):
        result = init(prep, *values, diagnostic_base_fixed=args.fixed, **kwargs)
        expected = "cpu" if cfg.cpu_physics else "cuda"
        if gs.device.type != expected:
            raise AssertionError(f"expected {expected} physics, got {gs.device}")
        print("[step] physics device", gs.device, flush=True)
        return result

    def gate_camera(submit):
        def optional_capture(*values, **kwargs):
            if timings.requests_paused:
                return False
            return submit(*values, **kwargs)
        return optional_capture

    def timed_lidar(sensor, *values, **kwargs):
        if timings.requests_paused:
            return None
        now = time.perf_counter()
        ticket = capture(sensor, *values, **kwargs)
        timings.section("lidar", now)
        if ticket is not None:
            timings.current["requested_scan"] = True
        return ticket

    kernel_counts = None
    pilot.start()
    try:
        with ExitStack() as stack:
            if getattr(args, "reuse_cpu_contexts", False):
                from workbench.tests.system.slam_step_cpu_kernels import fixed_scene_loop
                kernel_counts = {}
                stack.enter_context(patch.object(runtime.SimRuntime, "run",
                                                 fixed_scene_loop(runtime.SimRuntime.run, kernel_counts)))
            if getattr(args, "native_cpu_loop", False):
                stack.enter_context(patch.object(runtime.SimRuntime, "run",
                                                 _native_cpu_loop(runtime.SimRuntime.run, torch)))
            stack.enter_context(patch.object(runtime.RuntimePrep, "init_genesis", prepare))
            stack.enter_context(patch.object(runtime, "PerfLogger", lambda **kwargs: timings))
            stack.enter_context(patch.object(LidarWorker, "capture", timed_lidar))
            stack.enter_context(patch.object(geometry_type, "scan", timed_scan))
            if split_writer:
                stack.enter_context(patch.object(LidarWorker, "__init__", with_writer))
            stack.enter_context(patch.object(publisher_type, "publish", timed_publish))
            if args.quiet:
                for name in ("maybe_publish_camera", "maybe_publish_observer_camera"):
                    original = getattr(runtime.SimScene, name)
                    stack.enter_context(patch.object(runtime.SimScene, name, gate_camera(original)))
            app.run()
        if not timings.done:
            raise RuntimeError("timing stopped early")
    finally:
        events[-1].set()
        if panel is not None:
            panel.stop.set()
        try:
            gs.destroy()
        finally:
            pilot.join(100.)
            if pilot.is_alive():
                pilot.terminate()
                pilot.join(5.)
            if timings.terrain:
                _save(output/"terrain.json", dict(revision=spec.scene_revision, rows=timings.trace))
    if pilot.exitcode:
        raise RuntimeError(f"Pilot exited {pilot.exitcode}")
    _save(output/"scans.json", scans)
    _save(output/"publications.json", publications)
    if truth is not None:
        truth.save(output, publications)
    stats = summarize(timings.rows, timings.stamps, timings.extra_ms)
    for phase, (begin, end) in timings.stamps.items():
        samples = [scan for scan in scans if begin["t"] <= scan["t"] < end["t"]]
        if samples:
            stats[phase]["ray_ms"] = _stats([s["elapsed_ms"] for s in samples])
            stats[phase]["points"] = sum(s["points"] for s in samples)
        writes = [p for p in publications if begin["t"] <= p["t"] < end["t"]]
        if writes:
            stats[phase]["dds_write_ms"] = _stats([p["elapsed_ms"] for p in writes])
            stats[phase]["dds_thread_ms"] = _stats([p["thread_ms"] for p in writes])
    report, = output.glob("slam-*/map/report.json")
    mapping = json.loads(report.read_text())
    if mapping["icp_points"] != args.icp_points:
        raise AssertionError("wrong ICP point limit")
    pilot_log = json.loads((output/"pilot.json").read_text())
    progress = pilot_log["rows"]
    wire = pilot_log["wire"]
    if not wire["samples"] or not wire["color_bytes"]:
        raise AssertionError("missing hand-eye color payload")
    if cfg.sim_camera_depth:
        if wire["with_depth"] != wire["samples"] or not wire["depth_bytes"]:
            raise AssertionError("missing depth on the RGB-D baseline")
    elif wire["with_depth"] or wire["depth_bytes"]:
        raise AssertionError("unexpected depth on the color-only transport")
    start, end = timings.stamps["on"]
    live = [r for r in progress if start["t"] <= r["t"] <= end["t"] and r["phase"] == "tracking"]
    active_phases = (stats["off"], stats["on"])
    if args.quiet and any(stats["quiet"]["counts"].values()):
        raise AssertionError("sensor traffic in the quiet window")
    if len(live) < 2 or live[-1]["frames"] <= live[0]["frames"] or not all(
            min(r["counts"]["hand_eye_preview"], r["counts"]["observer"], r["counts"]["published"]) > 0
            and r["counts"]["failures"] == 0 for r in active_phases):
        raise AssertionError("missing camera, LiDAR or live SLAM progress")
    baseline = next(row for row in reversed(progress) if row["t"] < start["t"])
    window = [row for row in progress if start["t"] <= row["t"] <= end["t"]]
    counters = {key: window[-1][key]-baseline[key] for key in
                ("frames", "dropped", "rgb_frames", "missing_rgb", "recoveries")}
    if inspection:
        counters["inspection_frames"] = window[-1]["inspection_frames"] - baseline["inspection_frames"]
        if counters["inspection_frames"] < 3:
            raise AssertionError("no repeated synchronized wrist depths during motion")
    lost_s = sum(b["t"]-a["t"] for a, b in zip(
        [dict(baseline, t=start["t"]), *window], [*window, end]) if a["phase"] == "lost")
    if counters["rgb_frames"] < 1 or any(row["counts"]["rgbd_published"] < 1 for row in active_phases):
        raise AssertionError("no paired photos during tracking or no DDS frames")
    result = dict(inspection_room=getattr(args, "inspection_room", False), vent=inspection and args.control == "vent",
                  floor=inspection and args.control == "floor",
                  physics_core=getattr(args, "physics_core", None),
                  separate_workers=getattr(args, "separate_workers", False),
                  lidar_stride=cfg.lidar_stride, lidar_process=cfg.lidar_process, writer_process=split_writer,
                  profile_arm=args.profile_arm, live_counts=counters, lost_s=lost_s,
                  profile_solver=getattr(args, "profile_solver", False),
                  profile_calls=getattr(args, "profile_calls", False),
                  native_cpu_loop=getattr(args, "native_cpu_loop", False),
                  cpu_kernel_counts=kernel_counts, terrain_read=getattr(args, "terrain_read", "public"),
                  actuation=getattr(args, "actuation", "stock"),
                  physics="cpu" if cfg.cpu_physics else "gpu",
                  startup_timeout_s=cfg.camera_first_frame_timeout_s,
                  wrist_hz=cfg.sim_camera_max_hz,
                  send_depth=cfg.sim_camera_depth, wire=wire, icp_points=args.icp_points,
                  backend=torch.cuda.get_device_name(), genesis=version("genesis-world"),
                  quadrants=version("quadrants"), fixed=args.fixed, fence=args.fence,
                  dt=b.sim_param.dt, substeps=b.sim_param.substeps, lidar_hz=args.lidar_hz,
                  hand_eye=[cfg.sim_camera_width, cfg.sim_camera_height, cfg.sim_camera_max_hz],
                  observer=[cfg.sim_observer_camera_width, cfg.sim_observer_camera_height,
                            cfg.sim_observer_camera_max_hz],
                  phases=stats, tracked=mapping["tracked"], observations=mapping["frames"],
                  first_live=live[0], last_live=live[-1])
    if trial is not None:
        result.update(control=args.control, feedback=trial.report(timings.stamps))
        if trial.media is not None:
            result["media"] = trial.media.report(timings.stamps)
    if panel is not None:
        result["panel"] = panel.report(timings.stamps)
    if args.profile_arm:
        result["cpu_staged_calls"] = dict(steps=len(timings.rows), **timings.staged_calls)
    if inspection:
        counts = [row["fixture_contacts"] for row in timings.rows]
        result["fixture"] = dict(painted=painted, scene_revision=spec.scene_revision,
                                 foot_floor_pairs=sum(int(c["foot_floor"]) for row in timings.rows
                                                      for c in row["imported_contacts"]),
                                 ticks=len(counts), contact_ticks=sum(n > 0 for n in counts),
                                 max_pairs=max(counts), observer=cfg.sim_observer_camera_pos,
                                 look_at=cfg.sim_observer_camera_lookat)
        if getattr(args, "go2_front", False):
            result["fixture"]["front_fov_y_deg"] = cfg.sim_observer_camera_fov_deg
    if timings.scheduler is not None:
        _save(output/"scheduler.json", timings.scheduler.report())
    if timings.collections is not None:
        result["gc"] = timings.collections.report()
    if timings.readback_report is not None:
        result["readback"] = timings.readback_report()
    if timings.packet is not None:
        result["packet"] = timings.packet.report()
    if timings.actuation is not None:
        result["motor"] = timings.actuation.report()
    _save(output/"summary.json", result)
    if inspection and result["fixture"]["contact_ticks"]:
        raise AssertionError("robot contacted the inspection fixture")
    for name, row in stats.items():
        print(name, row["hz"], row["ms"]["work"], row["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixed", action="store_true", help="diagnostic with the Go2 base fixed")
    parser.add_argument("--icp-points", type=int, default=6000)
    parser.add_argument("--rgb-only", action="store_true", help="disable depth at the simulated wrist")
    parser.add_argument("--small-observer", action="store_true", help="request 640x360 at up to 10 Hz from observer")
    parser.add_argument("--lidar-process", action="store_true", help="run virtual geometry in a child process")
    parser.add_argument("--writer-process", action="store_true", help="measure an isolated loopback DDS writer")
    parser.add_argument("--physics-core", type=int, help="pin just the Sim loop thread after startup on Linux")
    parser.add_argument("--separate-workers", action="store_true",
                        help="exclude the physics core from the experiment workers at startup")
    parser.add_argument("--cpu-physics", action="store_true", help="CPU rigid solver, GPU camera workers")
    parser.add_argument("--profile-arm", action="store_true", help="time Genesis calls within arm command handling")
    parser.add_argument("--profile-scheduler", action="store_true",
                        help="observe the pinned Sim thread scheduler counters at 25 Hz")
    parser.add_argument("--profile-calls", action="store_true",
                        help="Linux per-call control, physics and contact CPU and context switches")
    parser.add_argument("--profile-thread", action="store_true", help="Linux per-step system CPU and faults")
    parser.add_argument("--profile-gc", action="store_true", help="observe cyclic GC pauses across Sim threads")
    parser.add_argument("--reuse-cpu-contexts", action="store_true",
                        help="reuse private kernel contexts in the fixed CPU walk benchmark")
    parser.add_argument("--native-cpu-loop", action="store_true",
                        help="time the CPU Sim loop with implicit CPU tensor allocation")
    parser.add_argument("--profile-solver", action="store_true", help="measure same-step PyMPC calls during walking")
    parser.add_argument("--readback", default="stock", choices=("stock", "alternate", "dlpack"),
                        help="compare JAX and PyTorch DLPack feedback transfers during walking")
    parser.add_argument("--packet", default="stock", choices=("stock", "verify", "fast"),
                        help="compare JIT input placement with explicit GPU packet transfer")
    parser.add_argument("--actuation", default="stock", choices=("stock", "verify", "fast"),
                        help="test CPU arm command buffers with full or warmup-only readback checks")
    parser.add_argument("--control", choices=("feedback", "arm", "walk", "vent", "floor"),
                        help="isolated Sim lease for feedback, arm motion, walking, floor scan or straight vent insertion")
    parser.add_argument("--media", action="store_true", help="encode and receive both WebRTC streams via a UI session")
    parser.add_argument("--panel", action="store_true", help="capture live SLAM tab and both decoded views")
    parser.add_argument("--go2-front", action="store_true",
                        help="use the observer stream for a simulated fixed Go2 front camera")
    parser.add_argument("--painted", action="store_true", help="textured version of the same straight duct")
    parser.add_argument("--terrain", type=Path, help="reconstructed environment manifest for walking")
    parser.add_argument("--terrain-read", choices=("public", "verify", "views"), default="public",
                        help="test CPU terrain witnesses or check them against public getters each step")
    parser.add_argument("--revision", help="expected SHA-256 of the reconstructed manifest")
    parser.add_argument("--inspection-room", action="store_true", help="asymmetric inspection wall in Sim")
    parser.add_argument("--quiet", action="store_true", help="also time physics without new sensor requests")
    parser.add_argument("--fence", action="store_true", help="wait for CUDA completion before pacing")
    parser.add_argument("--startup-timeout", type=float, help="diagnose first frame cold starts only")
    parser.add_argument("--domain", type=int, default=187)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--lidar-hz", type=float, default=10.)
    parser.add_argument("--match-wrist-rate", action="store_true",
                        help="use the LiDAR capture period for the virtual wrist, as in vent trials")
    parser.add_argument("--lidar-stride", type=int, choices=(1, 2, 3, 4), default=1)
    options = parser.parse_args()
    if not 100 <= options.steps <= 5000 or not 100 <= options.warmup <= 1000 or not 2 <= options.lidar_hz <= 30:
        parser.error("steps 100..5000, warmup 100..1000, LiDAR 2..30 Hz")
    if options.separate_workers and options.physics_core is None:
        parser.error("--separate-workers requires --physics-core")
    if options.panel and not options.media:
        parser.error("--panel requires --media")
    if options.media and not options.control:
        parser.error("--media requires --control")
    if options.readback != "stock" and (options.control != "walk" or options.packet != "stock"):
        parser.error("--readback requires --control walk and --packet stock")
    if options.packet != "stock" and options.control != "walk":
        parser.error("input packet experiment requires --control walk")
    if options.reuse_cpu_contexts and (not options.cpu_physics or options.control != "walk"):
        parser.error("--reuse-cpu-contexts requires --cpu-physics and --control walk")
    if options.native_cpu_loop and not options.cpu_physics:
        parser.error("--native-cpu-loop requires --cpu-physics")
    if options.profile_calls and (options.control != "walk" or not options.profile_thread):
        parser.error("--profile-calls requires --control walk --profile-thread")
    if options.profile_solver and options.control != "walk":
        parser.error("--profile-solver requires --control walk")
    if options.actuation != "stock" and not (options.profile_arm and options.cpu_physics):
        parser.error("arm buffer experiment requires --profile-arm and --cpu-physics")
    try:
        _inspection_schedule(options)
    except ValueError as exc:
        parser.error(str(exc))
    if options.terrain_read != "public" and options.terrain is None:
        parser.error("--terrain-read needs a reconstructed terrain")
    if (options.terrain is None) != (options.revision is None) or (
            options.terrain is not None and (options.control != "walk" or options.inspection_room
                                              or options.painted or not options.cpu_physics)):
        parser.error("terrain requires --revision, --cpu-physics and walk without other fixtures")
    if options.control == "walk":
        if options.fixed or not options.media or options.steps < 500:
            parser.error("walk requires a free base, --media and at least 500 steps")
    elif options.control and (not options.fixed or options.steps < 400):
        parser.error("control requires --fixed and at least 400 steps for an excursion")
    if options.steps*.01*options.lidar_hz < 8:
        parser.error("allow time for at least eight scans per phase")
    options.output = options.output.absolute()
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    run(options)
