"""Single-host ROS 2 measurement. A separate clocked publisher never waits for Pilot.

Use the contiguous S08 reverse / S09 range_outage fixtures from perturb_rooms.
The measured endpoint is the Pilot session preview, before UI delivery. Run one
trial per invocation so peak RSS and CPU belong to that trial.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from dataclasses import replace
import json
import multiprocessing
import os
from pathlib import Path
import resource
import time
from uuid import uuid4

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.laser import LidarSource
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.replay import replay
from elesim_pilot.slam.session import Route, SlamSession
from elesim_pilot.slam.source import BrokerSource
from elesim_protocol import DdsEncodedRgbdPublisher, DdsRuntimeSettings
from elesim_protocol.lidar import DdsLidarPublisher, LidarScan
from workbench.research.analysis.slam_score import _pose_errors, _trajectory
from workbench.research.experiments.slam.perturb_rooms import LASER, PLATE
from workbench.tests.system.smoke_slam_broker import _LOOPBACK, _wait
from workbench.tests.system.smoke_slam_recovery import _packet


def _write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _packets(path, source, boot, mode, slow):
    meta, frames = read_recording(path)
    if not 2 <= meta["count"] <= 128:
        raise ValueError("expected a short contiguous trial")
    ready, size = [], 0
    for i, frame in enumerate(frames):
        if i == 0:
            first = frame.stamp
        if frame.seq != i or abs(frame.stamp - first - i/15.) > 1e-6:
            raise ValueError("expected consecutive 15 Hz input")
        if slow:
            frame = replace(frame, stamp=first + i/5.)
        image = _packet(frame, source, boot, mode)
        scan = None
        size += len(image.color_payload) + len(image.depth_payload)
        if mode == "lidar":
            scan = LidarScan(source, boot, i+1, frame.stamp, "laser", LASER, frame.lidar,
                             frame.stamp, "sim", 0., deskewed=True)
            size += frame.lidar.nbytes
        if size > 128 * 1024**2:
            raise ValueError("fixture too large to pre-encode")
        ready.append((frame.stamp, image, scan))
    return meta["sha256"], ready, size


def _send(sensors, output, topic, system, domain, source, boot, mode, slow, *, require_scan_reader=True):
    cv2.setNumThreads(1)
    digest, packets, size = _packets(sensors, source, boot, mode, slow)
    settings = DdsRuntimeSettings(system_id=system, domain_id=domain, vendor_config=str(output/"dds.xml"))
    args = dict(settings=settings, endpoint_id=source, boot_id=boot)
    rows = []
    with ExitStack() as stack:
        camera = stack.enter_context(closing(DdsEncodedRgbdPublisher(topic, **args)))
        writers = [camera._publisher]
        if mode == "lidar":
            laser = stack.enter_context(closing(DdsLidarPublisher(**args)))
            if require_scan_reader:
                writers.append(laser._writer)
        timeout = time.monotonic() + 8.
        while not all(w.get_subscription_count() for w in writers):
            if time.monotonic() > timeout:
                raise TimeoutError("DDS readers not discovered")
            time.sleep(.01)
        start = time.monotonic() + .25
        for stamp, image, scan in packets:
            due = start + (stamp - packets[0][0])
            time.sleep(max(0., due-time.monotonic()))
            sent = time.monotonic()
            image_ok = camera.publish(image)
            primary = sent if scan is None else time.monotonic()
            ok = image_ok if scan is None else laser.publish(scan)
            rows.append(dict(seq=image.seq, stamp=stamp, due=due, image=sent, primary=primary,
                             end=time.monotonic(), image_ok=image_ok, ok=ok))
        _write(output/"wire.json", dict(frames=rows, digest=digest, packet_bytes=size))
        time.sleep(.25)  # Keep volatile writers alive after the last send.


class _Observed:
    def __init__(self, reader):
        self.reader, self.rows = reader, []

    def __getattr__(self, name):
        return getattr(self.reader, name)

    def _note(self, frame):
        if frame is not None:
            if len(self.rows) >= 128:
                raise RuntimeError("unexpected observation count")
            self.rows.append(dict(seq=frame.seq, read=time.monotonic(),
                                  received=frame.capture_clock.received_s if frame.capture_clock else None))
        return frame

    def read(self, **kwargs):
        return self._note(self.reader.read(**kwargs))

    def drain(self):
        return self._note(getattr(self.reader, "drain", lambda: None)())


def _capture(sensors, output, wrist, domain, mode, slow, icp_points=6000):
    system, boot = "paced_" + uuid4().hex[:12], uuid4().hex
    topic, source = f"/{system}/sim/rgbd", "sim_" + system
    settings = DdsRuntimeSettings(system_id=system, domain_id=domain, vendor_config=str(output/"dds.xml"))
    reader = _Observed((LidarSource if mode == "lidar" else BrokerSource)(
        topic, settings, source, boot, role="sim", wrist_digest=wrist.digest))
    sender = multiprocessing.get_context("spawn").Process(
        target=_send, args=(sensors, output, topic, system, domain, source, boot, mode, slow))
    samples = {}
    with closing(SlamSession(output, wrist, icp_points=icp_points)) as session:
        session.bind(Route(source, boot, "sim", (mode,), {mode: reader}.__getitem__))
        session.start(mode)
        sender.start()
        try:
            deadline = time.monotonic() + 50.
            wire = None
            while True:
                state = session.status()
                now = time.monotonic()
                if state["phase"] == "failed" or now > deadline:
                    raise RuntimeError(f"capture interrupted: {state['reason']}, {reader.diagnostics}")
                count = state.get("rgb_frames", 0) + state.get("missing_rgb", 0)
                if count and count not in samples:
                    samples[count] = dict(observed=now, processing_ms=state["latency_ms"],
                                          phase=state["phase"], frames=state["frames"])
                if wire is None and not sender.is_alive():
                    sender.join()
                    if sender.exitcode:
                        raise RuntimeError("publisher failed")
                    wire = json.loads((output/"wire.json").read_text())
                    last = wire["frames"][-1]
                if wire is not None:
                    if (count and reader.rows[count-1]["seq"] == last["seq"]) or now >= last["end"] + 1.:
                        break
                time.sleep(.003)
        finally:
            if sender.is_alive():
                sender.terminate()
                sender.join()
        stopped = time.monotonic()
        session.finish()
        final = _wait(session, reader, lambda s: s["phase"] == "ready")
        usage = resource.getrusage(resource.RUSAGE_SELF)
        cost = dict(cpu_s=usage.ru_utime+usage.ru_stime, peak_rss_kib=usage.ru_maxrss,
                    finish_s=time.monotonic()-stopped, drain_s=stopped-last["end"])
    directory, = output.glob("slam-*")
    for i, sample in samples.items():
        reader.rows[i-1].update(sample)
    _write(output/"reader.json", dict(frames=reader.rows, diagnostics=reader.diagnostics,
                                    resources=cost, loops=final["loops"]))
    return directory, reader.rows, wire, cost


def _stats(values):
    if not values:
        return None
    p50, p95, maximum = np.percentile(values, [50, 95, 100])
    return dict(count=len(values), p50=float(p50), p95=float(p95), max=float(maximum))


def _score(fixture, directory, wrist, mode, rows, wire, icp_points=6000):
    labels = json.loads((fixture/"evaluation/schedule.json").read_text())
    if labels["sensor_digest"] != wire["digest"] or labels["expected"] != len(wire["frames"]):
        raise ValueError("wrong truth for this recording")
    meta, stored = read_recording(directory/"sensors")
    recorded = [frame.seq for frame in stored]
    if recorded != [r["seq"] for r in rows] or (mode == "lidar" and "depth_m" in meta["channels"]):
        raise AssertionError("recording and observations differ or unexpected depth")
    report = json.loads((directory/"map/report.json").read_text())
    replay(directory/"sensors", directory/"replay", wrist, mode, icp_points=icp_points)
    if json.loads((directory/"replay/report.json").read_text()) != report:
        raise AssertionError("replay report mismatch")
    with (np.load(directory/"map/estimate.npz", allow_pickle=False) as live,
          np.load(directory/"replay/estimate.npz", allow_pickle=False) as offline,
          np.load(fixture/"evaluation/truth.npz", allow_pickle=False) as truth):
        for key in live.files:
            if key != "timings_s":
                np.testing.assert_array_equal(live[key], offline[key])
        seq = live["seq"].astype(np.int64) - 1
        accepted = (seq + 1).tolist()
        expected = truth["bodies"][seq]
        gauge = expected[0] @ np.linalg.inv(live["bodies"][0])
        quality = _trajectory(expected, live["bodies"], gauge, seq, labels["expected"])
        quality["max_error_m"] = float(_pose_errors(expected, gauge @ live["bodies"])[0].max())
        quality["raw_ate_m"] = _trajectory(expected, live["uncorrected_bodies"], gauge, seq,
                                         labels["expected"])["ate_rmse_m"]
    sent = {r["seq"]: r for r in wire["frames"] if r["ok"]}
    if (sorted(accepted + [s for s, _ in report["failed"]]) != recorded
            or not set(recorded) <= sent.keys() or len(set(recorded)) != len(recorded)):
        raise AssertionError("unaccounted sequences")
    valid = [r for r in rows if "observed" in r]
    total = len(wire["frames"])
    holes = sorted(set(sent)-set(recorded))
    return dict(case=labels["name"], mode=mode, input_sha256=wire["digest"],
                recording_sha256=meta["sha256"], expected=total, sent=len(sent), recorded=len(rows),
                missed=holes, tracked=len(accepted), failed=report["failed"], tracked_seq=accepted,
                longest_untracked=int(max(np.diff([0, *accepted, total+1]))-1),
                loops=[[accepted[i], accepted[j]] for i, j in report["loop_candidates"]],
                accepted_loops=[[accepted[i], accepted[j]] for i, j in report["accepted_loops"]],
                recoveries=report.get("recoveries", []), replay_identical=True, quality=quality,
                late_ms=_stats([1000*(r["image"]-r["due"]) for r in wire["frames"]]),
                send_to_read_ms=_stats([1000*(r["read"]-sent[r["seq"]]["primary"]) for r in rows]),
                processing_ms=_stats([r["processing_ms"] for r in valid]),
                due_to_preview_ms=_stats([1000*(r["observed"]-sent[r["seq"]]["due"]) for r in valid]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("lidar", "rgbd"), default="lidar")
    parser.add_argument("--slow", action="store_true", help="stretch simulated motion and capture to 5 Hz")
    parser.add_argument("--icp-points", type=int, default=6000)
    parser.add_argument("--domain", type=int, default=187)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    (args.output/"dds.xml").write_text(_LOOPBACK)
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    cv2.setNumThreads(1)
    data = Path("payload/data")
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json", PLATE)
    directory, rows, wire, cost = _capture(args.fixture/"sensors", args.output, wrist,
                                          args.domain, args.mode, args.slow, args.icp_points)
    result = _score(args.fixture, directory, wrist, args.mode, rows, wire, args.icp_points)
    result.update(icp_points=args.icp_points, resources=cost, hz=5 if args.slow else 15,
                  disk_bytes=sum(p.stat().st_size for p in directory.rglob("*")
                                 if p.is_file() and "replay" not in p.relative_to(directory).parts))
    _write(args.output/"result.json", result)
    print(args.output, result["recorded"], result["tracked"], result["missed"],
          result["due_to_preview_ms"], result["quality"]["max_error_m"], flush=True)


if __name__ == "__main__":
    main()
