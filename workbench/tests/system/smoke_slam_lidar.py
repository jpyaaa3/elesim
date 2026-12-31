"""ROS 2 loopback smoke for body LiDAR, sparse wrist RGB and Pilot replay.

Run as a module with the EleSim ROSIDL overlay and Cyclone DDS. This probe
uses independent ROS contexts in one process, no motion or physical devices.
With --inspection two of the four wrist photos include registered depth.
Compare the live map to independent replays with and without that channel.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import read_recording, write_recording
from elesim_pilot.slam.replay import replay, select
from elesim_pilot.slam.session import Route, SlamSession
from elesim_pilot.vision.perception_bridge.hand_eye import camera_world_transform
from elesim_protocol import (
    DdsEncodedRgbdPublisher, DdsRuntimeSettings, RgbdFrame, RgbdIntrinsics,
    encoded_frame_from_rgbd, rgbd_from_encoded_frame,
)
from elesim_protocol.lidar import DdsLidarPublisher, LidarScan
from workbench.research.experiments.slam.room import Room, pose
from workbench.tests.system.smoke_slam_broker import _LOOPBACK


_PLATE = pose((.315, 0., .087))
_MOUNT = pose((.29, 0., -.05))
_K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
_CAMERA_ID = "c"*64
_LASER_ID = "d"*64
_PHOTOS = (2, 3, 10, 11)
_DEPTH_SCANS = (2, 10)


def _samples(wrist, source, boot, *, inspection=False):
    """Render the sensor measurements ahead of the paced test."""
    room = Room(17)
    for seq in range(1, 13):
        body = pose((.012*(seq-1), 0., 0.))
        scan = LidarScan(source, boot, seq, 1., _LASER_ID, _MOUNT, room.lidar(body @ _MOUNT),
                         raw_time_s=1., clock_kind="sim", uncertainty_s=0., deskewed=True)
        image = None
        if seq in _PHOTOS:
            q = (-.08, .02*seq, .002*seq, -.001*seq)
            camera = camera_world_transform(
                dict(wrist.arm.context, base_world_T=body @ _PLATE), q, wrist.arm.mount,
                parent_frame=wrist.arm.parent_frame)
            bgr, depth = room.camera(camera, _K, (240, 320))
            if not inspection or seq not in _DEPTH_SCANS:
                depth = None
            raw = RgbdFrame(bgr, depth, 1. if depth is not None else 0.,
                            RgbdIntrinsics(260., 260., 159.5, 119.5, 320, 240),
                            seq=500+seq, ts=1., arm_q=q)
            image = encoded_frame_from_rgbd(raw, source_id=source, source_boot_id=boot,
                                             calibration_id=_CAMERA_ID)
        yield scan, image


def _wait(session, reader, condition, *, publish=None, timeout=5.):
    # Volatile latest-only delivery. Wait for receiver-side progress, never a
    # successful publish alone, including during initial DDS discovery.
    deadline = time.monotonic()+timeout
    retry = 0.
    while True:
        state = session.status()
        now = time.monotonic()
        if state["phase"] == "failed" or now >= deadline:
            raise RuntimeError(f"SLAM {state['phase']} after {state['frames']} scans, "
                               f"{state['reason']!r}, diagnostics={reader.diagnostics}")
        if condition(state):
            return state
        if publish is not None and now >= retry:
            if not publish():
                raise RuntimeError("DDS publication failed")
            retry = now+.2
        time.sleep(.005)


def _check_inspection(state, seq):
    if (state["mode"] != "lidar" or state["requested_mode"] != "lidar_inspection"
            or state["inspection_frames"] != sum(i <= seq for i in _DEPTH_SCANS)):
        raise AssertionError(f"unexpected inspection state at scan {seq}")


def _capture(session, reader, writer, camera, stale, stale_boot, samples, automatic=False,
             *, inspection=False):
    first = samples[0][0]
    modes = ("lidar", "rgbd") if automatic else ("lidar",)
    if inspection:
        modes = ("lidar", "rgbd", "lidar_inspection")
    source_mode = "lidar_inspection" if inspection else "lidar"
    session.bind(Route(first.source_id, first.source_boot_id, "sim", modes, {source_mode: reader}.__getitem__))
    session.start("auto" if automatic else source_mode)

    def old_scan():
        stamp = time.time()
        return stale.publish(replace(first, source_boot_id=stale_boot, seq=900,
                                     ts=stamp, raw_time_s=stamp))

    state = _wait(session, reader, lambda _: reader.diagnostics["rejected_identity"] > 0,
                  publish=old_scan, timeout=12.)
    if state["frames"]:
        raise AssertionError("accepted a scan from a different boot")
    received, photos = [], 0
    next_tick = time.monotonic()
    for scan, image in samples:
        time.sleep(max(0., next_tick-time.monotonic()))
        next_tick = time.monotonic()+.25
        stamp = time.time()
        scan = replace(scan, ts=stamp, raw_time_s=stamp)
        if image is not None:
            image = replace(image, ts=stamp)
            _wait(session, reader, lambda _: reader.diagnostics["last_image_seq"] == image.seq,
                  publish=lambda: camera.publish(image))
            photos += 1
        # Once admitted, a slow geometric solve is not a transport loss.
        if automatic and scan.seq == 1:
            state = _wait(session, reader, lambda _: reader.diagnostics["accepted"] == 1,
                          publish=lambda: writer.publish(scan))
            if state["frames"] or state["mode"] != "auto":
                raise AssertionError("selected LiDAR before establishing a constraint")
            received.append((scan, image))
            continue
        state = _wait(session, reader, lambda s: s["frames"] >= scan.seq,
                      publish=lambda: reader.diagnostics["accepted"] >= scan.seq or writer.publish(scan))
        if inspection:
            _check_inspection(state, scan.seq)
        if (state["phase"] != "tracking" or state["frames"] != scan.seq
                or state["rgb_frames"] != photos or state["missing_rgb"] != scan.seq-photos
                or state["pose"] is None or not state["points"] or not state["path"]
                or (state["camera_pose"] is None) != (image is None)
                or (state["camera_hfov_rad"] is None) != (image is None)):
            raise AssertionError(f"inconsistent live preview at scan {scan.seq}: {reader.diagnostics}")
        received.append((scan, image))
    if reader.diagnostics["matched_images"] != photos:
        raise AssertionError(reader.diagnostics)
    session.finish()
    final = _wait(session, reader, lambda s: s["phase"] == "ready", timeout=15.)
    if inspection:
        _check_inspection(final, len(samples))
    if final["camera_pose"] is not None or not final["points"] or final["frames"] != len(samples):
        raise AssertionError("incomplete map or stale camera at final scan")
    return received


def _verify_depth_blocked(directory, wrist):
    """Remove depth on disk, independently of the estimator's channel selector."""
    meta, stream = read_recording(directory/"sensors")
    sensors = directory/"no-depth"
    fields = ("source", "boot", "calibration", "baseline_m", "T_BL", "lidar_calibration")
    stripped = write_recording(sensors, (replace(f, depth_m=None) for f in stream),
                               **{k: meta[k] for k in fields})
    if set(stripped["channels"]) != {"lidar", "bgr"} or stripped["sha256"] == meta["sha256"]:
        raise AssertionError("failed to isolate a depth-free control recording")
    output = directory/"replay-no-depth"
    control = replay(sensors, output, wrist, "lidar")
    if control["sensor_digest"] != stripped["sha256"] or control["failed"]:
        raise AssertionError(control)
    for name in ("estimate.npz", "rays.npz"):
        with (np.load(directory/"map"/name, allow_pickle=False) as live,
              np.load(output/name, allow_pickle=False) as blocked):
            if set(live.files) != set(blocked.files):
                raise AssertionError(f"unexpected replay contents in {name}")
            for key in set(live.files) - {"timings_s"}:
                np.testing.assert_array_equal(blocked[key], live[key])
    return stripped["sha256"]


def _verify(directory, wrist, samples, *, inspection=False):
    sensors = directory/"sensors"
    meta, stream = read_recording(sensors)
    first = samples[0][0]
    channels = {"bgr", "lidar", "depth_m"} if inspection else {"bgr", "lidar"}
    if (meta["schema_version"] != 4 or not meta.get("mask_model")
            or meta["source"] != first.source_id
            or meta["boot"] != first.source_boot_id or meta["calibration"] != wrist.digest
            or meta["lidar_calibration"] != _LASER_ID or meta["baseline_m"] is not None
            or set(meta["channels"]) != channels):
        raise AssertionError(meta)
    np.testing.assert_array_equal(meta["T_BL"], _MOUNT)
    camera = json.loads((directory/"camera.json").read_text())
    if camera["calibration"] != _CAMERA_ID:
        raise AssertionError("late first camera calibration was lost")
    mounts = []
    for frame, (scan, image) in zip(stream, samples, strict=True):
        expected_depth = inspection and scan.seq in _DEPTH_SCANS
        if (frame.seq != scan.seq or frame.deskewed is not True
                or (frame.depth_m is not None) != expected_depth
                or frame.point_time_s is not None or frame.right_bgr is not None):
            raise AssertionError(f"invalid LiDAR recording at scan {scan.seq}")
        clock = frame.capture_clock
        if (clock is None or clock.raw_s != scan.raw_time_s or clock.clock_kind != scan.clock_kind
                or clock.uncertainty_s != scan.uncertainty_s or frame.lidar_stamp != frame.stamp):
            raise AssertionError("lost laser clock provenance")
        np.testing.assert_allclose(frame.stamp, scan.ts, rtol=0., atol=1e-6)
        np.testing.assert_array_equal(frame.lidar, scan.xyz_m)
        if image is None:
            if any(v is not None for v in (frame.q, frame.K, frame.bgr, frame.image_seq, frame.image_stamp)):
                raise AssertionError("reused prior camera data during blackout")
        else:
            if frame.image_seq != image.seq or image.has_depth != expected_depth:
                raise AssertionError("wrong image sequence or depth association")
            np.testing.assert_allclose(frame.image_stamp, image.ts, rtol=0., atol=1e-6)
            np.testing.assert_array_equal(frame.q, image.metadata.arm_q)
            np.testing.assert_array_equal(frame.K, _K)
            decoded = rgbd_from_encoded_frame(image)
            np.testing.assert_array_equal(frame.bgr, decoded.color_bgr)
            if expected_depth:
                np.testing.assert_array_equal(frame.depth_m, decoded.depth_raw * decoded.depth_scale)
                if select(frame, "lidar").depth_m is not None:
                    raise AssertionError("wrist depth leaked into LiDAR tracking input")
            mounts.append(wrist(frame.q))
    online = json.loads((directory/"map/report.json").read_text())
    offline = replay(sensors, directory/"replay", wrist, "lidar")
    for report in (online, offline):
        if (report["sensor_digest"] != meta["sha256"] or report["tracked"] != len(samples)
                or report["failed"] or not report["points"] or report["camera_nodes"] != len(_PHOTOS)):
            raise AssertionError(report)
    with (np.load(directory/"map/estimate.npz", allow_pickle=False) as live,
          np.load(directory/"replay/estimate.npz", allow_pickle=False) as saved):
        np.testing.assert_array_equal(live["seq"], [s.seq for s, _ in samples])
        np.testing.assert_array_equal(live["camera_seq"], _PHOTOS)
        bodies = live["bodies"]
        np.testing.assert_allclose(live["cameras"], bodies[np.array(_PHOTOS)-1] @ np.stack(mounts),
                                   rtol=0., atol=1e-9)
        for key in ("seq", "camera_seq", "bodies", "cameras", "points", "uncorrected_bodies"):
            np.testing.assert_array_equal(saved[key], live[key])
        # Scans 4..9 have no image or measured arm observation. Verify that
        # tracking incorporated the moving scans rather than holding a pose.
        travelled = float(bodies[8, 0, 3]-bodies[3, 0, 3])
        gap = samples[8][0].ts-samples[3][0].ts
        if travelled <= 0. or gap <= 1.:
            raise AssertionError("expected forward motion through a sustained RGB outage")
    report = dict(online, camera_seq=list(_PHOTOS), outage_s=gap, outage_body_dx_m=travelled,
                  replay_identical=True)
    if inspection:
        blocked_digest = _verify_depth_blocked(directory, wrist)
        report.update(inspection_frames=len(_DEPTH_SCANS), inspection_seq=list(_DEPTH_SCANS),
                      depth_blocked_digest=blocked_digest, depth_blocked_replay_identical=True)
    return report


def probe(root, data, domain, *, automatic=False, inspection=False):
    from elesim_pilot.slam.laser import LidarSource

    if automatic and inspection:
        raise ValueError("inspection requires explicit LiDAR mode")
    system = "laser_" + uuid4().hex[:12]
    source, boot, previous = "sim_" + system, uuid4().hex, uuid4().hex
    vendor = root/"cyclonedds.xml"
    vendor.write_text(_LOOPBACK)
    settings = DdsRuntimeSettings(system_id=system, domain_id=domain, vendor_config=str(vendor))
    topic = f"/{system}/sim/rgbd"
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json",
                  _PLATE)
    samples = list(_samples(wrist, source, boot, inspection=inspection))
    reader = LidarSource(topic, settings, source, boot, wrist_digest=wrist.digest, role="sim",
                         inspection=inspection)
    with (
        closing(DdsLidarPublisher(settings=settings, endpoint_id=source, boot_id=boot)) as writer,
        closing(DdsLidarPublisher(settings=settings, endpoint_id=source, boot_id=previous)) as stale,
        closing(DdsEncodedRgbdPublisher(topic, settings=settings, endpoint_id=source, boot_id=boot)) as camera,
        closing(SlamSession(root, wrist)) as session,
    ):
        received = _capture(session, reader, writer, camera, stale, previous, samples, automatic,
                            inspection=inspection)
    directory, = root.glob("slam-*")
    report = _verify(directory, wrist, received, inspection=inspection)
    selection = json.loads((directory/"camera.json").read_text())
    if (selection["mode"] != "lidar" or (automatic and not selection["selection_reason"])
            or (inspection and selection["requested_mode"] != "lidar_inspection")):
        raise AssertionError("missing LiDAR selection")
    return dict(report, system=system, domain=domain, diagnostics=reader.diagnostics,
                requested=selection["requested_mode"], selection_reason=selection["selection_reason"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, default=183)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--auto", action="store_true", help="require verified selection before recording")
    mode.add_argument("--inspection", action="store_true", help="record sparse wrist depth alongside LiDAR")
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    args = parser.parse_args()
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    if any(importlib.util.find_spec(name) is None for name in ("rclpy", "elesim_interfaces")):
        parser.error("source ROS 2 and the EleSim interface overlay containing LidarScan")
    cv2.setNumThreads(1)
    with TemporaryDirectory(prefix="elesim-slam-lidar-") as tmp:
        report = probe(Path(tmp), args.data, args.domain, automatic=args.auto, inspection=args.inspection)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
