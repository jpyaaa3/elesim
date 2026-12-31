"""Loopback-only synthetic PointCloud2 -> bridge IPC -> Robot DDS -> Pilot SLAM.

Run as a module with the ROS 2 and EleSim interfaces overlays. The two graphs
live in separate processes. No hardware, control socket or service is used.
With --wrist, use raw rolling scans and sparse stamped wrist RGB without depth.
"""
from __future__ import annotations

import argparse
from array import array
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.laser import LidarSource
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.session import Route, SlamSession
from elesim_protocol import DdsEncodedRgbdPublisher, DdsRuntimeSettings, rgbd_from_encoded_frame
from elesim_protocol.lidar import lidar_topic
from elesim_robot.go2.lidar_cloud import LidarConfig
from workbench.research.experiments.slam.room import Room, pose
from workbench.tests.system.smoke_slam_broker import _LOOPBACK
from workbench.tests.system.smoke_slam_lidar import _K, _MOUNT, _PLATE, _samples, _wait


_CLOUD = "/utlidar/cloud"
_CLOCK_OFFSET = -.003
_PHOTO_SKEW = .002
_CAMERA_ID = "zedm-v1:r0:b63000:" + "c"*64  # Synthetic Robot optics.


def _fixture(wrist, source, boot, with_wrist):
    if not with_wrist:
        room = Room(17)
        return [room.lidar(pose((.012*i, 0., 0.)) @ _MOUNT) for i in range(8)], {}
    samples, images = [], {}
    for scan, image in _samples(wrist, source, boot):
        # The sensor sees each landmark from a different position during a
        # 20 ms sweep. Assume 5 cm/s forward within that sweep. Only the raw
        # XYZ and relative times cross the bridge, never the mock trajectory.
        # Inject two unmistakable body returns among the room samples.
        # The bridge must preserve them and only Pilot should mask them.
        body = np.array([[.08, .01, -.04], [-.09, -.02, .01]])
        echoes = (body - _MOUNT[:3, 3]) @ _MOUNT[:3, :3]
        points = np.vstack((scan.xyz_m, echoes))
        offsets = np.linspace(-.020, 0., len(points), dtype=np.float32)
        returns = np.column_stack((points, offsets)).astype(np.float32)
        returns[:, 0] -= .05*offsets
        samples.append(returns)
        if image is not None:
            images[scan.seq] = replace(image, metadata=replace(image.metadata, calibration_id=_CAMERA_ID))
    return samples, images


@contextmanager
def _graph(name, settings):
    # Configure each process before its first rclpy import. Do not inherit a
    # deployment's peer list, vendor file or security enclave for this fixture.
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    args = settings.apply_environment()
    from rclpy.context import Context
    from rclpy.node import Node

    context = Context()
    context.init(args=list(args), domain_id=settings.domain_id)
    try:
        node = Node(name, context=context, enable_rosout=False, start_parameter_services=False)
        try:
            yield context, node
        finally:
            node.destroy_node()
    finally:
        context.shutdown()


def _cloud(points, frame_id):
    from sensor_msgs.msg import PointCloud2, PointField

    cloud = PointCloud2()
    cloud.header.frame_id = frame_id
    cloud.height, cloud.width = 1, len(points)
    fields = ("x", "y", "z", "point_time_s")[:points.shape[1]]
    cloud.fields = [PointField(name=axis, offset=4*i, datatype=PointField.FLOAT32, count=1)
                    for i, axis in enumerate(fields)]
    cloud.point_step = 4*len(fields)
    cloud.row_step = cloud.point_step*len(points)
    cloud.is_dense, cloud.is_bigendian = True, False
    cloud.data = array("B", points.astype("<f4", copy=False).tobytes())
    stamp = cloud.header.stamp
    stamp.sec, stamp.nanosec = divmod(time.time_ns(), 10**9)
    return cloud, stamp.sec + stamp.nanosec/1e9


def _receive(pipe, timeout=15.):
    if not pipe.poll(timeout):
        raise TimeoutError("synthetic sensor synchronization timed out")
    return pipe.recv()


def _private(pipe, settings, config, path, bridge_boot, samples, shared_topic):
    from elesim_robot.go2.lidar_bridge import PrivateLidar

    with pipe, _graph("synthetic_cloud", settings) as (context, node):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2

        writer = node.create_publisher(PointCloud2, _CLOUD, qos_profile_sensor_data)
        with closing(PrivateLidar(config, path, context=context, expected_uid=os.geteuid(),
                                  boot_id=bridge_boot)) as bridge:
            bridge.start()
            deadline = time.monotonic()+10.
            while not writer.get_subscription_count():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no private subscription: {bridge.diagnostics}")
                time.sleep(.01)
            pipe.send("ready")
            # The test pipe only paces the fixture. All XYZ data reaching
            # Pilot must pass through both DDS graphs and the actual socket.
            for points in samples:
                _receive(pipe)
                cloud, stamp = _cloud(points, config.frame_id)
                pipe.send(stamp)
                if config.time_field:
                    # Match the public camera to this capture before releasing
                    # the private scan. A dropped photo must not pass silently.
                    _receive(pipe)
                writer.publish(cloud)
            _receive(pipe)
            rejected = bridge.diagnostics["rejected"]
            cloud, _ = _cloud(samples[-1], "wrong_frame")
            writer.publish(cloud)
            deadline = time.monotonic()+3.
            while bridge.diagnostics["rejected"] == rejected:
                if time.monotonic() > deadline:
                    raise AssertionError(f"invalid frame not rejected: {bridge.diagnostics}")
                time.sleep(.01)
            topics = dict(node.get_topic_names_and_types())
            if (shared_topic in topics or topics.get(_CLOUD) != ["sensor_msgs/msg/PointCloud2"]
                    or any(t.startswith("elesim_interfaces/") for types in topics.values() for t in types)):
                raise AssertionError(f"unexpected private graph: {topics}")
            pipe.send(bridge.diagnostics)
            _receive(pipe, timeout=25.)  # Pilot waits out the gap and finalizes the map.


@contextmanager
def _sensor(*args):
    # Never fork a process with active DDS threads.
    mp = multiprocessing.get_context("spawn")
    parent, child = mp.Pipe()
    process = mp.Process(target=_private, args=(child, *args))
    process.start()
    child.close()
    try:
        if _receive(parent) != "ready":
            raise RuntimeError("private sensor did not start")
        yield parent
        parent.send("done")
        process.join(5.)
        if process.exitcode != 0:
            raise RuntimeError(f"private sensor exit: {process.exitcode}")
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
            process.join(2.)
        if process.is_alive():
            process.kill()
            process.join(2.)


def _capture(session, reader, relay, pipe, graph, topic, samples, camera, images):
    session.bind(Route(reader.source, reader.boot, "robot", ("lidar",), {"lidar": reader}.__getitem__))
    session.start("lidar")
    _wait(session, reader, lambda _: graph.count_publishers(topic) == 1
          and graph.count_subscribers(topic) == 1 and relay.diagnostics["ipc"]["connected"]
          and (camera is None or graph.count_subscribers(camera.topic) == 1),
          timeout=10.)
    stamps, photos = [], 0
    for i, points in enumerate(samples, 1):
        pipe.send(i)
        stamps.append(_receive(pipe))
        image = images.get(i)
        if image is not None:
            image = replace(image, ts=stamps[-1]+_CLOCK_OFFSET+_PHOTO_SKEW)
            _wait(session, reader, lambda _: reader.diagnostics["last_image_seq"] == image.seq,
                  publish=lambda: camera.publish(image))
            photos += 1
        if camera is not None:
            # Inject the selected Robot's feedback at the session boundary
            # even during RGB gaps. smoke_topology covers its DDS transport.
            t = stamps[-1]+_CLOCK_OFFSET
            q = [-.08, .02*i, .002*i, -.001*i]
            session.accept_telemetry(
                dict(q_source="measured", slam_arm_samples=[
                    [t+dt, t-100.+dt, *q] for dt in (-.03, -.02, -.01, 0.)]),
                source_id=reader.source, source_boot_id=reader.boot)
            pipe.send("publish")
        state = _wait(session, reader, lambda s: s["frames"] >= i)
        if (state["phase"] != "tracking" or state["frames"] != i or state["missing_rgb"] != i-photos
                or state["rgb_frames"] != photos or state["pose"] is None
                or (state["camera_pose"] is None) != (image is None)
                or state["scan_points"] != len(points)):
            raise AssertionError(f"invalid LiDAR tracking at scan {i}: {reader.diagnostics}")
        time.sleep(.1)
    pipe.send("invalid")
    private = _receive(pipe)
    if (private["received"] != len(samples)+1 or private["rejected"] != 1
            or private["ipc"]["sent"] != len(samples) or "frame" not in private["last_error"]):
        raise AssertionError(f"unexpected private delivery: {private}")
    # Wait beyond the Pilot observation timeout. A rejected frame must not
    # advance the recording or duplicate the last map update.
    lost = _wait(session, reader, lambda s: s["phase"] == "lost")
    public = relay.diagnostics
    if public["ipc"]["received"] != len(samples) or public["published"] != len(samples):
        raise AssertionError(f"unexpected Robot delivery: {public}")
    if (lost["frames"] != len(samples) or reader.diagnostics["accepted"] != len(samples)
            or reader.diagnostics["matched_images"] != len(images) or lost["reason"] != "no fresh observation"):
        raise AssertionError(f"unexpected outage: {reader.diagnostics}")
    topics = dict(graph.get_topic_names_and_types())
    if (any(t.startswith("/utlidar/") or "sensor_msgs/msg/PointCloud2" in types
            for t, types in topics.items())
            or topics.get(topic) != ["elesim_interfaces/msg/LidarScan"]):
        raise AssertionError(f"unexpected shared graph: {topics}")
    session.finish()
    _wait(session, reader, lambda s: s["phase"] == "ready", timeout=15.)
    return stamps, private, lost["age_s"]


def _verify(directory, config, reader, wrist, samples, stamps, images):
    meta, stream = read_recording(directory/"sensors")
    channels = {"lidar", "point_time_s", "bgr"} if images else {"lidar"}
    if (meta["schema_version"] != 4 or not meta.get("mask_model")
            or meta["source"] != reader.source or meta["boot"] != reader.boot
            or meta["calibration"] != wrist.digest or meta["lidar_calibration"] != config.calibration_id
            or set(meta["channels"]) != channels or meta["baseline_m"] is not None):
        raise AssertionError(meta)
    np.testing.assert_array_equal(meta["T_BL"], _MOUNT)
    mounts = []
    for seq, (frame, points, raw) in enumerate(zip(stream, samples, stamps, strict=True), 1):
        clock = frame.capture_clock
        if (frame.lidar_valid is None or frame.lidar_valid.shape != (len(points),)
                or (frame.valid_mask is None) != (seq not in images)
                or frame.seq != seq or clock is None or clock.clock_kind != "unitree_ros" or clock.raw_s != raw
                or clock.uncertainty_s != config.uncertainty_s or frame.lidar_stamp != frame.stamp
                or frame.deskewed != config.deskewed or frame.depth_m is not None
                or (frame.point_time_s is None) != config.deskewed):
            raise AssertionError(f"invalid measurement metadata at {frame.seq}")
        np.testing.assert_allclose(frame.stamp, raw+config.stamp_offset_s, rtol=0., atol=1e-6)
        np.testing.assert_array_equal(frame.lidar, points[:, :3])
        if not config.deskewed:
            np.testing.assert_array_equal(frame.point_time_s, points[:, 3])
            if frame.lidar_valid[-2:].any():
                raise AssertionError("injected body points reached the map")
            joints = frame.joint_samples
            if (joints is None or len(joints) < 4 or joints[0, 0] > frame.stamp-.02
                    or joints[-1, 0] < frame.stamp):
                raise AssertionError("rolling scan lost its independent encoder window")
        elif frame.joint_samples is not None:
            raise AssertionError("invented a measurement for LiDAR-only capture")
        image = images.get(seq)
        if image is None:
            if any(v is not None for v in (frame.bgr, frame.q, frame.K, frame.image_stamp, frame.image_seq)):
                raise AssertionError(f"stale photo or arm joints at scan {seq}")
        else:
            if image.has_depth or frame.image_seq != image.seq:
                raise AssertionError(f"wrong RGB sample at scan {seq}")
            np.testing.assert_allclose(frame.image_stamp-frame.stamp, _PHOTO_SKEW, rtol=0., atol=1e-6)
            np.testing.assert_array_equal(frame.bgr, rgbd_from_encoded_frame(image).color_bgr)
            np.testing.assert_array_equal(frame.q, image.metadata.arm_q)
            np.testing.assert_array_equal(frame.K, _K)
            mounts.append(wrist(frame.q))
    camera = json.loads((directory/"camera.json").read_text())
    stats = camera["self_filter"]
    total = sum(map(len, samples))
    if (stats["processed_points"] != total
            or stats["unmeasured_points"] != (0 if images else total)):
        raise AssertionError(stats)
    report = json.loads((directory/"map/report.json").read_text())
    report.update(self_filter=stats)
    if (report["sensor_digest"] != meta["sha256"] or report["tracked"] != len(samples)
            or report["failed"] or not report["points"] or report["camera_nodes"] != len(images)
            or report.get("deskewed_scans", 0) != (0 if config.deskewed else len(samples))):
        raise AssertionError(report)
    with np.load(directory/"map/estimate.npz", allow_pickle=False) as estimate:
        bodies = estimate["bodies"]
        dx = float(bodies[-1, 0, 3] - bodies[0, 0, 3])
        if not dx > 0:
            raise AssertionError("no forward motion recovered")
        if images:
            if camera["calibration"] != _CAMERA_ID:
                raise AssertionError("Robot camera calibration lost")
            seqs = sorted(images)
            np.testing.assert_array_equal(estimate["camera_seq"], seqs)
            np.testing.assert_allclose(estimate["cameras"], bodies[np.array(seqs)-1] @ np.stack(mounts),
                                       rtol=0., atol=1e-9)
            report.update(camera_seq=seqs, camera_calibration=_CAMERA_ID,
                          point_time_range_s=[float(samples[0][0, 3]), float(samples[0][-1, 3])])
    return dict(report, body_dx_m=dx, source=reader.source, boot=reader.boot,
                lidar_calibration=config.calibration_id)


def probe(root, data, domain, private_domain, *, with_wrist=False):
    from elesim_robot.go2.lidar_relay import RobotLidar

    if domain == private_domain:
        raise ValueError("shared and private domains must differ")
    system = "laser_" + uuid4().hex[:12]
    source, boot, bridge_boot = "robot_" + system, uuid4().hex, uuid4().hex
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json",
                  _PLATE)
    config = LidarConfig("synthetic_lidar", tuple(_MOUNT.ravel().tolist()), stamp_offset_s=_CLOCK_OFFSET,
                         uncertainty_s=.001, deskewed=not with_wrist,
                         time_field="point_time_s" if with_wrist else "", time_unit="s" if with_wrist else "")
    samples, images = _fixture(wrist, source, boot, with_wrist)
    with TemporaryDirectory(prefix="slam-unitree-") as tmp:
        vendor = Path(tmp).resolve()/"cyclonedds.xml"
        vendor.write_text(_LOOPBACK)
        path = str(vendor.parent/"synthetic.lidar")
        private = DdsRuntimeSettings(system_id=system, domain_id=private_domain, vendor_config=str(vendor))
        settings = DdsRuntimeSettings(system_id=system, domain_id=domain, vendor_config=str(vendor))
        topic = lidar_topic(settings.namespace, source)
        camera_topic = f"/{system}/robot/rgbd" if with_wrist else ""
        reader = LidarSource(camera_topic, settings, source, boot, wrist_digest=wrist.digest, role="robot")
        with (
            _sensor(private, config, path, bridge_boot, samples, topic) as pipe,
            _graph("synthetic_observer", settings) as (_, graph),
            closing(DdsEncodedRgbdPublisher(camera_topic, settings=settings, endpoint_id=source, boot_id=boot))
            if with_wrist else nullcontext() as camera,
            closing(RobotLidar(config, path, settings=settings, endpoint_id=source, boot_id=boot,
                               bridge_boot_id=bridge_boot, expected_uid=os.geteuid(),
                               connected=lambda: True)) as relay,
            closing(SlamSession(root, wrist)) as session,
        ):
            relay.start()
            stamps, bridge, outage = _capture(session, reader, relay, pipe, graph, topic, samples,
                                              camera, images)
            diagnostics = relay.diagnostics
    directory, = root.glob("slam-*")
    report = _verify(directory, config, reader, wrist, samples, stamps, images)
    return dict(report, synthetic=True, domain=domain, private_domain=private_domain,
                bridge=bridge, robot=diagnostics, pilot=reader.diagnostics,
                outage_s=outage, graphs_isolated=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, default=183)
    parser.add_argument("--private-domain", type=int, default=182)
    parser.add_argument("--wrist", action="store_true", help="pair sparse wrist RGB with raw timed scans")
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--output", type=Path, required=True, help="new recording and report directory")
    args = parser.parse_args()
    if args.domain == args.private_domain:
        parser.error("shared and private domains must differ")
    if any(importlib.util.find_spec(name) is None for name in ("rclpy", "elesim_interfaces", "sensor_msgs")):
        parser.error("source ROS 2 and the EleSim interface overlay containing LidarScan")
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    report = probe(args.output, args.data, args.domain, args.private_domain, with_wrist=args.wrist)
    text = json.dumps(report, allow_nan=False)
    (args.output/"report.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
