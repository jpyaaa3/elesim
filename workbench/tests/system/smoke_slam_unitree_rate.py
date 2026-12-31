"""Paced loopback transport from synthetic PointCloud2 to a public LiDAR reader.

Run once per point budget. Lag starts at the header stamp after assembling
XYZ and ends after decoding the public sample on this host. There is no
hardware, motion, simulation, registration or mapping in the measured path.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import csv
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import numpy as np

from elesim_protocol import DdsRuntimeSettings
from elesim_protocol.lidar import DdsLidarSubscriber, MAX_LIDAR_POINTS
from elesim_robot.go2.lidar_bridge import PrivateLidar
from elesim_robot.go2.lidar_cloud import LidarConfig
from elesim_robot.go2.lidar_relay import RobotLidar
from workbench.tests.system.smoke_slam_unitree import (
    _CLOUD, _LOOPBACK, _MOUNT, _cloud, _graph, _receive,
)


def _discover(ready):
    deadline = time.monotonic()+10.
    while not ready():
        if time.monotonic() >= deadline:
            raise TimeoutError("loopback sensor discovery timed out")
        time.sleep(.01)


def _private(pipe, settings, config, path, boot, points, scans, hz):
    with pipe, _graph("paced_cloud", settings) as (context, node):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2

        xyz = np.resize(np.array([[1., -.4, .2], [2., .5, -.3]], np.float32), (points, 3))
        writer = node.create_publisher(PointCloud2, _CLOUD, qos_profile_sensor_data)
        with closing(PrivateLidar(config, path, context=context, expected_uid=os.geteuid(),
                                  boot_id=boot)) as bridge:
            bridge.start()
            _discover(writer.get_subscription_count)
            pipe.send("ready")
            _receive(pipe)
            # Independent producer. Never wait for consumer progress between scans.
            stamps = []
            target = time.monotonic()
            for _ in range(scans):
                delay = target-time.monotonic()
                if delay > 0.:
                    time.sleep(delay)
                target = time.monotonic()+1./hz
                cloud, stamp = _cloud(xyz, config.frame_id)
                writer.publish(cloud)
                stamps.append(stamp)
            pipe.send(stamps)
            _receive(pipe)
            pipe.send(bridge.diagnostics)


def _collect(pipe, graph, reader, relay, config, args):
    _discover(lambda: graph.count_publishers(reader.topic) == graph.count_subscribers(reader.topic) == 1
              and relay.diagnostics["ipc"]["connected"])
    pipe.send("start")
    end = time.monotonic()+args.scans/args.hz+10.
    stamps, received = None, {}
    previous = 0
    while time.monotonic() < end:
        scan = reader.recv_latest(timeout_ms=20)
        if scan is not None:
            arrival = time.time()
            if (scan.seq <= previous or scan.raw_time_s in received or scan.raw_time_s != scan.ts
                    or scan.calibration_id != config.calibration_id or len(scan.xyz_m) != args.points):
                raise AssertionError("unexpected scan order, timestamp, calibration or point count")
            received[scan.raw_time_s] = (scan.seq, arrival)
            previous = scan.seq
        if stamps is None and pipe.poll():
            stamps = _receive(pipe)
            end = time.monotonic()+1.  # Drain late scans even when the last input was lost.
        if len(received) == args.scans and stamps is not None and scan is None:
            break
    if stamps is None:
        raise TimeoutError("paced publisher did not finish")
    # Snapshot before the bridge disconnects.
    robot = relay.diagnostics
    pipe.send("drained")
    return stamps, received, _receive(pipe), robot


def _report(args, stamps, received, bridge, robot):
    if (len(stamps) != args.scans or np.any(np.diff(stamps) <= 0.)
            or not received.keys() <= set(stamps)):
        raise AssertionError("inconsistent capture stamps")
    lags = []
    with (args.output/"scans.csv").open("x", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(("input_index", "capture_s", "bridge_seq", "subscriber_s", "transport_lag_ms"))
        for i, stamp in enumerate(stamps, 1):
            seq, arrival = received.get(stamp, (None, None))
            lag = None if arrival is None else (arrival-stamp)*1000.
            if lag is not None:
                if lag < 0.:
                    raise AssertionError("host clock moved backwards")
                lags.append(lag)
            log.writerow((i, stamp, seq, arrival, lag))
    if not lags:
        raise AssertionError(f"no public scans: bridge={bridge}, robot={robot}")
    p50, p99 = np.percentile(lags, [50, 99])
    return dict(scope="synthetic loopback PointCloud2 stamp to decoded public LiDAR", points=args.points,
                domain=args.domain, private_domain=args.private_domain, target_hz=args.hz,
                input_hz=(len(stamps)-1)/(stamps[-1]-stamps[0]), inputs=len(stamps),
                private_received=bridge["received"], ipc_sent=bridge["ipc"]["sent"],
                published=robot["published"], received=len(received), gaps=len(stamps)-len(received),
                transport_lag_ms=dict(p50=float(p50), p99=float(p99), max=max(lags)),
                bridge=bridge, robot=robot)


def probe(args, tmp):
    xml = tmp/"cyclonedds.xml"
    xml.write_text(_LOOPBACK)
    config = LidarConfig("synthetic_lidar", tuple(_MOUNT.ravel().tolist()), stamp_offset_s=0.,
                         uncertainty_s=.001, deskewed=True)
    path = str(tmp/"rate.lidar")
    system = "rate_" + uuid4().hex[:12]
    source, boot, bridge_boot = "robot_" + system, uuid4().hex, uuid4().hex
    settings = DdsRuntimeSettings(system_id=system, domain_id=args.domain, vendor_config=str(xml))
    private = DdsRuntimeSettings(system_id=system, domain_id=args.private_domain, vendor_config=str(xml))
    mp = multiprocessing.get_context("spawn")
    parent, child = mp.Pipe()
    worker = mp.Process(target=_private, args=(child, private, config, path, bridge_boot,
                                                args.points, args.scans, args.hz))
    worker.start()
    child.close()
    try:
        if _receive(parent) != "ready":
            raise RuntimeError("private process did not start")
        with (
            _graph("rate_observer", settings) as (_, graph),
            closing(RobotLidar(config, path, settings=settings, endpoint_id=source, boot_id=boot,
                               bridge_boot_id=bridge_boot, expected_uid=os.geteuid(),
                               connected=lambda: True)) as relay,
            closing(DdsLidarSubscriber(settings=settings, endpoint_id="rate_reader",
                                       expected_source_id=source, expected_boot_id=boot)) as reader,
        ):
            relay.start()
            result = _collect(parent, graph, reader, relay, config, args)
        worker.join(5.)
        if worker.exitcode != 0:
            raise RuntimeError(f"private process exit: {worker.exitcode}")
        return _report(args, *result)
    finally:
        parent.close()
        if worker.is_alive():
            worker.kill()
            worker.join(2.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, default=183)
    parser.add_argument("--private-domain", type=int, default=182)
    parser.add_argument("--points", type=int, default=1440)
    parser.add_argument("--hz", type=float, default=25.)
    parser.add_argument("--scans", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True, help="new report directory")
    args = parser.parse_args()
    if args.domain == args.private_domain:
        parser.error("private and shared domains must differ")
    if not (60 <= args.points <= MAX_LIDAR_POINTS and 2 <= args.scans <= 10000 and 1 <= args.hz <= 1000):
        parser.error(f"expected 60..{MAX_LIDAR_POINTS} points, 2..10000 scans and 1..1000 Hz")
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="unitree-rate-") as temp:
        report = probe(args, Path(temp).resolve())
    text = json.dumps(report, allow_nan=False)
    (args.output/"report.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
