"""Real ROS 2 loopback from Sim ray casting to Pilot tracking and replay.

The Go2 assembly, mock mesh, sensor worker and mapping session run in one
process. Scripted post-step poses substitute for a dynamics run. Only sensor
observations cross DDS. No camera, robot commands or hardware are involved.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.laser import LidarSource
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.replay import replay
from elesim_pilot.slam.session import Route, SlamSession
from elesim_protocol import DdsRuntimeSettings
from elesim_sim.simulation.lidar_worker import LidarWorker
from elesim_sim.vision.sim_camera.async_worker import (
    CameraRenderSpec, CameraStateSnapshot, movable_urdf_joint_names,
)
from workbench.tests.system.smoke_slam_lidar import _LOOPBACK, _PLATE, _wait


def _scene(root, data):
    # The ground plane alone leaves horizontal translation and yaw unobservable.
    # Four walls and the ceiling are ordinary schema-1 scene geometry.
    mesh = (b"v -1.7 -1.4 0\nv 2 -1.4 0\nv 2 1.5 0\nv -1.7 1.5 0\n"
            b"v -1.7 -1.4 1.8\nv 2 -1.4 1.8\nv 2 1.5 1.8\nv -1.7 1.5 1.8\n"
            b"f 1 5 6\nf 1 6 2\nf 2 6 7\nf 2 7 3\nf 3 7 8\nf 3 8 4\n"
            b"f 4 8 5\nf 4 5 1\nf 5 7 6\nf 5 8 7\n")
    (root / "room.obj").write_bytes(mesh)
    obj = dict(object_id="room", label="room", role="obstacle", mesh_file="room.obj",
               sha256=hashlib.sha256(mesh).hexdigest(), observed_points=8, predicted_points=0)
    manifest = root / "scene.json"
    manifest.write_text(json.dumps(dict(schema_version=1, scene_id="room", frame_id="world",
                                        units="m", provenance={}, objects=[obj])))
    path = str(data / "models/assemblies/zed-mini/robot.physics.urdf")
    return CameraRenderSpec(
        path, (0., 0., .32), (0., 0., 0.), False, False, .01, (0., 0., -9.81), 4, True,
        robot_joint_names=movable_urdf_joint_names(path),
        mock_assets=(str(data / "models/objects/demo_box.obj"),),
        scene_manifest=str(manifest), scene_revision=hashlib.sha256(manifest.read_bytes()).hexdigest())


def _snapshot(spec, step, index):
    joints = tuple(.8 if "thigh" in name else -1.6 if "calf" in name
                   else -.13 if name == "j_plate_housing" else 0. for name in spec.robot_joint_names)
    quat = Rotation.from_euler("z", .004 * index).as_quat()
    return CameraStateSnapshot(
        epoch=1, sim_step=step * 20, sim_time_s=step * .2, robot_joint_positions=joints,
        root_pos=(.015 * index, -.006 * index, .32), root_quat_wxyz=tuple(np.roll(quat, 1)),
        mock_asset_id="demo_box", mock_position=(.78, 0., .275), mock_euler_deg=(0., 0., 0.),
        capture_time_s=time.time())


def _capture(session, reader, worker, spec):
    session.bind(Route(reader.source, reader.boot, "sim", ("lidar",), lambda _: reader))
    session.start("lidar")
    submitted = []

    def submit(index):
        sample = _snapshot(spec, 1 + len(submitted), index)
        if worker.capture(sample.sim_time_s, lambda: sample) is None:
            raise RuntimeError(f"missed virtual sensor deadline: {worker.diagnostics()}")
        submitted.append(sample)
        return True

    # Volatile discovery may lose the first publication. Hold the robot still
    # and retry with a fresh capture until the source admits its first scan.
    _wait(session, reader, lambda _: reader.diagnostics["accepted"] > 0,
          publish=lambda: submit(0), timeout=12.)
    start = len(submitted) - 1
    for i in range(12):
        if i:
            time.sleep(.2)
            submit(i)
        state = _wait(session, reader, lambda s: s["frames"] >= i + 1)
        if (state["phase"] != "tracking" or state["frames"] != i + 1 or state["dropped"]
                or state["rgb_frames"] or state["missing_rgb"] != i + 1
                or state["camera_pose"] is not None or not state["points"] or not state["path"]):
            raise AssertionError(f"inconsistent live state at pose {i}: {reader.diagnostics}")
    session.finish()
    final = _wait(session, reader, lambda s: s["phase"] == "ready", timeout=15.)
    if final["frames"] != len(submitted) - start or final["dropped"] or not final["points"]:
        raise AssertionError(f"incomplete final map: {reader.diagnostics}")
    return submitted[start:], start


def _check_scene(xyz, mount, initial):
    world = xyz @ mount[:3, :3].T + mount[:3, 3] + initial.root_pos
    x, y, z = world.T
    hits = dict(floor=int(np.sum(abs(z) < 1e-5)), wall=int(np.sum(abs(x - 2.) < 1e-5)),
                box=int(np.sum((abs(x - .72) < 1e-5) & (abs(y) <= .04001)
                               & (abs(z - .275) <= .08001))))
    if min(hits.values()) < 10:
        raise AssertionError(f"missing floor, wall or foreground mock box: {hits}")
    return hits


def _quality(bodies, samples):
    # Pilot maps relative to the initial body. No alignment or scale fitting.
    expected = np.asarray([s.root_pos for s in samples]) - samples[0].root_pos
    rotation = Rotation.from_quat(np.roll([s.root_quat_wxyz for s in samples], -1, axis=1))
    errors = np.linalg.norm(bodies[:, :3, 3] - expected, axis=1)
    angles = (rotation.inv() * Rotation.from_matrix(bodies[:, :3, :3])).magnitude()
    metrics = dict(ate_rmse_m=float(np.sqrt(np.mean(errors**2))),
                   max_error_m=float(errors.max()), max_rotation_deg=float(np.rad2deg(angles.max())),
                   expected_end_m=expected[-1].tolist(), estimated_end_m=bodies[-1, :3, 3].tolist())
    # Fixture-specific regression limits for an ideal, instantaneous room scan.
    if not (metrics["ate_rmse_m"] < .015 and metrics["max_error_m"] < .025
            and metrics["max_rotation_deg"] < 1.):
        raise AssertionError(f"unexpected tracking error in simulated room: {metrics}")
    return metrics


def _verify(directory, reader, wrist, samples, start):
    sensors = directory / "sensors"
    meta, stream = read_recording(sensors)
    if (meta["schema_version"] != 4 or not meta.get("mask_model")
            or meta["source"] != reader.source or meta["boot"] != reader.boot
            or meta["calibration"] != wrist.digest or len(meta["lidar_calibration"]) != 64
            or set(meta["channels"]) != {"lidar"}):
        raise AssertionError(meta)
    mount = np.asarray(meta["T_BL"])
    np.testing.assert_allclose(mount[:3, 3], [.28945, 0., -.046825], atol=1e-8)
    np.testing.assert_allclose(mount[:3, :3], Rotation.from_euler("y", 2.8782).as_matrix(), atol=1e-8)
    for seq, (frame, sample) in enumerate(zip(stream, samples, strict=True), start=start):
        clock = frame.capture_clock
        if (frame.seq != seq or frame.deskewed is not True or frame.lidar_stamp != frame.stamp
                or clock is None or clock.raw_s != sample.capture_time_s or clock.uncertainty_s != 0.
                or clock.clock_kind != "sim_wall" or any(v is not None for v in (
                    frame.point_time_s, frame.q, frame.K, frame.bgr, frame.depth_m,
                    frame.right_bgr, frame.image_seq, frame.image_stamp))):
            raise AssertionError(f"lost capture identity or spurious camera data at scan {seq}")
        np.testing.assert_allclose(frame.stamp, sample.capture_time_s, rtol=0., atol=1e-6)
        if seq == start:
            hits = _check_scene(frame.lidar, mount, sample)
    online = json.loads((directory / "map/report.json").read_text())
    offline = replay(sensors, directory / "replay", wrist, "lidar")
    for report in (online, offline):
        if (report["sensor_digest"] != meta["sha256"] or report["tracked"] != len(samples)
                or report["failed"] or not report["points"] or report["camera_nodes"] != 0):
            raise AssertionError(report)
    with (np.load(directory / "map/estimate.npz", allow_pickle=False) as live,
          np.load(directory / "replay/estimate.npz", allow_pickle=False) as saved):
        np.testing.assert_array_equal(live["seq"], np.arange(start, start + len(samples)))
        if live["camera_seq"].shape != (0,) or live["cameras"].shape != (0, 4, 4):
            raise AssertionError("unexpected camera estimates without wrist observations")
        for key in ("seq", "camera_seq", "bodies", "cameras", "points", "uncorrected_bodies"):
            np.testing.assert_array_equal(saved[key], live[key])
        quality = _quality(live["bodies"], samples)
    return dict(online, first_hits=hits, quality=quality, replay_identical=True)


def probe(root, data, domain, *, stride=1, separate_process=False):
    system = "ray_" + uuid4().hex[:12]
    source, boot = "sim_" + system, uuid4().hex
    vendor = root / "cyclonedds.xml"
    vendor.write_text(_LOOPBACK)
    settings = DdsRuntimeSettings(system_id=system, domain_id=domain, vendor_config=str(vendor))
    spec = _scene(root, data)
    wrist = Wrist(data / "models/arm/default.json", data / "calibration/cameras/zed_mini.hand_eye.json",
                  _PLATE)
    reader = LidarSource("", settings, source, boot, wrist_digest=wrist.digest, role="sim")
    with (closing(LidarWorker(hz=10., stride=stride, separate_process=separate_process,
                              settings=settings, endpoint_id=source, boot_id=boot)) as worker,
          closing(SlamSession(root, wrist)) as session):
        worker.configure(spec, 1, timeout_s=15.)
        samples, start = _capture(session, reader, worker, spec)
    stats = worker.diagnostics()
    if stats != dict(published=start + len(samples), replaced=0, discarded=0, failures=0):
        raise AssertionError(stats)
    directory, = root.glob("slam-*")
    report = _verify(directory, reader, wrist, samples, start)
    return dict(report, system=system, domain=domain, lidar_stride=stride, lidar_process=separate_process,
                discovery_skipped=start,
                worker=stats, diagnostics=reader.diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, default=184)
    parser.add_argument("--lidar-process", action="store_true")
    parser.add_argument("--lidar-stride", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    args = parser.parse_args()
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    if any(importlib.util.find_spec(name) is None for name in ("rclpy", "elesim_interfaces")):
        parser.error("source ROS 2 and the EleSim interface overlay containing LidarScan")
    with TemporaryDirectory(prefix="elesim-slam-sim-lidar-") as tmp:
        report = probe(Path(tmp), args.data, args.domain, stride=args.lidar_stride,
                       separate_process=args.lidar_process)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
