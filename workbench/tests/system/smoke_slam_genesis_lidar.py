"""Headless Genesis readback → Sim virtual LiDAR → ROS 2 DDS → Pilot SLAM.

This measures registration under prescribed slow motion. The floating Go2
and its joints are positioned at kinematic waypoints in zero gravity, with
contacts disabled. Only the measured post-step snapshot drives ray casting.
Neither locomotion stability nor physical sensor noise is tested here.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
from importlib.metadata import version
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
from elesim_pilot.slam.session import Route, SlamSession
from elesim_protocol import DdsRuntimeSettings
from elesim_sim.simulation.lidar_worker import LidarWorker
from elesim_sim.simulation.scene_artifact import add_scene_artifact
from elesim_sim.vision.sim_camera.async_worker import resolve_single_dof_indices
from workbench.tests.system.smoke_slam_sim_lidar import (
    _LOOPBACK, _PLATE, _scene, _snapshot, _verify, _wait,
)


_ARM_LAST = 5
_BODY_STEPS = 11
_TICKS = 10


def _waypoint(spec, index):
    """Five intervals moving only the arm, then eleven moving only the base."""
    base = _snapshot(spec, 0, max(0., index - _ARM_LAST))
    q = dict(zip(spec.robot_joint_names, base.robot_joint_positions, strict=True))
    progress = min(1., index / _ARM_LAST)
    q["j_plate_housing"] = -.13 + .05 * progress
    q["j_housing_wedge"] = min(1., 2. * progress)
    for name in q:
        if name.startswith("j_node") or name == "j_wedge_node0":
            q[name] = .05 * progress
    return np.asarray(base.root_pos), np.asarray(base.root_quat_wxyz), np.asarray(tuple(q.values()))


def _build(gs, spec):
    from elesim_sim.runtime import SimScene

    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=spec.dt, substeps=spec.substeps, gravity=spec.gravity),
        rigid_options=gs.options.RigidOptions(enable_collision=False, enable_self_collision=False,
                                              enable_joint_limit=False))
    scene.add_entity(gs.morphs.Plane())
    add_scene_artifact(scene, gs, spec.scene_manifest, collision=False,
                       expected_revision=spec.scene_revision)
    box = scene.add_entity(gs.morphs.Mesh(
        file=spec.mock_assets[0], pos=(.78, 0., .275), fixed=True, collision=False,
        file_meshes_are_zup=True, align=False))
    robot = scene.add_entity(gs.morphs.URDF(
        file=spec.urdf_path, fixed=False, pos=spec.robot_pos,
        merge_fixed_links=False, visualization=False))
    scene.build()
    sim = SimScene(scene=scene, go2_entity=robot, camera_render_epoch=1,
                   camera_joint_names=spec.robot_joint_names, update_visualizer_on_step=False)
    position, quat = sim._camera_vectors(box.get_pos(), box.get_quat())
    sim._render_mock_snapshot = dict(
        asset_id="demo_box", position=position.tolist(),
        euler_deg=Rotation.from_quat(np.roll(quat, -1)).as_euler("xyz", degrees=True).tolist())
    indices = list(resolve_single_dof_indices(robot, spec.robot_joint_names))

    def advance(index):
        for tick in range(1, _TICKS + 1):
            pos, wxyz, q = _waypoint(spec, max(0., index - 1 + tick / _TICKS))
            robot.set_pos(pos)
            robot.set_quat(wxyz)
            robot.set_dofs_position(q, dofs_idx_local=indices)
            robot.zero_all_dofs_velocity()
            sim.step()

    # Complete JIT and the first named-joint gather before starting discovery.
    advance(0)
    sim._capture_lidar_pose(sim.sim_time_s(spec.dt), moving_target=False)
    return sim, advance


def _capture(sim, advance, spec, session, reader, worker):
    session.bind(Route(reader.source, reader.boot, "sim", ("lidar",), lambda _: reader))
    session.start("lidar")
    measured = []

    def submit(index):
        advance(index)
        stamp = sim.sim_time_s(spec.dt)
        ticket = worker.capture(stamp, lambda: sim._capture_lidar_pose(stamp, moving_target=False))
        if ticket is None or ticket.sim_step != sim.sim_step_count:
            raise RuntimeError(f"missing post-step snapshot: {worker.diagnostics()}")
        measured.append(ticket)
        return True

    _wait(session, reader, lambda _: reader.diagnostics["accepted"] > 0,
          publish=lambda: submit(0), timeout=15.)
    start = len(measured) - 1
    for i in range(1 + _ARM_LAST + _BODY_STEPS):
        if i:
            time.sleep(.2)
            submit(i)
        state = _wait(session, reader, lambda s: s["frames"] >= i + 1)
        if (state["phase"] != "tracking" or state["dropped"] or state["rgb_frames"]
                or state["frames"] != i + 1 or not state["points"] or state["camera_pose"] is not None):
            raise AssertionError(f"bad live sample {i}: {reader.diagnostics}")
    session.finish()
    state = _wait(session, reader, lambda s: s["phase"] == "ready", timeout=15.)
    if state["frames"] != len(measured) - start or state["dropped"] or not state["points"]:
        raise AssertionError(f"incomplete map: {reader.diagnostics}")
    return measured[start:], start


def _phases(directory, spec, samples):
    # Check that the intended excitation actually happened before scoring
    # Pilot against measured motion. Do not fit the poses to the trajectory.
    for i, sample in enumerate(samples):
        pos, wxyz, q = _waypoint(spec, i)
        np.testing.assert_allclose(sample.root_pos, pos, atol=1e-4)
        np.testing.assert_allclose(sample.robot_joint_positions, q, atol=1e-4)
        np.testing.assert_allclose(abs(np.dot(wxyz, sample.root_quat_wxyz)), 1., atol=1e-6)
    stationary = samples[:_ARM_LAST + 1]
    q = np.asarray([s.robot_joint_positions for s in stationary])
    ranges = dict(zip(spec.robot_joint_names, np.ptp(q, axis=0).tolist(), strict=True))
    _, stream = read_recording(directory / "sensors")
    counts = [len(frame.lidar) for frame in stream][:_ARM_LAST + 1]
    with np.load(directory / "map/estimate.npz", allow_pickle=False) as atlas:
        poses = atlas["bodies"][:_ARM_LAST + 1]
    drift = float(np.linalg.norm(poses[:, :3, 3], axis=1).max())
    rotation = float(np.rad2deg(Rotation.from_matrix(poses[:, :3, :3]).magnitude().max()))
    result = dict(arm_only_frames=len(stationary), body_motion_frames=len(samples) - len(stationary),
                  slide_m=ranges["j_plate_housing"], roll_rad=ranges["j_housing_wedge"],
                  first_bend_rad=ranges["j_wedge_node0"], arm_only_return_counts=counts,
                  arm_only_max_drift_m=drift, arm_only_max_rotation_deg=rotation)
    if len(set(counts)) < 2 or not (drift < .005 and rotation < .25):
        raise AssertionError(f"expected varying arm occlusion with stationary body: {result}")
    return result


def probe(gs, root, data, domain):
    system = "gsray_" + uuid4().hex[:12]
    source, boot = "sim_" + system, uuid4().hex
    vendor = root / "cyclonedds.xml"
    vendor.write_text(_LOOPBACK)
    settings = DdsRuntimeSettings(system_id=system, domain_id=domain, vendor_config=str(vendor))
    spec = replace(_scene(root, data.resolve()), dt=.2 / _TICKS, gravity=(0., 0., 0.))
    sim, advance = _build(gs, spec)
    wrist = Wrist(data / "models/arm/default.json", data / "calibration/cameras/zed_mini.hand_eye.json",
                  _PLATE)
    reader = LidarSource("", settings, source, boot, wrist_digest=wrist.digest, role="sim")
    with (closing(LidarWorker(hz=10., settings=settings, endpoint_id=source, boot_id=boot)) as worker,
          closing(SlamSession(root, wrist)) as session):
        worker.configure(spec, sim.camera_render_epoch, timeout_s=15.)
        samples, start = _capture(sim, advance, spec, session, reader, worker)
    stats = worker.diagnostics()
    if stats != dict(published=start + len(samples), replaced=0, discarded=0, failures=0):
        raise AssertionError(stats)
    directory, = root.glob("slam-*")
    result = _verify(directory, reader, wrist, samples, start)
    return dict(result, phases=_phases(directory, spec, samples), domain=domain, system=system,
                scope="Genesis post-step, prescribed motion, zero gravity, contacts disabled",
                step_count=sim.sim_step_count, discovery_skipped=start,
                worker=stats, diagnostics=reader.diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, default=185)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    if any(importlib.util.find_spec(name) is None for name in ("rclpy", "elesim_interfaces", "genesis")):
        parser.error("requires Genesis, ROS 2 and the EleSim interface overlay with LidarScan")
    import genesis as gs

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, logging_level="warning", seed=0)
    try:
        if args.gpu:
            import torch
            if torch.cuda.device_count() != 1 or gs.device.type != "cuda":
                raise RuntimeError("expected exactly one visible CUDA device")
        with TemporaryDirectory(prefix="elesim-slam-genesis-lidar-") as tmp:
            report = probe(gs, Path(tmp), args.data, args.domain)
        print(json.dumps(dict(report, genesis=version("genesis-world"), gpu=args.gpu),
                         allow_nan=False), flush=True)
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
