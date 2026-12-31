"""Capture a two-camera Genesis demonstration through real Sim → Pilot DDS.

One fixed observer is for inspection only. A JPEG from the native left
optical camera accompanies each body scan. Only these photographs, measured
arm angles, calibration and virtual LiDAR observations go to Pilot. The
standalone evaluation files stay outside Pilot's sensor and map folders.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.laser import LidarSource
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.session import Route, SlamSession
from elesim_protocol import (
    DdsEncodedRgbdPublisher, DdsRuntimeSettings, RgbdFrame, RgbdIntrinsics,
    encoded_frame_from_rgbd,
)
from elesim_sim.config import load_app_config
from elesim_sim.simulation.arm_projection import ArmProjection
from elesim_sim.simulation.lidar_worker import LidarWorker
from elesim_sim.simulation.robot_colors import apply_robot_colors
from elesim_sim.simulation.scene_artifact import add_scene_artifact
from elesim_sim.vision.render_device import check_camera_renderer
from elesim_sim.vision.sim_camera.async_worker import resolve_single_dof_indices
from elesim_sim.vision.sim_camera.mount import Node9EyeInHandCamera, ObserverCamera
from workbench.tests.system.smoke_slam_genesis_lidar import _ARM_LAST, _BODY_STEPS, _TICKS, _waypoint
from workbench.tests.system.smoke_slam_sim_lidar import _LOOPBACK, _PLATE, _quality, _scene, _wait


_HALF = 16
_PERIOD = .2
_JPEG = 75


def _wall_colors(gs, scene, root):
    # Two planar paint layers 0.5 mm in front of the x=2 wall to avoid
    # z-fighting. The ray caster sees the unchanged flat wall, no relief.
    for name, color in (("blue", (.06, .31, .68, 1.)), ("gold", (.98, .65, .06, 1.))):
        lines = []
        v = 1
        for row in range(6):
            for col in range(12):
                accent = (col, row) in {(2, 2), (3, 3), (6, 2), (8, 4), (9, 1)}
                if (col + row) % 2 or accent != (name == "gold"):
                    continue
                y, z = -1.2 + col * .2, .02 + row * .2
                for dy, dz in ((0, 0), (0, .19), (.19, .19), (.19, 0)):
                    lines.append(f"v 1.9995 {y + dy:.3f} {z + dz:.3f}")
                lines.extend((f"f {v} {v+1} {v+2}", f"f {v} {v+2} {v+3}"))
                v += 4
        path = root / f"{name}.obj"
        path.write_text("\n".join(lines) + "\n")
        scene.add_entity(gs.morphs.Mesh(
            file=str(path), fixed=True, file_meshes_are_zup=True, align=False, collision=False,
            decimate=False, convexify=False, watertighten=None),
            surface=gs.surfaces.Rough(color=color))


def _appearance(data, model):
    """Use the same scoped Sim configuration as the production renderer."""
    config = data.parent / "config/sim/config.yaml"
    palette = load_app_config(str(config), mode="remote").urdf_export_config.part_color_rgba_by_name
    urdf = Path(model)
    meshes = {m.attrib["filename"] for m in ET.parse(urdf).findall("link/visual/geometry/mesh")}
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return dict(urdf=urdf.name, urdf_sha256=digest(urdf),
                visual_meshes={f: digest(urdf.parent / f) for f in sorted(meshes)},
                config_sha256=digest(config), palette=palette)


def _build(gs, spec, hand_eye, root, palette):
    from elesim_sim.runtime import SimScene

    scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(
        dt=spec.dt, substeps=spec.substeps, gravity=spec.gravity),
        vis_options=gs.options.VisOptions(shadow=False, ambient_light=(.39, .39, .39)),
        rigid_options=gs.options.RigidOptions(enable_collision=False, enable_self_collision=False,
                                              enable_joint_limit=False))
    scene.add_entity(gs.morphs.Plane())
    add_scene_artifact(scene, gs, spec.scene_manifest, collision=False,
                       expected_revision=spec.scene_revision)
    _wall_colors(gs, scene, root)
    box = scene.add_entity(gs.morphs.Mesh(
        file=spec.mock_assets[0], pos=(.78, 0., .275), fixed=True, collision=False,
        file_meshes_are_zup=True, align=False), surface=gs.surfaces.Rough(color=(.95, .47, .05, 1.)))
    robot = scene.add_entity(gs.morphs.URDF(
        file=spec.urdf_path, fixed=False, pos=spec.robot_pos, merge_fixed_links=False,
        prioritize_urdf_material=True))
    apply_robot_colors(robot, palette)
    eye = Node9EyeInHandCamera.create(scene, res=(480, 270), fov_deg=60.)
    observer = ObserverCamera.create(scene, res=(640, 360), fov_deg=42.,
                                     pos=(.9, -1.15, .81), lookat=(.35, 0., .305))
    scene.build()
    renderer = check_camera_renderer(scene.visualizer.rasterizer._renderer,
                                     use_gpu=gs.device.type == "cuda", label="mapping-capture")
    eye.bind(robot, hand_eye_path=str(hand_eye), parent_link="node9")
    sim = SimScene(scene=scene, go2_entity=robot, camera_render_epoch=1,
                   camera_joint_names=spec.robot_joint_names, update_visualizer_on_step=False)
    position, quat = sim._camera_vectors(box.get_pos(), box.get_quat())
    sim._render_mock_snapshot = dict(
        asset_id="demo_box", position=position.tolist(),
        euler_deg=Rotation.from_quat(np.roll(quat, -1)).as_euler("xyz", degrees=True).tolist())
    indices = list(resolve_single_dof_indices(robot, spec.robot_joint_names))

    def advance(i):
        for tick in range(1, _TICKS + 1):
            phase = max(0., i - 1 + tick / _TICKS) / _HALF
            # Preserve the smoke's end poses, with more samples in each phase.
            index = min(phase, 1.) * _ARM_LAST + max(0., phase - 1.) * _BODY_STEPS
            pos, wxyz, joints = _waypoint(spec, index)
            robot.set_pos(pos)
            robot.set_quat(wxyz)
            robot.set_dofs_position(joints, dofs_idx_local=indices)
            robot.zero_all_dofs_velocity()
            sim.step()

    advance(0)
    sim._capture_lidar_pose(sim.sim_time_s(spec.dt), moving_target=False)
    for view in (observer, eye):
        view.capture(depth_enabled=False, force_render=True)
    return (sim, advance, observer, eye), renderer


def _arm(names):
    bend = ["j_wedge_node0", *(f"j_node{i}_node{i+1}" for i in range(9))]
    return ArmProjection(names.index("j_plate_housing"), names.index("j_housing_wedge"),
                         tuple(names.index(name) for name in bend), 5)


def _pose(sample, eye, sim):
    body = np.eye(4)
    body[:3, 3] = sample.root_pos
    body[:3, :3] = Rotation.from_quat(np.roll(sample.root_quat_wxyz, -1)).as_matrix()
    raw, = sim._camera_vectors(eye.camera.get_transform())
    camera = raw.reshape(4, 4) @ np.diag([1., -1., -1., 1.])
    return body, camera


def _write(path, bgr):
    if bgr.dtype != np.uint8 or not cv2.imwrite(str(path), bgr):
        raise OSError(f"unable to save camera image: {path}")


def _capture(output, spec, views, worker, publisher, calibration, reader, session):
    sim, advance, observer, eye = views
    arm = _arm(spec.robot_joint_names)
    intr = eye.intrinsics
    optics = RgbdIntrinsics(intr.fx, intr.fy, intr.cx, intr.cy, intr.width, intr.height)
    samples, live, poses = [], [], []
    session.bind(Route(reader.source, reader.boot, "sim", ("lidar",), lambda _: reader))
    session.start("lidar")
    # Let both volatile readers discover the writers before the first pair.
    time.sleep(.5)
    for i in range(2 * _HALF + 1):
        if i:
            time.sleep(_PERIOD)
            advance(i)
        stamp = sim.sim_time_s(spec.dt)
        sample = sim._capture_lidar_pose(stamp, moving_target=False)
        q = arm.angles(sample.robot_joint_positions)
        photo = eye.capture(arm_q=q, ts=sample.capture_time_s, depth_enabled=False, force_render=True)
        body, camera = _pose(sample, eye, sim)
        # Construct the wire frame from the sensor allowlist. In particular
        # do not serialize the renderer's camera pose or an all-zero depth.
        wire = encoded_frame_from_rgbd(
            RgbdFrame(photo.color_bgr, None, 0., optics, seq=photo.seq, ts=photo.ts, arm_q=q),
            source_id=reader.source, source_boot_id=reader.boot,
            calibration_id=calibration, jpeg_quality=_JPEG)
        _wait(session, reader, lambda _: reader.diagnostics["last_image_seq"] == photo.seq,
              publish=lambda: publisher.publish(wire))
        if worker.capture(stamp, lambda: sample) is None:
            raise RuntimeError(f"missed LiDAR deadline: {worker.diagnostics()}")
        # No simulation step between the two images and sensor snapshot.
        outside = observer.capture(ts=sample.capture_time_s, depth_enabled=False, force_render=True)
        state = _wait(session, reader, lambda s: s["frames"] >= i + 1)
        if (state["phase"] != "tracking" or state["dropped"] or state["frames"] != i + 1
                or state["rgb_frames"] != i + 1 or not state["points"] or state["camera_pose"] is None):
            raise AssertionError(f"unmatched capture {i}: {reader.diagnostics}")
        _write(output / "observer" / f"{i:03d}.png", outside.color_bgr)
        _write(output / "wrist" / f"{i:03d}.png", photo.color_bgr)
        samples.append(sample)
        poses.append((body, camera, q, photo.seq))
        live.append(state)
    session.finish()
    final = _wait(session, reader, lambda s: s["phase"] == "ready", timeout=30.)
    if final["frames"] != len(samples) or final["dropped"] or not final["points"]:
        raise AssertionError(f"incomplete map: {reader.diagnostics}")
    (output / "live.json").write_text(json.dumps(live, allow_nan=False) + "\n")
    return samples, poses


def _evaluate(output, wrist, samples, poses):
    directory, = output.glob("slam-*")
    bodies, cameras, q, image_seq = map(np.asarray, zip(*poses, strict=True))
    meta, frames = read_recording(directory / "sensors")
    if (set(meta["channels"]) != {"bgr", "lidar"} or meta["calibration"] != wrist.digest
            or meta["count"] != len(samples)):
        raise AssertionError(meta)
    counts, seq = [], []
    for i, (frame, sample) in enumerate(zip(frames, samples, strict=True)):
        if (frame.seq != i or frame.image_seq != image_seq[i] or frame.depth_m is not None
                or frame.image_stamp != frame.stamp or frame.capture_clock.raw_s != sample.capture_time_s
                or frame.bgr.shape != (270, 480, 3)):
            raise AssertionError(f"invalid recorded pair at frame {i}")
        if not i:
            K = frame.K
        np.testing.assert_array_equal(frame.K, K)
        np.testing.assert_array_equal(frame.q, q[i])
        counts.append(len(frame.lidar))
        seq.append(frame.seq)
    mounts = np.stack([wrist(row) for row in q])
    expected = bodies @ mounts
    delta = expected[:, :3, 3] - cameras[:, :3, 3]
    rotations = Rotation.from_matrix(expected[:, :3, :3]).inv() * Rotation.from_matrix(cameras[:, :3, :3])
    with np.load(directory / "map/estimate.npz", allow_pickle=False) as result:
        np.testing.assert_array_equal(result["seq"], seq)
        np.testing.assert_allclose(result["cameras"], result["bodies"] @ mounts, rtol=0., atol=1e-9)
        quality = _quality(result["bodies"], samples)
    truth = dict(session=directory.name, body=bodies.tolist(), camera=cameras.tolist(), q=q.tolist(),
                 counts=counts, seq=seq, image_seq=image_seq.tolist(), K=K.tolist(),
                 t=[round(s.sim_time_s - samples[0].sim_time_s, 6) for s in samples],
                 arm_last=_HALF, jpeg_quality=_JPEG, quality=quality,
                 fk_max_m=float(np.linalg.norm(delta, axis=1).max()),
                 fk_max_deg=float(np.rad2deg(rotations.magnitude().max())),
                 scope="Evaluation only. World from body and left optical camera, no fit. "
                       "Prescribed zero-gravity motion. t is simulated time, DDS uses wall capture time.")
    (output / "truth.json").write_text(json.dumps(truth, allow_nan=False, indent=2) + "\n")
    if not (truth["fk_max_m"] < .0002 and truth["fk_max_deg"] < .02):
        raise AssertionError(f"attached optical pose disagrees with FK: "
                             f"{truth['fk_max_m']} m, {truth['fk_max_deg']} deg")
    return {k: truth[k] for k in ("session", "quality", "fk_max_m", "fk_max_deg")}


def capture(gs, root, output, data, domain):
    system = "gsphoto_" + uuid4().hex[:12]
    source, boot = "sim_" + system, uuid4().hex
    topic = f"/{system}/sim/rgbd"
    vendor = root / "cyclonedds.xml"
    vendor.write_text(_LOOPBACK)
    settings = DdsRuntimeSettings(system_id=system, domain_id=domain, vendor_config=str(vendor))
    hand_eye = data / "calibration/cameras/zed_mini.hand_eye.json"
    calibration = hashlib.sha256(hand_eye.read_bytes()).hexdigest()
    wrist = Wrist(data / "models/arm/default.json", hand_eye, _PLATE)
    spec = replace(_scene(root, data.resolve()), dt=_PERIOD / _TICKS, gravity=(0., 0., 0.))
    appearance = _appearance(data, spec.urdf_path)
    views, renderer = _build(gs, spec, hand_eye, root, appearance["palette"])
    (output / "model.json").write_text(json.dumps(appearance, indent=2) + "\n")
    reader = LidarSource(topic, settings, source, boot, wrist_digest=wrist.digest, role="sim")
    with (closing(LidarWorker(hz=10., settings=settings, endpoint_id=source, boot_id=boot)) as worker,
          closing(DdsEncodedRgbdPublisher(topic, settings=settings, endpoint_id=source,
                                          boot_id=boot)) as publisher,
          closing(SlamSession(output, wrist)) as session):
        worker.configure(spec, views[0].camera_render_epoch, timeout_s=15.)
        samples, poses = _capture(output, spec, views, worker, publisher, calibration, reader, session)
    if worker.diagnostics() != dict(published=len(samples), replaced=0, discarded=0, failures=0):
        raise AssertionError(worker.diagnostics())
    return dict(_evaluate(output, wrist, samples, poses), diagnostics=reader.diagnostics,
                worker=worker.diagnostics(), system=system, domain=domain, renderer=renderer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain", type=int, default=186)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    import genesis as gs

    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("observer", "wrist"):
        (args.output / name).mkdir()
    cv2.setNumThreads(1)
    gs.init(backend=gs.gpu if args.gpu else gs.cpu, logging_level="warning", seed=0)
    try:
        if args.gpu:
            import torch
            if torch.cuda.device_count() != 1 or gs.device.type != "cuda":
                raise RuntimeError("expected exactly one visible CUDA device")
        with TemporaryDirectory(prefix="elesim-slam-capture-") as tmp:
            report = capture(gs, Path(tmp), args.output, args.data, args.domain)
        report.update(genesis=version("genesis-world"), gpu=args.gpu)
        (args.output / "capture.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        print(json.dumps(report, allow_nan=False), flush=True)
    finally:
        gs.destroy()


if __name__ == "__main__":
    main()
