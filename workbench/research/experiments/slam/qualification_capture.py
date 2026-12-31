"""Generate disjoint sensor-only recordings and evaluator-only labels."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.vision.perception_bridge.hand_eye import camera_world_transform

from .perturb_rooms import BASELINE, FPS, K, LASER, PLATE, SHAPE
from .qualification_rooms import fixture
from .room import pose


def _views(path, scene, training):
    # Three independent optical poses in the initial working volume. No
    # estimator sees their images or uses these viewpoints for view selection.
    poses, colors, depths = [], [], []
    for x, y, z, yaw in ((.055, -.035, .025, .096), (-.068, .05, .032, -.113),
                          (.032, .071, -.045, .038)):
        camera = training[0] @ pose((x, y, z), (0., yaw, 0.))
        if np.any(np.max(np.abs(training-camera), axis=(1,2)) < 1e-5):
            raise ValueError("held-out view duplicates a sensor frame")
        bgr, depth = scene.camera(camera, K, SHAPE)
        if depth.min() < .05:
            raise ValueError("reference camera too close to an obstacle")
        poses.append(camera)
        colors.append(bgr)
        depths.append(depth)
    np.savez_compressed(path, K=K, cameras=poses, bgr=colors, depth_m=depths)
    return sha256(path.read_bytes()).hexdigest()


def _outage(frame):
    # Head-to-head sensor interruption. The left image remains available.
    if 10 <= frame.seq < 26:
        return replace(frame, depth_m=None, right_bgr=None, right_K=None, lidar=None)
    if frame.seq == 4:
        return replace(frame, lidar_stamp=frame.stamp-.20)
    if frame.seq == 31:
        return replace(frame, right_bgr=None, right_K=None)
    if frame.seq == 36:
        return replace(frame, depth_m=None)
    return frame


def _only(frame, mode):
    if mode == "lidar":
        return replace(frame, depth_m=None, right_bgr=None, right_K=None)
    if mode == "stereo":
        return replace(frame, depth_m=None, lidar=None, lidar_stamp=None)
    if mode != "rgbd":
        raise ValueError("unknown recording projection")
    return replace(frame, right_bgr=None, right_K=None, lidar=None, lidar_stamp=None)


def capture(root: Path, layout: str, case: str, seed: int, count: int, *, texture=False):
    scene, route = fixture(layout, case, seed)
    if len(route) != count or not np.allclose(route[0][0], np.eye(4), atol=1e-10):
        raise ValueError("invalid trial clock or initial placement")
    data = Path("payload/data")
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", PLATE)
    rng = np.random.default_rng([seed, 0x52414E47])
    imu_rng = np.random.default_rng([seed, 0x494D55])
    root.mkdir(parents=True, exist_ok=False)
    labels = root / "evaluation"
    labels.mkdir()
    bodies, cameras, records = [], [], []
    diagnostics = []
    for seq, (body, q) in enumerate(route):
        camera = camera_world_transform(dict(wrist.arm.context, base_world_T=body @ PLATE),
                                        q, wrist.arm.mount, parent_frame=wrist.arm.parent_frame)
        bodies.append(body)
        cameras.append(camera)
        left, truth_z = scene.camera(camera, K, SHAPE)
        right, _ = scene.camera(camera @ pose((BASELINE, 0., 0.)), K, SHAPE)
        scan = scene.lidar(body @ LASER)
        dz = rng.normal(size=SHAPE) * (.0015 + .001*truth_z**2)
        depth = np.maximum(0., truth_z+dz).astype(np.float32)
        depth[rng.random(SHAPE) < .08] = 0.
        noise = rng.normal(0., .008, scan.shape)
        measured = q + rng.normal(size=4)*[.0002, .0005, .0003, .0003]
        up = body[2,:3] + imu_rng.normal(0., .003, 3)
        frame = Observation(seq, 1+seq/FPS, measured, left, K, depth, right,
                            (scan + noise).astype(np.float32), right_K=K,
                            up_body=up/np.linalg.norm(up))
        records.append(_outage(frame) if case == "S09" else frame)
        diagnostics.append(dict(z_m=np.percentile(truth_z, [5,50,95]).tolist(),
                                z_noise_std_m=float(dz[depth>0].std()),
                                scan_axis_std_m=float(noise.std()),
                                missing_z=float(np.mean(depth == 0))))
    # Persist physically separate allowlists. A LiDAR bake cannot even open
    # the wrist depth channel. Both point caps use exactly the same bytes.
    digests = {}
    for mode in ("lidar", "rgbd", "stereo"):
        meta = write_recording(root/mode, (_only(f, mode) for f in records),
                               source="synthetic-qualification", boot="trial",
                               calibration=wrist.digest, baseline_m=BASELINE if mode=="stereo" else None,
                               T_BL=LASER if mode=="lidar" else None)
        digests[mode] = meta["sha256"]
    np.savez(labels/"truth.npz", bodies=bodies, cameras=cameras, boxes=scene.boxes,
             K=K, image_shape=SHAPE)
    metadata = dict(layout=layout, case=case, count=count, fps=FPS, seed=seed, sensors=digests,
                    diagnostics=diagnostics, truth_sha256=sha256((labels/"truth.npz").read_bytes()).hexdigest())
    if texture:
        metadata["views_sha256"] = _views(labels/"views.npz", scene, np.stack(cameras))
    (labels/"parameters.json").write_text(json.dumps(metadata, allow_nan=False, indent=2)+"\n")
