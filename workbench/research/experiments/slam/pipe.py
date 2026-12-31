"""Stationary Go2 inspecting a capped rectangular duct with its ZED Mini.

Development geometry only. Lens centres follow the arm model. The fixture
does not simulate link contacts, self-occlusion, multipath or SDK depth loss.
Run with python3 -m workbench.research.experiments.slam.pipe OUTPUT.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.vision.perception_bridge.hand_eye import camera_world_transform

from .room import Room, pose


_MOUTH, _END = .82, 2.12
_SIDE, _FLOOR, _ROOF = .17, .08, .32
_SHAPE = (240, 320)
_K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
_BASELINE = .063
_HZ = 4
_MIN_DEPTH = .12
_FACES = ("floor", "ceiling", "negative_y", "positive_y", "cap")


def arm_q_at(t, *, straight=False):
    """Analytical FK input only. All phases have zero endpoint speed and acceleration."""
    if not 0. <= t <= 5.:
        raise ValueError("expected a time in [0,5] seconds")
    u = t/5 if straight else (t/2 if t <= 2. else (t-2.)/3)
    s = u**3 * (10 + u*(-15 + 6*u))
    if straight:
        return np.array([-.13*(1-s), 0., 0., 0.])
    if t <= 2.:
        # A small upward arc while advancing the 130 mm slide.
        arch = np.sin(np.pi*s)
        return np.array([-.13*(1-s), 0., -.009*arch, .006*arch])
    # Inspect the sides and return to neutral bend, still inside the duct.
    bend = np.sin(4*np.pi*s)
    return np.array([0., .28*np.sin(2*np.pi*s), -.013*bend, .034*bend])


def trajectory(*, straight=False):
    for i in range(5*_HZ + 1):
        yield arm_q_at(i/_HZ, straight=straight)


def _duct(seed):
    room = Room(seed)
    x, end, y, z, top = _MOUTH, _END, _SIDE, _FLOOR, _ROOF
    t = .04
    plates = np.array([
        [[x, -y-t, z-t], [end, y+t, z]],
        [[x, -y-t, top], [end, y+t, top+t]],
        [[x, -y-t, z], [end, -y, top]],
        [[x, y, z], [end, y+t, top]],
        [[end, -y-t, z-t], [end+t, y+t, top+t]],
        [[1.10, -.14, -.32], [1.85, .14, z-t]],  # support on the room floor
        # A wall with a through-hole, flush to the four metal inlet edges.
        [[x, -2., -.32], [x+t, -y-t, 2.35]],
        [[x, y+t, -.32], [x+t, 2.6, 2.35]],
        [[x, -y-t, -.32], [x+t, y+t, z-t]],
        [[x, -y-t, top+t], [x+t, y+t, 2.35]],
    ])
    room.boxes = np.concatenate((room.boxes, plates))
    # Room uses 160 texels per metre in face coordinates. Brushed metal,
    # seams and coloured stripes give corresponding rays real stereo cues.
    rng = np.random.default_rng([seed, 0x50495045])
    for index in range(len(plates)):
        noise = cv2.resize(rng.normal(0., 25., (128, 128)), (512, 512))
        noise += rng.normal(0., 14., noise.shape)
        tile = np.clip(noise[..., None] + [139, 128, 117], 0, 255).astype(np.uint8)
        tile[:, ::48] //= 2
        if index >= 6:
            tile = np.clip(.25*noise[..., None] + [174, 193, 204], 0, 255).astype(np.uint8)
        elif index in (2, 3):
            tile[27:30] = (20, 164, 225) if index == 2 else (192, 103, 35)
        elif index == 4:
            # Y wraps at zero on the cap. Keep the marking inside one tile.
            cv2.circle(tile, (14, 32), 9, (32, 59, 139), 3)
        room.tiles.extend([tile] * 6)
    return room


def _patches():
    """Interior face centres spaced 1 cm apart, with area in square metres."""
    low = np.array([_MOUTH, -_SIDE, _FLOOR])
    high = np.array([_END, _SIDE, _ROOF])
    for axis, coordinate in ((2, _FLOOR), (2, _ROOF), (1, -_SIDE), (1, _SIDE), (0, _END)):
        axes = []
        area = 1.
        for i, length in enumerate(high - low):
            if i == axis:
                axes.append([coordinate])
            else:
                n = round(length/.01)
                axes.append(low[i] + (np.arange(n) + .5) * length/n)
                area *= length/n
        points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        yield points, np.full(len(points), area)


def _through_mouth(points, origin):
    # For the convex duct a ray from outside must cross the open aperture.
    # This independent visibility calculation never bins the rendered points.
    if origin[0] >= _MOUTH:
        return np.ones(len(points), bool)
    delta = points - origin
    _, y, z = (origin + delta * ((_MOUTH-origin[0])/delta[:, :1])).T
    return (np.abs(y) < _SIDE) & (z > _FLOOR) & (z < _ROOF)


def _reference(lidar, cameras):
    centres, weights = zip(*_patches())
    points, area = np.concatenate(centres), np.concatenate(weights)
    face = np.repeat(np.arange(len(centres)), [len(p) for p in centres])
    local = (points - lidar[:3, 3]) @ lidar[:3, :3]
    pitch = np.arctan2(local[:, 2], np.linalg.norm(local[:, :2], axis=1))
    # Continuous angular envelope of Room.lidar, so gaps between laser beams
    # cannot artificially increase the area credited to the wrist.
    lidar_visible = _through_mouth(points, lidar[:3, 3]) & (pitch >= -.62) & (pitch <= .8)
    views = []
    h, w = _SHAPE
    for camera in cameras:
        origin = camera[:3, 3]
        u, v, z = ((points-origin) @ camera[:3, :3] @ _K.T).T
        views.append(_through_mouth(points, origin) & (z >= _MIN_DEPTH)
                     & (u >= -.5*z) & (u < (w-.5)*z) & (v >= -.5*z) & (v < (h-.5)*z))
    wrist_visible = np.any(views, axis=0)
    return dict(points=points, face=face, area_m2=area, lidar_visible=lidar_visible,
                wrist_visible=wrist_visible, wrist_only=wrist_visible & ~lidar_visible,
                wrist_by_frame=np.asarray(views))


def generate(root: Path, data=Path("payload/data"), seed=17, *, straight=False):
    root.mkdir(parents=True, exist_ok=False)
    evaluation = root / "evaluation"
    evaluation.mkdir()
    scene = _duct(seed)
    plate = pose((.315, 0., .087))
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", plate)
    # Nominal radar_joint on the bundled Go2 URDF. A real sensor requires
    # independent frame, clock and mount calibration.
    lidar = pose((.28945, 0., -.046825), (0., 2.8782, 0.))
    scan = scene.lidar(lidar)
    cameras = []

    def observations():
        for i, q in enumerate(trajectory(straight=straight)):
            camera = camera_world_transform(
                dict(wrist.arm.context, base_world_T=plate), q, wrist.arm.mount,
                parent_frame=wrist.arm.parent_frame)
            cameras.append(camera)
            left, depth = scene.camera(camera, _K, _SHAPE)
            right, _ = scene.camera(camera @ pose((_BASELINE, 0., 0.)), _K, _SHAPE)
            depth[depth < _MIN_DEPTH] = 0.
            stamp = 1 + i/_HZ
            yield Observation(i, stamp, q, left, _K, depth, right, scan,
                              lidar_stamp=stamp, right_K=_K)

    metadata = write_recording(root / "sensors", observations(), source="synthetic-duct",
                               boot=root.name, calibration=wrist.digest, baseline_m=_BASELINE,
                               T_BL=lidar)
    bodies = np.repeat(np.eye(4)[None], len(cameras), axis=0)
    np.savez(evaluation / "truth.npz", bodies=bodies, cameras=cameras, boxes=scene.boxes,
             K=_K, image_shape=_SHAPE)
    reference = _reference(lidar, cameras)
    np.savez(evaluation / "inspection.npz", **reference)
    params = dict(
        case="pipe", count=len(cameras), seed=seed, sensors=metadata["sha256"], sample_hz=_HZ,
        trajectory=("5 s straight extension, quintic time, neutral roll and bend" if straight
                    else "2 s arched insertion and 3 s wrist survey, quintic time in both phases"),
        duct_bounds_m=[[_MOUTH, -_SIDE, _FLOOR], [_END, _SIDE, _ROOF]], faces=_FACES,
        profile="static Go2, nominal radar_joint, simultaneous ideal sensors, no robot occlusion",
        lidar="360 degree spherical, 180 azimuths, 32 elevations [-0.62, 0.80] rad, no motion",
        reference="continuous line of sight and FOV at 1 cm interior cells, left optical depth >= 0.12 m",
        area_m2={k: float(reference["area_m2"][reference[k]].sum())
                 for k in ("lidar_visible", "wrist_visible", "wrist_only")},
    )
    (evaluation / "parameters.json").write_text(json.dumps(params, indent=2) + "\n")
    return params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--straight", action="store_true",
                        help="use a five-second straight extension with neutral angular axes")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(generate(args.output, args.data, args.seed, straight=args.straight)))
