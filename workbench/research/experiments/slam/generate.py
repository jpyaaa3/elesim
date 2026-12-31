"""Produce a sensor directory and a disjoint evaluator-only directory."""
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


_UP_NOISE_SIGMA_G = .003


def _initial_tilt(case, initial_tilt_deg):
    if initial_tilt_deg is None:
        return 0., 0.
    tilt = np.asarray(initial_tilt_deg)
    if (case != "S05" or tilt.shape != (2,) or tilt.dtype.kind not in "iuf"
            or not np.isfinite(tilt).all()):
        raise ValueError("initial tilt requires two finite angles for S05")
    return np.deg2rad(tilt)


def trajectory(case, count, *, initial_tilt_deg=None):
    roll, pitch = _initial_tilt(case, initial_tilt_deg)
    for t in np.linspace(0, 1, count):
        phase = 2 * np.pi * t
        q = np.array([-.08, 0., 0., 0.])
        if case in ("S02", "S03", "S06", "S07"):
            q[1] = .24*np.sin(phase)
        if case in ("S03", "S06", "S07"):
            q[0] += .045*np.sin(phase)
            q[2:] = [.035*np.sin(phase), -.018*np.sin(2*phase)]
        body = np.eye(4)
        if case == "S04":
            body = pose((.48*t, 0., 0.))
        elif case == "S05":
            # Rz(yaw) Ry(pitch) Rx(roll) turns a tilted body around world Z.
            body = pose((0., 0., 0.), (roll, pitch, .53*t))
        elif case in ("S06", "S07"):
            x = .4*t if case == "S06" else .28*(1-np.cos(phase))
            body = pose((x, .19*np.sin(phase), .012*np.sin(4*phase)),
                        (.015*np.sin(4*phase), .01*np.sin(3*phase), .24*np.sin(phase)))
        yield body, q


def generate(root, data, case, count, seed, noise, *, initial_tilt_deg=None, imu=False):
    if not 3 <= count <= 5000:
        raise ValueError("expected 3..5000 samples")
    _initial_tilt(case, initial_tilt_deg)
    if type(imu) is not bool:
        raise ValueError("expected an IMU flag")
    root.mkdir(parents=True, exist_ok=False)
    truth = root / "evaluation"
    truth.mkdir()
    plate = pose((.315, 0., .087))
    wrist = Wrist(data / 'models/arm/default.json',
                  data / 'calibration/cameras/zed_mini.hand_eye.json', plate)
    K = np.array([[260., 0, 159.5], [0, 260., 119.5], [0, 0, 1.]])
    baseline = .063
    lidar_mount = pose((.29, 0., -.05))
    scene = Room(seed)
    rng = np.random.default_rng(seed)
    # A separate stream keeps depth, encoder and scan noise identical when
    # replaying paired runs with and without the optional gravity observation.
    imu_rng = np.random.default_rng([seed, 0x494D55]) if imu else None
    bodies, cameras = [], []

    def observations():
        for i, (body, q) in enumerate(trajectory(case, count, initial_tilt_deg=initial_tilt_deg)):
            # Use the general chain as the sensor model, not the fast FK path
            # used by the estimator. The sensor log never contains either pose.
            camera = camera_world_transform(
                dict(wrist.arm.context, base_world_T=body @ plate), q, wrist.arm.mount,
                parent_frame=wrist.arm.parent_frame)
            bodies.append(body)
            cameras.append(camera)
            bgr, depth = scene.camera(camera, K, (240, 320))
            right, _ = scene.camera(camera @ pose((baseline, 0., 0.)), K, depth.shape)
            lidar = scene.lidar(body @ lidar_mount)
            measured = q.copy()
            if noise:
                depth += rng.normal(size=depth.shape) * (.0015 + .001*depth**2)
                depth[rng.random(depth.shape) < .08] = 0.
                lidar += rng.normal(0., .008, lidar.shape)
                measured += rng.normal(size=4)*[.0002, .0005, .0003, .0003]
            up = None
            if imu_rng is not None:
                # Idealized, already gated specific force in g. Ignore dynamic
                # acceleration and vibration; this is not raw IMU validation.
                force = body[2, :3] + imu_rng.normal(0., _UP_NOISE_SIGMA_G, 3)
                up = force / np.linalg.norm(force)
            yield Observation(i, 1+i/15, measured, bgr, K, depth, right, lidar,
                              right_K=K, up_body=up)

    meta = write_recording(root / "sensors", observations(), source="synthetic-room",
                           boot=root.name, calibration=wrist.digest, baseline_m=baseline,
                           T_BL=lidar_mount)
    np.savez(truth / "truth.npz", bodies=bodies, cameras=cameras, boxes=scene.boxes,
             K=K, image_shape=(240, 320))
    params = dict(case=case, count=count, seed=seed, noise=noise, sensors=meta["sha256"])
    if initial_tilt_deg is not None:
        params["initial_tilt_deg"] = list(map(float, initial_tilt_deg))
    if imu:
        params.update(imu=True, imu_model="normalized quasi-static specific force in body axes",
                      imu_noise_sigma_g=_UP_NOISE_SIGMA_G, dynamic_acceleration=False)
    (truth / "parameters.json").write_text(json.dumps(params, indent=2) + "\n")
    return params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--case", default="S02", choices=[f"S{i:02d}" for i in range(1, 8)])
    parser.add_argument("--count", type=int, default=21)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--initial-tilt-deg", nargs=2, type=float, metavar=("ROLL", "PITCH"),
                        help="S05 only: tilt the body before rotating about world Z")
    parser.add_argument("--imu", action="store_true",
                        help="include noisy body-frame up directions, without dynamic acceleration")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(generate(args.output, args.data, args.case, args.count, args.seed, args.noise,
                   initial_tilt_deg=args.initial_tilt_deg, imu=args.imu))
