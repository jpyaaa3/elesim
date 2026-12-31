"""S08–S10 analytical sensor fixtures. Only the evaluator reads scene labels."""
from __future__ import annotations

from dataclasses import replace
import json

import numpy as np

from elesim_pilot.slam.recording import Observation, write_recording
from elesim_pilot.vision.perception_bridge.hand_eye import camera_world_transform

from .room import Room, pose


CASES = {
    "S08": ("reverse", "blind_turn", "duplicate_room"),
    "S09": ("interruptions", "range_outage", "broken_images"),
    "S10": ("terrain", "rear_scan", "degenerate"),
}
FPS = 15
K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
SHAPE = (240, 320)
BASELINE = .063
LASER = pose((.29, 0., -.05))
PLATE = pose((.315, 0., .087))


class Terrain(Room):
    """Add a box step, a sloping open sheet and colored wall targets."""

    def __init__(self, seed):
        super().__init__(seed)
        step = [[[1.85, .11, -.32], [2.48, .49, -.16]]]
        self.boxes = np.concatenate([self.boxes, step])
        self.tiles.extend(self.tiles[6:12])
        # X-positive enclosure wall. The material repeats in metric Y/Z.
        self.tiles[1][28:96, 4:56] = (15, 40, 245)
        self.tiles[1][28:64, 4:24] = (245, 210, 5)

    @staticmethod
    def ramp(x):
        return -.32 + .24 * (x - 1.75)

    def rays(self, T, local):
        points, depth, faces = super().rays(T, local)
        origin, direction = T[:3, 3], local @ T[:3, :3].T
        denom = direction[:, 2] - .24 * direction[:, 0]
        t = np.divide(self.ramp(origin[0]) - origin[2], denom,
                      out=np.zeros_like(depth), where=np.abs(denom) > 1e-9)
        xyz = origin + direction * t[:, None]
        hit = ((t > 0) & (t < depth) & (xyz[:, 0] >= 1.75) & (xyz[:, 0] <= 2.65)
               & (xyz[:, 1] >= -.36) & (xyz[:, 1] <= -.02))
        points[hit], depth[hit], faces[hit] = xyz[hit], t[hit], 5
        return points, depth, faces

    def targets(self, cameras):
        """Independent 4 cm reference grid. Occlusion uses first ray hits."""
        def grid(a, b, c, d):
            return np.mgrid[a:b:.04, c:d:.04].reshape(2, -1)

        x, y = grid(1.8, 2.61, -.32, -.05)
        patches = {"ramp": np.column_stack((x, y, self.ramp(x)))}
        x, y = grid(1.90, 2.45, .15, .46)
        patches["step"] = np.column_stack((x, y, np.full_like(x, -.16)))
        x, y = grid(2.66, 3.46, .25, 1.38)
        patches["shelf"] = np.column_stack((x, y, np.full_like(x, 1.04)))
        y, z = grid(.05, .33, .20, .58)
        patches["wall_marker"] = np.column_stack((np.full_like(y, 3.5), y, z))
        for name, points in patches.items():
            seen = np.zeros(len(points), bool)
            for T in cameras:
                rays = (points - T[:3, 3]) @ T[:3, :3]
                projected = rays @ K.T
                valid = ((rays[:, 2] > 0) & (projected[:, :2] >= 0).all(axis=1)
                         & (projected[:, :2] < projected[:, 2:] * SHAPE[::-1]).all(axis=1))
                _, distance, _ = self.rays(T, rays)
                seen |= valid & (np.abs(distance - 1) < 1e-7)
            patches[name] = points[seen]
        return patches


def _schedule(name):
    # Half-open windows include every expected 15 Hz tick, even those with
    # no usable Observation. The evaluator, never the tracker, gets labels.
    if name in ("reverse", "blind_turn"):
        events = {"reverse_approach": (50, 56)}
        if name == "blind_turn":
            events.update(unseen_turn=(6, 50), unseen_return=(56, 100),
                          original_heading=(100, 106))
            return 106, events
        return 56, events
    if name == "duplicate_room":
        # An unobserved transfer between identical rooms eight metres apart.
        return 321, {"transfer": (10, 310), "other_room": (310, 321)}
    if name == "interruptions":
        return 33, {"depth_blocked": (3, 6), "lidar_missing": (9, 12),
                    "stale_scan": (15, 18), "right_missing": (21, 24),
                    "rgb_missing": (27, 30)}
    if name in ("range_outage", "broken_images"):
        return 34, {"range_off": (10, 29), "range_back": (29, 34)}
    if name == "degenerate":
        return 17, {"low_texture": (3, 7), "single_plane": (10, 14)}
    if name == "rear_scan":
        return 11, {"disjoint_views": (0, 11)}
    if name == "terrain":
        return 12, {}
    raise ValueError("unknown perturbation")


def _poses(name, i, count):
    q = np.array([-.08, 0., 0., 0.])
    phase = 2 * np.pi * i / (count - 1)
    offset = np.eye(4)
    if name in ("reverse", "blind_turn"):
        x = .04 * min(i, 5, max(0, 55 - i))
        yaw = np.pi * min(1., max(0., (i - 5) / 45), max(0., (100 - i) / 45))
        body = pose((x, 0., 0.), (0., 0., yaw))
    elif name == "duplicate_room":
        j = i if i < 10 else i - 300
        x = .18 * np.sin(np.pi * j / 15) ** 2
        body = pose((x, 0., 0.))
        offset = pose((0., 8. * np.clip((i - 9) / 301, 0., 1.), 0.))
    else:
        q[1] = .06 * np.sin(phase)
        body = pose((.008 * i, .025 * np.sin(phase), 0.), (0., 0., .02 * np.sin(phase)))
        if name in ("range_outage", "broken_images"):
            # Retain forward motion and independent arm motion, with slower
            # translation during the outage to keep old landmarks in view.
            body = pose((.012 * min(i, 9) + .003 * max(i-9, 0), 0., 0.))
            q[1] = .024 * np.sin(phase)
            q[0] += .012 * np.sin(phase)
        if name == "interruptions":
            q[0] += .012 * np.sin(phase)
            q[2:] = [.008 * np.sin(phase), -.006 * np.sin(2 * phase)]
        if name == "degenerate":
            body = np.eye(4)
    return body, q, offset


def _perturb(frame, event):
    if event == "range_off":
        # Intact, timestamped images, with each ranging method unusable.
        return replace(frame, depth_m=np.zeros_like(frame.depth_m),
                       right_bgr=np.zeros_like(frame.bgr), lidar=frame.lidar[:30])
    if event == "depth_blocked":
        return replace(frame, depth_m=None)
    if event == "lidar_missing":
        return replace(frame, lidar=None)
    if event == "stale_scan":
        return replace(frame, lidar_stamp=frame.stamp - .2)
    if event == "right_missing":
        return replace(frame, right_bgr=None, right_K=None)
    if event == "low_texture":
        return replace(frame, bgr=np.full_like(frame.bgr, 127),
                       right_bgr=np.full_like(frame.right_bgr, 127))
    if event == "single_plane":
        # Keep only measured returns from the floor, not a fabricated scan.
        return replace(frame, lidar=frame.lidar[np.isclose(frame.lidar[:, 2], -.27)])
    if event == "disjoint_views":
        return replace(frame, lidar=frame.lidar[frame.lidar[:, 0] < 0])
    return frame


def generate(root, wrist, name, seed):
    root.mkdir(parents=True, exist_ok=False)
    evaluation = root / "evaluation"
    evaluation.mkdir()
    count, events = _schedule(name)
    scene = Terrain(seed) if name == "terrain" else Room(seed)
    bodies, cameras, skipped, overlap = [], [], [], []

    def observations():
        for i in range(count):
            body, q, offset = _poses(name, i, count)
            camera = camera_world_transform(dict(wrist.arm.context, base_world_T=body @ PLATE),
                                            q, wrist.arm.mount, parent_frame=wrist.arm.parent_frame)
            bodies.append(offset @ body)
            cameras.append(offset @ camera)
            event = next((k for k, (start, end) in events.items() if start <= i < end), None)
            if event in ("unseen_turn", "unseen_return", "transfer", "rgb_missing"):
                skipped.append(i)
                continue
            bgr, depth = scene.camera(camera, K, SHAPE)
            right, _ = scene.camera(camera @ pose((BASELINE, 0., 0.)), K, SHAPE)
            lidar = scene.lidar(body @ LASER)
            sample = _perturb(Observation(i, 1. + i / FPS, q, bgr, K, depth, right, lidar,
                                          right_K=K), event)
            if name == "broken_images" and 15 <= i < 24:
                sample = replace(sample, bgr=np.full_like(bgr, 127))
            if name == "rear_scan":
                # Stronger than a field-of-view test: every return must be
                # behind the left optical centre, even while the wrist rolls.
                T = np.linalg.inv(camera) @ body @ LASER
                z = sample.lidar @ T[2, :3] + T[2, 3]
                overlap.append(int(np.count_nonzero(z > 0)))
            yield sample

    meta = write_recording(root / "sensors", observations(), source="synthetic-room",
                           boot=f"trial-{seed}", calibration=wrist.digest, baseline_m=BASELINE,
                           T_BL=LASER)
    patches = scene.targets(cameras) if name == "terrain" else {}
    np.savez(evaluation / "truth.npz", bodies=bodies, cameras=cameras, **patches)
    labels = dict(name=name, seed=seed, fps=FPS, expected=count, events=events, skipped=skipped,
                  laser_returns_in_front=overlap, sensor_digest=meta["sha256"])
    (evaluation / "schedule.json").write_text(json.dumps(labels, indent=2) + "\n")
