"""Offline, fixed-body scan comparison in the analytic room.

Run python3 -m workbench.research.experiments.slam.scan_policy OUTPUT --mode rgbd.
--manual accepts a sensor recording of a supplied manual trial. Only its measured
joint trajectory is replayed. Without one, a scripted proxy is labelled separately.
There are no simulator, actuator, deployment or live sensor interfaces here.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from elesim_pilot.robot.arm.approach import JointApproach
from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
from elesim_pilot.slam.geometry import Wrist, inverse
from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from elesim_pilot.slam.replay import select
from elesim_pilot.slam.tracker import Tracker
from elesim_pilot.vision.perception_bridge.hand_eye import camera_world_transform
from workbench.research.analysis.slam_vent_clearance import (
    _bounds, _external, _geometry, _separation, _speeds,
)

from .room import Room, pose


# Mapper Home bends are -170/+170 degrees total over five joints each.
HOME = np.array([-.12, 0., -np.deg2rad(34.), np.deg2rad(34.)])
HZ = 4
RATES = JointApproach.rates.copy()
SETTLE = 1
BASELINE = .063
K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
LIDAR = pose((.29, 0., -.05))
SHAPE = (240, 320)
# The fixture guarantees this empty physical work volume independently of
# sensor coverage. A violated fixture invalidates the whole run, never a view.
WORKSPACE = np.array([[-.5, -.5, -.2], [1., .5, 1.]])


def _ticks(start, end, scale=1.):
    # Peak derivative of the unit quintic is 1.875.
    return int(np.ceil(1.875 * HZ * np.max(np.abs(end-start) / (scale*RATES))))


def _leg(start, end, scale=1.):
    n = _ticks(start, end, scale)
    if not n:
        return []
    u = np.arange(1, n+1) / n
    path = [start + f*(end-start) for f in u**3 * (10 - 15*u + 6*u**2)]
    path[-1] = end
    return path + [end] * SETTLE


class Safety:
    """Only nominal CAD, joint bounds and the declared empty workspace enter here."""

    def __init__(self, data):
        self.model = ArmSelfCollision(data / 'models/planning/zed-mini', cover_claw_travel=True)
        self.plate, self.vertices, self.bundle = _geometry(data, self.model)
        self.wrist = Wrist(data / 'models/arm/default.json',
                           data / 'calibration/cameras/zed_mini.hand_eye.json', self.plate)
        if self.wrist.arm.model_digest != self.model.source_hashes['arm_model.json']:
            raise ValueError("arm calibration and planning model disagree")
        if self.reject(HOME, HOME):
            raise ValueError("uncertified Home")

    def reject(self, start, end):
        bounds = self.model.bounds
        q = np.array([start, end])
        if (q.shape != (2, 4) or not np.isfinite(q).all()
                or np.any(q < bounds[:, 0]) or np.any(q > bounds[:, 1])):
            return "joint_limit"
        if not self.model.certify_segment(start, end)["accepted"]:
            return "arm_self_collision_or_unresolved"
        # For every point on the joint segment the nearer endpoint is <= 1/2
        # a segment away. Bound possible gap loss over that unsampled travel.
        delta = abs(end-start)
        travel = .5 * _speeds(self.model, self.vertices, delta)
        relative = .5 * _speeds(self.model, self.vertices, delta, relative_to="camera")
        for sample in q:
            links = self.model.link_poses(sample)
            box = _bounds(self.vertices, links, self.plate)
            gap = np.minimum(box[:, 0] - WORKSPACE[0], WORKSPACE[1] - box[:, 1])
            if np.any(gap.min(axis=1) <= travel + .015):
                return "outside_clear_workspace"
            # The planning spheres omit the camera. Include its complete visual
            # hull and both claw extremes, as in the vent clearance experiment.
            local = _bounds(self.vertices, links, inverse(links["camera"]))
            if np.any(_separation(local[:-1], local[-1:])[:, 0] <= relative[:-1] + .002):
                return "camera_clearance_unresolved"
        return None


def _manual(directory, count, guard):
    meta, stream = read_recording(directory)
    if (meta["count"] != count or meta["calibration"] != guard.wrist.digest
            or meta["source"].lower().startswith(("synthetic", "sim-genesis-scan"))):
        raise ValueError("manual recording requires matching count/calibration and nonsynthetic source")
    stamps, joints = zip(*((frame.stamp, frame.q) for frame in stream))
    if not np.allclose(np.diff(stamps), 1/HZ, atol=1e-6, rtol=0):
        raise ValueError("manual recording must have the same sample clock")
    path = np.stack(joints)
    if not np.allclose(path[[0, -1]], HOME, atol=1e-9, rtol=0):
        raise ValueError("manual recording must start and end at Home")
    if np.any(abs(np.diff(path, axis=0))*HZ > RATES+1e-9):
        raise ValueError("manual recording exceeds velocity budget")
    # Linear interpolation only between measured samples. The rest of this
    # certified recording is the timed route back to Home at every sample.
    for a, b in zip(path, path[1:]):
        reason = guard.reject(a, b)
        if reason:
            raise ValueError(f"manual path rejected: {reason}")
    return path, dict(source=meta["source"], digest=meta["sha256"],
                      provenance="operator-supplied, human origin unverified")


def _script(policy, count, guard, *, scale=1.):
    offsets = {
        "fixed": [],
        "sweep": [(0., 0., .030, 0.), (0., 0., 0., -.030)],
        "manual_proxy": [(.002, .024, 0., -.020), (.002, .024, .026, -.010)],
    }[policy]
    path = [HOME]
    for goal in [HOME + scale*np.asarray(offset) for offset in offsets] + [HOME]:
        reason = guard.reject(path[-1], goal)
        if reason:
            raise ValueError(f"{policy} path rejected: {reason}")
        path.extend(_leg(path[-1], goal, scale))
    if len(path) > count:
        raise ValueError("script exceeds trial time")
    return np.stack(path + [HOME] * (count-len(path)))


def _visible(points, camera, intrinsics):
    """Project known samples through a coarse nearest-depth buffer."""
    local = (points-camera[:3, 3]) @ camera[:3, :3]
    z = local[:, 2]
    uv = (local @ intrinsics.T)[:, :2] / np.maximum(z[:, None], .1)
    indices = np.flatnonzero((z > .12) & np.all((uv >= 0) & (uv < SHAPE[::-1]), axis=1))
    pixels = uv[indices].astype(int)
    cells = pixels // 10
    near = np.full((24, 32), np.inf)
    np.minimum.at(near, tuple(cells.T[::-1]), z[indices])
    keep = z[indices] <= near[tuple(cells.T[::-1])] + .06
    return indices[keep], pixels[keep]


class ViewMap:
    """Causal map of measured samples, with a per-cell best RGB support flag."""

    def __init__(self, wrist, mode, objective="auto", *, lidar_mount=LIDAR, icp_points=6000):
        if objective not in ("auto", "frontier"):
            raise ValueError("unknown view objective")
        self.objective = "texture" if mode == "lidar" and objective == "auto" else "frontier"
        self.tracker = Tracker(wrist, dict(calibration=wrist.digest, T_BL=lidar_mount,
                                           baseline_m=BASELINE), mode, icp_points=icp_points)
        self.points = {}
        self.colored = set()

    def observe(self, frame):
        tracker = self.tracker
        body = tracker.push(select(frame, tracker.mode))
        if body is None:
            return
        xyz, _ = tracker.rays(tracker.last, body, stride=5)
        camera = body @ tracker.last.mount
        keys = np.floor(xyz/.06 + 1e-7).astype(int)
        for key, point in zip(keys, xyz):
            self.points.setdefault(tuple(key), point.copy())
        if len(self.points) > 50000:
            raise ValueError("development map budget exceeded")
        visible, uv = _visible(xyz, camera, frame.K)
        # Exclude the less reliable border and regions with little local detail.
        gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        detail = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        usable = np.all((uv >= 10) & (uv < np.array(SHAPE[::-1])-10), axis=1)
        usable &= detail[tuple(uv.T[::-1])] >= 24
        self.colored.update(map(tuple, keys[visible[usable]]))

    def proposals(self, current, goals, scale=1.):
        tracker = self.tracker
        body, frame = tracker.poses[-1], tracker.last.frame
        prior = body @ tracker.last.mount
        xyz = np.stack(list(self.points.values()))
        weak = np.array([key not in self.colored for key in self.points])
        previous, _ = _visible(xyz, prior, frame.K)
        for goal in goals:
            view = body @ tracker.wrist(goal)
            visible, uv = _visible(xyz, view, frame.K)
            shared = np.intersect1d(previous, visible, assume_unique=True)
            overlap = len(shared)/max(1, len(previous))
            if overlap < .5 or len(shared) < 20:
                yield goal, None
                continue
            # Unobserved image cells near measured geometry indicate possible
            # growth. Missing returns are never inserted into the map.
            grid = np.zeros((24, 32), np.uint8)
            grid[tuple((uv//10).T[::-1])] = 1
            frontier = float((cv2.dilate(grid, np.ones((9, 9), np.uint8))-grid).mean())
            inside = np.all((uv >= 10) & (uv < np.array(SHAPE[::-1])-10), axis=1)
            texture = float(np.mean(weak[visible] & inside))
            rays = xyz[shared] - prior[:3, 3]
            base = view[:3, 3] - prior[:3, 3]
            parallax = float(np.median(np.linalg.norm(np.cross(rays, base), axis=1)
                                       / np.sum(rays*rays, axis=1)))
            move = _ticks(current, goal, scale)
            back = _ticks(goal, HOME, scale)
            # Approximate displacement during a 5 ms exposure at peak speed.
            # RGB is rendered instantaneously. This is a ranking penalty only.
            arc = abs(goal-current) @ [0., 1., 5., 5.]
            blur = float(.005*frame.K[0, 0] * 1.875*(arc + parallax)*HZ / move)
            candidates = int(np.count_nonzero(weak[visible] & inside))
            if self.objective == "texture":
                # Body-mounted beams do not move with the wrist. Empty image
                # cells between those beams are not an information gain.
                # Rank by absolute new RGB opportunities after overlap gating.
                value = candidates * (1 + parallax) / (1 + blur)
            else:
                value = (frontier + texture + 2*parallax) * overlap / (1 + blur)
            score = value * HZ / (move + SETTLE + back + SETTLE)
            yield goal, dict(score=score, frontier=frontier, texture_deficit=texture,
                             uncolored_cells=candidates, objective=self.objective,
                             overlap=overlap, parallax_rad_approx=parallax, blur_px_approx=blur,
                             travel_ticks=move, return_ticks=back)


def _views(scale=1.):
    for size in (.024*scale, .048*scale):
        for tilt in (-1, 1):
            for roll in (-size, 0., size):
                yield HOME + [0., roll, size if tilt > 0 else 0., -size if tilt < 0 else 0.]


class Active:
    def __init__(self, guard, mode, objective="auto", *, lidar_mount=LIDAR, icp_points=6000,
                 scale=1.):
        if not 0 < scale <= 1.:
            raise ValueError("invalid scan scale")
        self.scale = scale
        self.guard = guard
        self.map = ViewMap(guard.wrist, mode, objective, lidar_mount=lidar_mount,
                           icp_points=icp_points)
        self.pending = deque()
        self.tried = set()
        self.log = []
        self.done = False

    def next(self, frame, remaining, *, command=None):
        # A loaded arm can sag. Use measured joints for image registration,
        # and keep the rate and return budget continuous in the target space.
        self.map.observe(frame)
        q = frame.q if command is None else np.asarray(command)
        if self.pending:
            return self.pending.popleft()
        if self.done:
            return q
        rejected = Counter()
        choices = []
        if self.map.tracker.state != "tracking" or not self.map.points:
            rejected["tracking_unavailable"] += 1
        else:
            for goal in _views(self.scale):
                if tuple(goal) in self.tried:
                    continue
                needed = _ticks(q, goal, self.scale) + _ticks(goal, HOME, self.scale)
                if needed + 2*SETTLE > remaining:
                    rejected["time_with_return"] += 1
                    continue
                choices.append(goal)
        ranked = []
        if choices:
            for goal, metrics in self.map.proposals(q, choices, self.scale):
                if metrics is None:
                    rejected["insufficient_overlap"] += 1
                elif metrics["score"] <= 0.:
                    rejected["no_gain"] += 1
                else:
                    ranked.append((goal, metrics))
        event = dict(seq=frame.seq, remaining=remaining, map_cells=len(self.map.points),
                     rejected=rejected)
        self.log.append(event)
        for goal, metrics in sorted(ranked, key=lambda pair: -pair[1]["score"]):
            reason = self.guard.reject(q, goal) or self.guard.reject(goal, HOME)
            if reason:
                rejected[reason] += 1
                continue
            event.update(action="view", goal=goal.tolist(), **metrics)
            self.tried.add(tuple(goal))
            self.pending.extend(_leg(q, goal, self.scale))
            return self.pending.popleft()
        # Stop exploration. Only the already certified, time-reserved return
        # may follow. Never replace a failed certificate with an unchecked leg.
        event.update(action="stop", reason="no_feasible_view" if rejected else "views_exhausted")
        self.done = True
        if self.guard.reject(q, HOME):
            raise ValueError("reserved return failed")
        self.pending.extend(_leg(q, HOME, self.scale))
        if len(self.pending) > remaining:
            raise ValueError("reserved return exceeds budget")
        return self.pending.popleft() if self.pending else q


def _trial(root, scene, guard, policy, count, seed, mode, manual, objective="auto"):
    truth = root / "evaluation"
    truth.mkdir(parents=True, exist_ok=False)
    wrist = guard.wrist
    started = perf_counter()
    active, provenance = None, None
    if policy == "active":
        active = Active(guard, mode, objective)
        path = [HOME]
    elif policy == "manual":
        path, provenance = _manual(manual, count, guard)
    else:
        path = _script(policy, count, guard)
    planning = perf_counter()-started
    cameras = []
    laser = scene.lidar(LIDAR)

    def observations():
        nonlocal planning
        for i in range(count):
            q = path[i]
            camera = camera_world_transform(
                dict(wrist.arm.context, base_world_T=guard.plate), q, wrist.arm.mount,
                parent_frame=wrist.arm.parent_frame)
            cameras.append(camera)
            left, depth = scene.camera(camera, K, SHAPE)
            right, _ = scene.camera(camera @ pose((BASELINE, 0., 0.)), K, SHAPE)
            frame = Observation(i, 1+i/HZ, q, left, K, depth, right, laser, right_K=K)
            yield frame
            if active is not None and i < count-1:
                before = perf_counter()
                path.append(active.next(frame, count-1-i))
                planning += perf_counter()-before

    meta = write_recording(root / "sensors", observations(), source="synthetic-room",
                           boot=root.name, calibration=wrist.digest, baseline_m=BASELINE,
                           T_BL=LIDAR)
    steps = abs(np.diff(path, axis=0))
    if (not np.allclose(path[-1], HOME, atol=1e-9, rtol=0)
            or np.any(steps*HZ > RATES+1e-9)):
        raise ValueError("invalid final pose or rate budget")
    np.savez(truth / "truth.npz", bodies=np.repeat(np.eye(4)[None], count, axis=0),
             cameras=cameras, boxes=scene.boxes, K=K, image_shape=SHAPE)
    params = dict(case="S02", count=count, seed=seed, noise=False, sensors=meta["sha256"])
    (truth / "parameters.json").write_text(json.dumps(params, indent=2) + "\n")
    report = dict(policy=policy, mode=mode, seed=seed, hz=HZ, count=count, duration_s=(count-1)/HZ,
                  home_m_rad=HOME.tolist(), rates_m_rad_s=RATES.tolist(), settle_ticks=SETTLE,
                  arm_travel_m_rad=steps.sum(axis=0).tolist(), bundle=guard.bundle,
                  clear_workspace_m=WORKSPACE.tolist(), planning_s=planning,
                  decision_log=active.log if active else [],
                  objective=active.map.objective if active else None,
                  manual_status="scripted_proxy_only" if manual is None else "supplied",
                  manual_recording=provenance, sensor_digest=meta["sha256"],
                  assumptions=["static body, exact q and repeated stationary LiDAR",
                               "analytic room without robot occlusion, dynamics or base collision",
                               "nominal arm, full claw stroke, predefined empty workspace",
                               "offline decision time measured separately from the capture clock"])
    (root / "policy.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def generate(root, data=Path("payload/data"), *, count=31, seed=17, mode="rgbd",
             manual=None, objective="auto"):
    if type(count) is not int or not 22 <= count <= 240:
        raise ValueError("expected 22..240 frames")
    if mode not in ("rgbd", "stereo", "lidar"):
        raise ValueError("unknown measurement mode")
    scene = Room(seed)
    if not np.all(_external(WORKSPACE[None], scene.boxes) > 0):
        raise ValueError("room violates the clear workspace assumption")
    guard = Safety(data)
    root.mkdir(exist_ok=False, parents=True)
    policies = ("fixed", "sweep", "manual" if manual is not None else "manual_proxy", "active")
    return {p: _trial(root/p, scene, guard, p, count, seed, mode, manual, objective) for p in policies}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--count", type=int, default=31)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--mode", choices=("rgbd", "stereo", "lidar"), default="rgbd")
    parser.add_argument("--objective", choices=("auto", "frontier"), default="auto",
                        help="auto prioritizes uncolored LiDAR cells when the body laser is used")
    parser.add_argument("--manual", type=Path, help="recorded sensor directory with 4 Hz measured q")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(generate(args.output, args.data, count=args.count, seed=args.seed,
                              mode=args.mode, manual=args.manual, objective=args.objective),
                     allow_nan=False))
