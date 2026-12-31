"""Incremental local odometry in the initial body frame with verified revisit edges."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cached_property, partial
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .continuity import ImageTracks
from .deskew import compensate, scan_offsets
from .geometry import body_motion, inverse, transform, unproject
from .graph import Edge, optimize_poses_with_loops
from .gravity import direction, leveled_from_initial
from .odometry import (ICP_MAX_POINTS, IcpCloud, InsufficientImageOverlap, icp_motion,
                       rgbd_motion, stereo_depth, validate_icp_points)
from .recording import Observation, valid_returns
from .image_mask import mask_depth
from .subpixel import refine_map_depth
from .visual_recovery import derotated_motion


MAP_STRIDE = 4


@dataclass(frozen=True)
class Sample:
    frame: Observation
    mount: np.ndarray | None
    depth: np.ndarray | None
    cloud: np.ndarray | None
    icp_points: int = ICP_MAX_POINTS

    @cached_property
    def icp(self):
        # A deskew pass uses replace(), so the corrected sample always gets
        # its own snapshot and cannot reuse normals from uncorrected returns.
        return IcpCloud(self.cloud, max_points=self.icp_points)


def _prepare_reference(cloud):
    try:
        _ = cloud.reference
    except (ValueError, np.linalg.LinAlgError):
        # A source need not have enough planar neighborhoods to be a
        # target. Leave it uncached and let ordinary registration decide.
        pass


def _visual_loop(forward, reverse):
    """Fuse two already verified estimates in the same body frame.

    A one-way PnP fit treats the first depth measurement as exact. The
    opposite fit puts the noise on the other view. Retain their midpoint,
    and reduce information when the cycle fails to close tightly.
    """
    other = inverse(reverse)
    relative = Rotation.from_matrix(forward[:3, :3].T @ other[:3, :3])
    fused = np.eye(4)
    fused[:3, :3] = forward[:3, :3] @ Rotation.from_rotvec(.5 * relative.as_rotvec()).as_matrix()
    fused[:3, 3] = .5 * (forward[:3, 3] + other[:3, 3])
    # The 6 mm inlier scale is for weighting visual loops only. It never
    # widens the registration, initial-trajectory or graph acceptance gates.
    closure = np.linalg.norm((forward @ reverse)[:3, 3])
    return fused, .006 / max(.006, closure)


def _within(delta, metres, radians):
    return (np.linalg.norm(delta[:3, 3]) <= metres
            and Rotation.from_matrix(delta[:3, :3]).magnitude() <= radians)


class Tracker:
    """One session per boot/calibration. Retain only a bounded set of raw references."""

    def __init__(self, wrist, metadata, mode, *, max_nodes=5000, loop_gap=15, icp_points=ICP_MAX_POINTS):
        if mode not in ('rgbd', 'stereo', 'lidar', 'fixed'):
            raise ValueError('unknown odometry mode')
        if wrist.digest != metadata["calibration"]:
            raise ValueError("different arm or hand-eye calibration")
        self.wrist = wrist
        self.mode = mode
        self.icp_points = validate_icp_points(icp_points)
        self.sensor_digest = metadata.get("sha256")
        self.local_lidar_edges = []
        self.lidar_refinement = None
        self.G = None if metadata["T_BL"] is None else np.array(metadata["T_BL"])
        self.baseline = metadata["baseline_m"]
        self.max_nodes, self.loop_gap = max_nodes, loop_gap
        self.poses, self.mounts, self.edges = [], [], []
        self.seq, self.stamps, self.timings = [], [], []
        self.failures, self.loops = [], []
        self.accepted_loops = []
        self.recoveries = []
        self._tracks = None
        self._broken = False
        self.gravity = {}
        self.rejected_up = 0
        self.timed_scans = 0
        self.excluded = dict(returns=0, left_pixels=0, right_pixels=0)
        self.last = None
        self.refs = {}
        self._worker = self._pending = self._preparing = None
        self.state = 'initializing'

    def sample(self, frame, *, stereo_map_stride=None):
        F = None if frame.q is None else self.wrist(frame.q)
        if self.mode == 'lidar':
            frame = valid_returns(frame)
            if self.G is None or frame.lidar is None or len(frame.lidar) < 60:
                raise ValueError('missing or insufficient LiDAR')
            if frame.lidar_stamp is not None and abs(frame.lidar_stamp-frame.stamp) > .01:
                raise ValueError("stale LiDAR reference timestamp")
            offsets = frame.point_time_s
            if offsets is not None and (frame.deskewed or offsets.shape != (len(frame.lidar),)
                    or not np.isfinite(offsets).all() or np.max(abs(offsets)) > .20000002):
                raise ValueError("invalid or already compensated LiDAR timing")
            # Keep every valid return and its original relative time. ICP may
            # subsample them, but neither the map nor the recorder uses that cap.
            return Sample(frame, F, None, frame.lidar, self.icp_points)
        if F is None or frame.K is None or frame.bgr is None:
            raise ValueError("missing calibrated wrist observation")
        if self.mode == 'stereo':
            if frame.right_bgr is None or self.baseline is None:
                raise ValueError('missing stereo observation')
            if frame.right_K is not None and not np.allclose(frame.right_K, frame.K):
                raise ValueError('stereo requires a common rectified K')
            pair = (frame.bgr, frame.right_bgr, frame.K, self.baseline)
            masks = {k: getattr(frame, k) for k in ("valid_mask", "right_valid_mask")
                     if getattr(frame, k) is not None}
            depth = (stereo_depth(*pair, **masks) if stereo_map_stride is None
                     else stereo_depth(*pair, pad_search=True, **masks))
        else:
            depth = mask_depth(frame.depth_m, frame.valid_mask)
        if depth is None or np.count_nonzero(depth > 0) < 60:
            raise ValueError('missing or insufficient depth')
        if self.mode == 'stereo' and stereo_map_stride is not None:
            scale = float(np.asarray(frame.K).flat[0]) * self.baseline
            depth = refine_map_depth(frame.bgr, frame.right_bgr, depth, scale, stereo_map_stride, **masks)
        return Sample(frame, F, depth, None)

    def deskew(self, sample, delta, interval, *, interval_stamps=None):
        """Always start with raw returns. Reprojection must not compound corrections."""
        frame = sample.frame
        if self.mode != "lidar" or frame.point_time_s is None:
            return sample
        cloud = compensate(frame.lidar, scan_offsets(frame), body_from_lidar=self.G,
                           previous_from_current=delta, interval_s=interval,
                           interval_stamps=interval_stamps)
        return replace(sample, cloud=cloud)

    def _increment(self, sample, idx):
        previous = self.last
        # Give the initializer comparable scans. A corrected target against
        # a still-rolling source can diverge before the first velocity fit.
        seed = previous
        if (self.mode == "lidar" and sample.frame.point_time_s is not None
                and previous.frame.point_time_s is not None):
            seed = replace(previous, cloud=previous.frame.lidar)
        delta = self._align(seed, sample, np.eye(4))
        if self.mode == "lidar" and (sample.frame.point_time_s is not None or
                (idx == 1 and previous.frame.point_time_s is not None)):
            # First fit supplies the velocity estimate. Refit the first pair
            # together because no motion prior exists for the first scan.
            stamps = (self.stamps[-1], sample.frame.stamp)
            dt = stamps[1] - stamps[0]
            for _ in range(2):
                if not _within(delta, .35, .45):
                    raise ValueError("implausible initial LiDAR motion")
                if idx == 1:
                    previous = self.deskew(previous, delta, dt, interval_stamps=stamps)
                sample = self.deskew(sample, delta, dt, interval_stamps=stamps)
                delta = self._align(previous, sample, delta)
        if not _within(delta, .35, .45):
            raise ValueError("implausible frame motion")
        if idx == 1:
            self.refs[0] = previous
        return sample, delta

    def _align(self, a, b, prior):
        if self.mode == 'fixed':
            return np.eye(4)
        if self.mode == 'lidar':
            delta = icp_motion(a.icp, b.icp, guess=inverse(self.G) @ prior @ self.G)
            return body_motion(delta, self.G, self.G)
        if not np.array_equal(a.frame.K, b.frame.K):
            raise ValueError("changed intrinsics")
        guess = inverse(a.mount) @ prior @ b.mount
        stereo = (dict(old_right_bgr=a.frame.right_bgr, baseline_m=self.baseline)
                  if self.mode == 'stereo' else {})
        if a.frame.valid_mask is not None:
            stereo["old_valid_mask"] = a.frame.valid_mask
        if b.frame.valid_mask is not None:
            stereo["new_valid_mask"] = b.frame.valid_mask
        if self.mode == "stereo" and a.frame.right_valid_mask is not None:
            stereo["old_right_valid_mask"] = a.frame.right_valid_mask
        delta = rgbd_motion(a.frame.bgr, a.depth, b.frame.bgr, a.frame.K, guess=guess, **stereo)
        return body_motion(delta, a.mount, b.mount)

    def _follow(self, frame):
        if self._broken or self.last is None or self.mode == "fixed":
            return
        try:
            if self._tracks is None:
                self._tracks = ImageTracks(self.last, self.G)
            self._tracks.advance(frame)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            # Once a visual link is missing, subsequent matches alone cannot
            # establish that the robot remained in the same copy of a room.
            self._tracks, self._broken = None, True

    def _bidirectional(self, ref, sample, prior, *, recovery=False, align=None):
        if align is None:
            align = self._align
        # Recovery has already collected any outstanding revisit. Never
        # submit recursively from a revisit running on the same executor.
        if recovery and self._worker is not None:
            job = self._worker.submit(align, sample, ref, inverse(prior))
            try:
                delta = align(ref, sample, prior)
            except ValueError:
                # Reject with the same first failure as sequential replay.
                # Do not carry a reverse fit into the next candidate.
                if not job.cancel():
                    try:
                        job.result()
                    except ValueError:
                        pass
                raise
            reverse = job.result()
        else:
            delta = align(ref, sample, prior)
            reverse = align(sample, ref, inverse(prior))
        if not _within(delta @ reverse, .035, .025):
            raise ValueError("inconsistent forward and reverse registration")
        return delta, reverse

    def _recover(self, sample, idx):
        if self._tracks is None or sample.mount is None:
            raise ValueError("capture gap without continuous images, start a new segment")
        if sample.frame.point_time_s is not None:
            raise ValueError("capture gap without a local motion for scan compensation")
        # A retry is local to this sample and its two anchors. Neither the
        # proposed transform nor its matcher can escape to another frame.
        match = partial(self._bidirectional, recovery=True)
        reserved_support = None
        try:
            delta, _ = match(self.last, sample, np.eye(4))
        except InsufficientImageOverlap:
            if self.mode not in ("rgbd", "stereo"):
                raise
            proposal, reserved = self._tracks.split()
            guess = proposal.body_prior(sample.mount)
            if not _within(guess, .35, .45):
                raise ValueError("visual prior outside local registration window")
            proposal.verify(guess, sample.mount)
            baseline = self.baseline if self.mode == "stereo" else None
            match = partial(match, align=partial(derotated_motion, baseline=baseline))
            delta, _ = match(self.last, sample, guess)
            proposal.verify(delta, sample.mount)
            reserved_support = reserved.verify(delta, sample.mount)
        if not _within(delta, .35, .45):
            raise ValueError("recovery outside local registration window")
        if self.mode == "lidar" and not self._overlap(self.last, sample, delta):
            raise ValueError("insufficient surface overlap for LiDAR recovery")
        support = self._tracks.verify(delta, sample.mount)
        if reserved_support is not None:
            support["reserved_support"] = reserved_support
        proposed = self.poses[-1] @ delta
        # Verify the same body pose against a distinct, earlier keyframe.
        # The optical tracks are a veto, never a third measurement.
        candidates = []
        for i, ref in self.refs.items():
            if idx - 1 - i < 2 or _within(inverse(self.poses[i]) @ self.poses[-1], .05, .05):
                continue
            prior = inverse(self.poses[i]) @ proposed
            if _within(prior, .5, .6):
                candidates.append((np.linalg.norm(prior - np.eye(4)), i, prior))
        for _, i, prior in sorted(candidates)[:3]:
            try:
                check, _ = match(self.refs[i], sample, prior)
            except ValueError:
                continue
            if not _within(inverse(prior) @ check, .035, .025):
                continue
            if self.mode == "lidar" and not self._overlap(self.refs[i], sample, check):
                continue
            self.edges.extend((Edge(idx-1, idx, delta, loop=True), Edge(i, idx, check, loop=True)))
            self.loops.extend(((idx-1, idx), (i, idx)))
            self.recoveries.append(dict(seq=sample.frame.seq, previous_seq=self.seq[-1],
                                        keyframe_seq=self.seq[i], gap_s=sample.frame.stamp-self.stamps[-1],
                                        **support))
            return proposed
        raise ValueError("capture gap awaiting a second keyframe constraint")

    def _overlap(self, ref, sample, delta):
        # Opposite body headings can still have almost identical spherical
        # coverage. Require mutual surface support after applying the lever arm.
        relative = inverse(self.G) @ delta @ self.G
        a, b = ref.cloud, sample.cloud
        if len(a) > 6000 or len(b) > 6000:
            rng = np.random.default_rng(0)
            a, b = (c[rng.choice(len(c), min(len(c), 6000), replace=False)] for c in (a, b))
        b = transform(relative, b)
        return all(np.mean(cKDTree(x).query(y, distance_upper_bound=.15)[0] < .15) >= .65
                   for x, y in ((a, b), (b, a)))

    @contextmanager
    def live_tracking(self):
        """Allow one loop or reverse check and one LiDAR plane fit. Replay is synchronous."""
        if self.mode == 'fixed':
            yield
            return
        if self._worker is not None:
            raise RuntimeError("already checking revisits")
        workers = 2 if self.mode == "lidar" else 1
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="slam-match") as worker:
            self._worker = worker
            try:
                yield
                self._collect()
                if self._preparing is not None:
                    self._preparing.result()
            finally:
                # On cancellation or error join the worker before releasing
                # the capture. A result never writes into a new session.
                self._worker = self._pending = self._preparing = None

    def _prefetch(self, sample):
        if self._worker is None or self.mode != 'lidar' or sample.frame.point_time_s is not None:
            return
        if self._preparing is not None:
            if not self._preparing.done():
                return
            self._preparing.result()
        # This scan is the source now, and the target of the next increment.
        # Reading its raw xyz does not require waiting for the local planes.
        try:
            cloud = sample.icp
        except ValueError:
            return
        self._preparing = self._worker.submit(_prepare_reference, cloud)

    def _collect(self, *, wait=True):
        if self._pending is None:
            return
        position, future = self._pending
        if not wait and not future.done():
            return
        self._pending = None
        edge = future.result()
        if edge is not None:
            # Preserve the exact graph order of synchronous replay even if
            # more odometry edges have been appended in the meantime.
            self.edges.insert(position, edge)
            self.loops.append((edge.i, edge.j))

    def _revisit(self, sample, idx):
        candidates = []
        for i, ref in self.refs.items():
            if idx - i < self.loop_gap:
                continue
            prior = inverse(self.poses[i]) @ self.poses[idx]
            if self.mode == "lidar":
                distance = np.linalg.norm(prior[:3, 3])
                if distance <= .45 and prior[2, 2] >= np.cos(.5):
                    # Within one nominal map cell, prefer a longer temporal
                    # baseline to sub-cell differences in the odometry prior.
                    candidates.append((int(distance / .04), i))
                continue
            if not _within(prior, .45, .6):
                continue
            view = inverse(ref.mount) @ prior @ sample.mount
            if _within(view, .5, .5):
                candidates.append((np.linalg.norm(view - np.eye(4)), i))
        if not candidates:
            return
        # Freeze at most two references and their relative priors here.
        # Only the capture thread accesses the mutable graph and ref table.
        checks = tuple((i, self.refs[i], inverse(self.poses[i]) @ self.poses[idx])
                       for _, i in sorted(candidates)[:2])
        if self._worker is not None:
            self._collect()
            self._pending = len(self.edges), self._worker.submit(self._match_revisit, sample, idx, checks)
        else:
            edge = self._match_revisit(sample, idx, checks)
            if edge is not None:
                self.edges.append(edge)
                self.loops.append((edge.i, edge.j))

    def _match_revisit(self, sample, idx, checks):
        for i, ref, prior in checks:
            try:
                delta, reverse = self._bidirectional(ref, sample, prior)
            except ValueError:
                continue
            if self.mode == 'lidar' and not _within(prior, .45, .6) and not self._overlap(ref, sample, delta):
                continue
            if not _within(inverse(prior) @ delta, .24, .17):
                continue
            if self.mode == 'lidar':
                return Edge(i, idx, delta, loop=True)
            fused, weight = _visual_loop(delta, reverse)
            if _within(inverse(prior) @ fused, .24, .17):
                return Edge(i, idx, fused, loop=True, residual_weight=weight)
        return None

    def _level(self, pose, measurement):
        if measurement is None or self.mode == "fixed":
            return pose
        try:
            up = direction(measurement)
            measured = pose[:3, :3] @ up
            if not self.gravity:
                # A late first reference rotates the entire local map exactly
                # once. Relative odometry and camera mounts are unchanged.
                update = leveled_from_initial(measured)
                self.poses = [update @ prior for prior in self.poses]
                pose = update @ pose
            elif measured[2] < np.cos(np.deg2rad(12.)):
                raise ValueError("inconsistent gravity observation")
        except ValueError:
            self.rejected_up += 1
            return pose
        self.gravity[len(self.poses)] = up
        return pose

    def push(self, frame):
        if self.lidar_refinement is not None:
            raise ValueError("LiDAR refinement finalized this track")
        started = perf_counter()
        idx = len(self.poses)
        if idx >= self.max_nodes:
            raise ValueError('pose budget exhausted')
        if idx and (frame.seq <= self.seq[-1] or frame.stamp <= self.stamps[-1]):
            raise ValueError('reordered frame')
        for key, mask in (("returns", frame.lidar_valid), ("left_pixels", frame.valid_mask),
                          ("right_pixels", frame.right_valid_mask)):
            if mask is not None:
                self.excluded[key] += mask.size - np.count_nonzero(mask)
        gap = idx > 0 and frame.stamp - self.stamps[-1] > 1. and self.mode != "fixed"
        # Recovery writes its own pair of loop edges. Commit an earlier
        # revisit first, and never classify a worker fault as a bad scan.
        self._collect(wait=gap)
        if gap:
            self._follow(frame)
        try:
            sample = self.sample(frame)
            self._prefetch(sample)
            pose = np.eye(4)
            if gap:
                pose = self._recover(sample, idx)
            elif idx:
                sample, delta = self._increment(sample, idx)
                pose = self.poses[-1] @ delta
                self.edges.append(Edge(idx-1, idx, delta))
        except ValueError as exc:
            if not gap:
                self._follow(frame)
            self.state = "lost"
            if len(self.failures) < self.max_nodes:
                self.failures.append((frame.seq, str(exc)))
            return None
        self._tracks, self._broken = None, False
        pose = self._level(pose, frame.up_body)
        self.poses.append(pose)
        self.mounts.append(sample.mount)
        self.seq.append(frame.seq)
        self.stamps.append(frame.stamp)
        self.last = sample
        self.timed_scans += self.mode == 'lidar' and frame.point_time_s is not None
        if not gap and self.mode != 'fixed' and idx >= self.loop_gap and idx % 5 == 0:
            self._revisit(sample, idx)
        if idx % 5 == 0:
            if len(self.refs) == 16:
                del self.refs[next(iter(self.refs))]
            self.refs[idx] = sample
        self.timings.append(perf_counter() - started)
        self.state = "tracking"
        return pose.copy()

    def optimized(self):
        self.accepted_loops = []
        self._collect()
        if not self.poses:
            raise ValueError("no tracked observations")
        if not self.loops and not self.gravity and not self.local_lidar_edges:
            return np.stack(self.poses)
        edges = self.edges + self.local_lidar_edges if self.local_lidar_edges else self.edges
        poses, self.accepted_loops = optimize_poses_with_loops(
            np.stack(self.poses), edges, gravity=self.gravity)
        if self.lidar_refinement is not None:
            local = {(e.i, e.j) for e in self.local_lidar_edges}
            self.lidar_refinement["used"] = [p for p in self.accepted_loops if p in local]
            self.accepted_loops = [p for p in self.accepted_loops if p not in local]
        return poses

    def rays(self, sample, pose, *, stride=MAP_STRIDE):
        if self.mode == 'lidar':
            T, points = pose @ self.G, sample.cloud
        else:
            T = pose @ sample.mount
            points = unproject(sample.depth, sample.frame.K, stride=stride)
        return transform(T, points), T[:3, 3].copy()
