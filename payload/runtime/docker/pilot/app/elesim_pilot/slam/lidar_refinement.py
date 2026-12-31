"""Optional offline LiDAR links across a short window of tracked scans.

The original online increments and revisit candidates remain intact. A second
read uses measured rays only, never assuming that the base was stationary.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from .deskew import map_rays
from .geometry import inverse, transform
from .graph import Edge
from .odometry import IcpCloud
from .recording import Observation, read_recording, valid_returns
from .tracker import Sample, _within


_SPANS = (2, 4, 8)


def _snapshot(frame, tracker, poses, i):
    frame = valid_returns(frame)
    points = frame.lidar
    if frame.point_time_s is not None:
        # Deskew in the raw trajectory frame and return to the reference
        # LiDAR pose. The final map is always deskewed again after solving.
        xyz, _ = map_rays(frame, tracker.G, poses, tracker.stamps, i)
        points = transform(inverse(poses[i] @ tracker.G), xyz)
    cloud = IcpCloud(points, max_points=tracker.icp_points)
    # Keep only the bounded ICP cloud. A window of full RGB-D frames could
    # otherwise dominate memory during offline export.
    return Sample(Observation(frame.seq, frame.stamp), None, None, cloud.xyz, tracker.icp_points)


def _constraint(tracker, a, b, prior, i, j, counts):
    try:
        forward, reverse = tracker._bidirectional(a, b, prior)
    except ValueError:
        counts["fit"] += 1
        return None
    # The lever arm rotates the residual translation when the scan order
    # is reversed. Tracker checks forward @ reverse in the first frame.
    if not _within(reverse @ forward, .035, .025):
        counts["fit"] += 1
        return None
    other = inverse(reverse)
    # Both scan directions must agree with the raw local trajectory.
    if not all(_within(inverse(prior) @ candidate, .06, .05) for candidate in (forward, other)):
        counts["prior"] += 1
        return None
    delta = np.eye(4)
    half = Rotation.from_matrix(forward[:3, :3].T @ other[:3, :3]).as_rotvec() * .5
    delta[:3, :3] = forward[:3, :3] @ Rotation.from_rotvec(half).as_matrix()
    delta[:3, 3] = .5*(forward[:3, 3]+other[:3, 3])
    if not tracker._overlap(a, b, delta):
        counts["overlap"] += 1
        return None
    # Optional links pass the same graph consistency veto as revisits.
    return Edge(i, j, delta, loop=True)


def refine_lidar(tracker, directory, meta):
    """Commit verified links only after checking the entire recording."""
    if (tracker.mode != "lidar" or tracker.G is None or tracker._worker is not None
            or tracker.lidar_refinement is not None or not tracker.poses):
        raise ValueError("expected an unrefined offline LiDAR track")
    check, frames = read_recording(directory)
    if (check["sha256"] != meta["sha256"] or tracker.sensor_digest != check["sha256"]
            or not np.array_equal(check["T_BL"], tracker.G)):
        raise ValueError("LiDAR recording identity changed")
    failures = {seq for seq, _ in tracker.failures}
    if (len(tracker.seq) + len(failures) != check["count"] or len(failures) != len(tracker.failures)
            or failures.intersection(tracker.seq)):
        raise ValueError("incomplete LiDAR replay")
    poses = np.stack(tracker.poses)
    cache, links, counts = {}, [], Counter()
    existing = {(e.i, e.j) for e in tracker.edges}
    j = 0
    for frame in frames:
        if frame.seq in failures:
            failures.remove(frame.seq)
            cache.clear()
            continue
        if j == len(poses) or tracker.seq[j] != frame.seq:
            raise ValueError("unexpected LiDAR observation")
        if tracker.stamps[j] != frame.stamp:
            raise ValueError("tracked scan time changed")
        if j and (frame.stamp-tracker.stamps[j-1] > 1. or tracker.seq[j-1]+1 != frame.seq):
            cache.clear()
        sample = _snapshot(frame, tracker, poses, j)
        for span in _SPANS:
            i = j-span
            if i not in cache or (i, j) in existing or frame.stamp-tracker.stamps[i] > 1.:
                continue
            prior = inverse(poses[i]) @ poses[j]
            if not _within(prior, .45, .60):
                counts["baseline"] += 1
                continue
            edge = _constraint(tracker, cache[i], sample, prior, i, j, counts)
            if edge is not None:
                links.append(edge)
        cache.pop(j-max(_SPANS), None)
        cache[j] = sample
        j += 1
    if j != len(poses) or failures:
        raise ValueError("missing tracked LiDAR observations")
    tracker.local_lidar_edges = links
    tracker.lidar_refinement = dict(sensor_digest=check["sha256"], spans=list(_SPANS),
                                    verified=len(links), rejected=dict(counts), used=[])
