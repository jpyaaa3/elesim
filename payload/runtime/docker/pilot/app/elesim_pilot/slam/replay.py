"""Replay a committed recording without any scene or trajectory inputs."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import cv2
import numpy as np

from .deskew import map_rays
from .geometry import Wrist
from .odometry import ICP_MAX_POINTS
from .recording import read_recording
from .tracker import MAP_STRIDE, Tracker


def select(frame, mode):
    """Drop all unrelated range channels before passing a frame to the estimator."""
    if mode == "lidar":
        return replace(frame, depth_m=None, right_bgr=None, right_K=None, right_valid_mask=None)
    frame = replace(frame, lidar=None, point_time_s=None, lidar_stamp=None,
                    image_seq=None, image_stamp=None, deskewed=None, lidar_valid=None, joint_samples=None)
    if mode == "stereo":
        return replace(frame, depth_m=None)
    return replace(frame, right_bgr=None, right_K=None, right_valid_mask=None)


def _cell_indices(points, voxel):
    # An unchanged plane can fall on opposite sides of an exact grid plane
    # after nanometre-scale PnP roundoff. Stabilize only the index calculation
    # within 1 micrometre. Preserve the measured coordinates and ray origins.
    grid = points / voxel
    nearest = np.rint(grid)
    return np.floor(np.where(abs(grid-nearest) <= 1e-6 / voxel, nearest, grid)).astype(np.int64)


def _rgbd_map_depth(depth, index):
    """Retain one measured RGB-D ray per block during final reintegration."""
    # Rotate through all stride offsets so even a stationary camera can
    # sample between grid lines. Pad missing borders with invalid depth.
    step = MAP_STRIDE
    y, x = index // step % step, index % step
    h, w = depth.shape
    padded = np.pad(depth, ((y, (-h-y) % step), (x, (-w-x) % step)))
    rows, cols = (size // step for size in padded.shape)
    blocks = padded.reshape(rows, step, cols, step).transpose(0, 2, 1, 3).reshape(-1, step**2)
    # Same depth interval as geometry.unproject. Tracker.sample has already
    # zeroed the self mask. Missing or clipped pixels cannot vote.
    valid = (blocks >= .12) & (blocks <= 10.)
    counts = valid.sum(axis=1)
    supported = np.flatnonzero(counts > step**2 // 2)
    ordered = np.where(valid, blocks, np.inf)
    ordered.sort(axis=1)
    median = ordered[supported, counts[supported] // 2]
    # A discontinuity or sparse patch keeps the original stride sample.
    # Gate on the *full* span to preserve even a one-pixel foreground edge.
    span = ordered[supported, counts[supported]-1] - ordered[supported, 0]
    smooth = span < .04 * median
    selected = supported[smooth]
    # Pick the actual pixel at the upper median. Never assign its depth to
    # another pixel or generate a ray through a hole or a masked gripper.
    witness = (blocks[selected] == median[smooth, None]).argmax(axis=1)
    output = np.zeros_like(blocks)
    output[:, 0] = np.where(valid[:, 0], blocks[:, 0], 0.)
    output[selected, 0] = 0.
    output[selected, witness] = blocks[selected, witness]
    sparse = output.reshape(rows, cols, step, step).transpose(0, 2, 1, 3).reshape(padded.shape)
    return sparse[y:y+h, x:x+w]


def _registered_rays(tracker, directory, poses, digest):
    meta, frames = read_recording(directory)
    if meta["sha256"] != digest:
        raise ValueError("session changed before reintegration")
    nodes = {seq: i for i, seq in enumerate(tracker.seq)}
    # Only final stereo rays need the wider search and subpixel refinement.
    # Keep the sparse refinement grid identical to the unprojection grid.
    sample_options = {"stereo_map_stride": MAP_STRIDE} if tracker.mode == "stereo" else {}
    for frame in frames:
        if frame.seq not in nodes:
            continue
        sample = tracker.sample(select(frame, tracker.mode), **sample_options)
        i = nodes[frame.seq]
        if tracker.mode == "lidar" and frame.point_time_s is not None:
            points, origin = map_rays(sample.frame, tracker.G, poses, tracker.stamps, i)
        elif tracker.mode == "rgbd":
            sparse = replace(sample, depth=_rgbd_map_depth(sample.depth, i))
            points, origin = tracker.rays(sparse, poses[i], stride=1)
        else:
            points, origin = tracker.rays(sample, poses[i])
        yield points, origin


def _centres(tracker, directory, poses, digest, voxel):
    """One vote per scan and cell. Keep memory independent of the scan count."""
    centres = {}
    for points, _ in _registered_rays(tracker, directory, poses, digest):
        indices = _cell_indices(points, voxel)
        _, keep = np.unique(indices, axis=0, return_index=True)
        for index in keep:
            key = tuple(indices[index])
            if key in centres:
                total, count = centres[key]
                total += points[index]
                centres[key] = total, count + 1
            else:
                centres[key] = points[index].astype(float), 1
        if len(centres) > 500_000:
            raise ValueError("replay voxel budget exceeded")
    for total, count in centres.values():
        total /= count
    return centres


def fused_samples(tracker, directory, poses, digest, voxel, *, min_scans=1, central_ray=False):
    """Count distinct captures per cell and retain an actual point and its ray.

    The optional support threshold applies to the final map, never to odometry.
    A dense patch in one bad frame earns exactly one vote. A thin surface seen
    only once can disappear, so keep the raw recording and expose the choice.
    """
    if type(min_scans) is not int or not 1 <= min_scans <= 128:
        raise ValueError("expected 1..128 supporting scans")
    if central_ray and tracker.mode != "lidar":
        raise ValueError("central ray selection requires LiDAR")
    centres = _centres(tracker, directory, poses, digest, voxel) if central_ray else None
    cells = {}
    counts = {}
    best = {}
    for points, origin in _registered_rays(tracker, directory, poses, digest):
        # Keep a real ray witness, including its origin, for each surface cell.
        indices = _cell_indices(points, voxel)
        _, keep = np.unique(indices, axis=0, return_index=True)
        for index in keep:
            key = tuple(indices[index])
            if min_scans > 1 and centres is None:
                counts[key] = counts.get(key, 0) + 1
            if centres is not None:
                # Closest measured return to the mean minimizes the sum of
                # squared distances. Never publish an interpolated return.
                centre, count = centres[key]
                if count < min_scans:
                    continue
                offset = points[index] - centre
                distance = offset @ offset
                if key in best and (count <= 2 or distance >= best[key]):
                    continue
                best[key] = distance
            if central_ray or key not in cells:
                cells[key] = (points[index].copy(), origin if origin.ndim == 1 else origin[index].copy())
        if len(cells) > 500_000:
            raise ValueError("replay voxel budget exceeded")
    if min_scans > 1 and centres is None:
        cells = {key: pair for key, pair in cells.items() if counts[key] >= min_scans}
    if not cells:
        raise ValueError("no surface observations with the requested support")
    points, origins = zip(*cells.values())
    return np.stack(points), np.stack(origins)


def replay(directory, output, wrist, mode, *, voxel=.04, ignore_gravity=False, min_scans=1,
           icp_points=ICP_MAX_POINTS, refine_lidar=False, check_rays=False, central_ray=False):
    if central_ray and mode != "lidar":
        raise ValueError("central ray selection requires LiDAR")
    if check_rays and mode != "lidar":
        raise ValueError("ray consistency requires LiDAR tracking")
    if refine_lidar and mode != 'lidar':
        raise ValueError('LiDAR refinement needs LiDAR tracking')
    if not np.isfinite(voxel) or voxel < .001:
        raise ValueError("invalid voxel width")
    meta, frames = read_recording(directory)
    tracker = Tracker(wrist, meta, mode, icp_points=icp_points)
    for frame in frames:
        if ignore_gravity:
            frame = replace(frame, up_body=None)
        tracker.push(select(frame, mode))
    if refine_lidar:
        from .lidar_refinement import refine_lidar as add_links
        add_links(tracker, directory, meta)
    return save_result(tracker, directory, output, meta, voxel=voxel, min_scans=min_scans,
                       check_rays=check_rays, central_ray=central_ray)


def _check_rays(tracker, directory, poses, digest, points, voxel):
    from .ray_consistency import RayVotes

    if tracker.mode != "lidar":
        raise ValueError("ray consistency requires LiDAR tracking")
    votes = RayVotes(points, voxel)
    for hits, eyes in _registered_rays(tracker, directory, poses, digest):
        votes.observe(hits, eyes)
    return votes.keep()


def save_result(tracker, directory, output, meta, *, voxel=.04, min_scans=1, check_rays=False,
                central_ray=False):
    """Finalize either an online track or a replay from the same raw observations."""
    mode = tracker.mode
    refinement = getattr(tracker, "wrist_refinement", None)
    if refinement is not None and refinement["sensor_digest"] != meta["sha256"]:
        raise ValueError("recording changed after wrist refinement")
    laser = getattr(tracker, "lidar_refinement", None)
    if laser is not None and laser["sensor_digest"] != meta["sha256"]:
        raise ValueError("recording changed after LiDAR refinement")
    poses = tracker.optimized()
    # LiDAR drives the body timeline. A camera pose requires a measurement of
    # the arm at this node. Never carry the last pose through a missing grab.
    has_mount = np.array([mount is not None for mount in tracker.mounts])
    mounts = np.asarray([m for m in tracker.mounts if m is not None]).reshape(-1, 4, 4)
    cameras = poses[has_mount] @ mounts
    subset = {} if has_mount.all() else {
        "camera_seq": np.asarray(tracker.seq, dtype=np.uint64)[has_mount]}
    points, origins = fused_samples(tracker, directory, poses, meta["sha256"], voxel,
                                    min_scans=min_scans, central_ray=central_ray)
    if check_rays:
        keep = _check_rays(tracker, directory, poses, meta["sha256"], points, voxel)
        if not keep.any():
            raise ValueError("no surface observations after ray consistency check")
        points, origins = points[keep], origins[keep]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / 'estimate.npz', seq=np.asarray(tracker.seq, dtype=np.uint64),
             bodies=poses, cameras=cameras,
             uncorrected_bodies=tracker.poses if refinement is None else tracker.raw_poses,
             points=points, timings_s=tracker.timings, **subset)
    np.savez(output / 'rays.npz', origins=origins, timestamps=tracker.stamps)
    summary = dict(mode=mode, sensor_digest=meta['sha256'], voxel_m=voxel, min_scans=min_scans,
                   heading_reference='initial_body',
                   level='gravity' if tracker.gravity else 'unverified',
                   gravity_samples=len(tracker.gravity), gravity_rejected=tracker.rejected_up,
                   tracked=len(poses), frames=meta['count'], points=len(points),
                   failed=tracker.failures, loop_candidates=tracker.loops,
                   accepted_loops=tracker.accepted_loops)
    if central_ray:
        summary["cell_representative"] = "central-ray-v1"
    if check_rays:
        summary["ray_consistency"] = dict(version=1, rejected=int((~keep).sum()))
    if meta.get("mask_model"):
        summary["mask_model"] = meta["mask_model"]
        summary["excluded"] = tracker.excluded
    if refinement is not None:
        summary["wrist_refinement"] = refinement
    if laser is not None:
        summary["lidar_refinement"] = laser
    if mode == "lidar":
        summary["icp_points"] = tracker.icp_points
    if subset:
        summary['camera_nodes'] = len(cameras)
    if tracker.recoveries:
        summary['recoveries'] = tracker.recoveries
    if tracker.timed_scans:
        summary['deskewed_scans'] = tracker.timed_scans
        summary['deskew_model'] = "quadratic adjacent increments with constant-twist fallback"
    (output / 'report.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sensors", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["rgbd", "stereo", "lidar", "fixed"], required=True)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--mount", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--voxel", type=float, default=.04)
    parser.add_argument("--min-scans", type=int, default=1,
                        help="distinct tracked frames required per final map cell (1..128)")
    parser.add_argument("--icp-points", type=int, default=ICP_MAX_POINTS,
                        help="maximum points per scan for LiDAR registration only")
    parser.add_argument("--central-ray", action="store_true",
                        help="select the measured LiDAR return nearest the per-scan cell mean")
    parser.add_argument("--check-rays", action="store_true",
                        help="reject foreground LiDAR hits contradicted by repeated free rays")
    parser.add_argument("--refine-lidar", action="store_true", help="offline multi-scan LiDAR constraints")
    parser.add_argument("--ignore-gravity", action="store_true", help="ablate the recorded vertical reference")
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    plate = np.eye(4)
    plate[:3, 3] = args.mount
    model = Wrist(args.data / "models/arm/default.json",
                  args.data / "calibration/cameras/zed_mini.hand_eye.json", plate)
    print(replay(args.sensors, args.output, model, args.mode, voxel=args.voxel,
                 ignore_gravity=args.ignore_gravity, min_scans=args.min_scans, icp_points=args.icp_points,
                 refine_lidar=args.refine_lidar, check_rays=args.check_rays, central_ray=args.central_ray))


if __name__ == "__main__":
    main()
