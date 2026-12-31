"""Sparse bounded operator preview. Never used for tracking or scene export."""
from __future__ import annotations

import math

import numpy as np


def _pose(T, column):
    x, y = T[:2, column]
    if math.hypot(x, y) < 1e-4:
        return None
    return [*T[:3, 3].tolist(), math.atan2(y, x)]


def _indices(size, limit):
    return np.linspace(0, size-1, min(size, limit), dtype=int)


def trajectory(bodies, camera, frame, stamps):
    fov = None if frame.bgr is None else 2*math.atan(frame.bgr.shape[1]/(2*frame.K[0, 0]))
    keep = _indices(len(bodies), 256)
    view = dict(pose=_pose(bodies[-1], 0), camera_pose=None if camera is None else _pose(camera, 2),
                camera_hfov_rad=fov, path=np.round(bodies[keep, :3, 3], 3).tolist())
    # Detect gaps before decimation. Map each to the first retained pose
    # on its far side, even if an entire intervening segment was skipped.
    times = np.asarray(stamps)
    if (times.shape != (len(bodies),) or times.dtype.kind not in "fiu"
            or not np.isfinite(times).all() or np.any(times[1:] <= times[:-1])):
        # A malformed timeline cannot establish continuity of any edge.
        view["path_breaks"] = list(range(1, len(keep)))
    else:
        gaps = np.flatnonzero(np.diff(times) > 1.) + 1
        if len(gaps):
            view["path_breaks"] = np.unique(np.searchsorted(keep, gaps)).tolist()
    return view


class Preview:
    def __init__(self):
        self.cells = {}
        self.level = False

    def update(self, tracker):
        sample = tracker.last
        frame = sample.frame
        pose = tracker.poses[-1]
        if bool(tracker.gravity) != self.level:
            # The first vertical constraint can change the map frame.
            self.cells.clear()
            self.level = True
        stride = 1 if sample.depth is None else max(4, int(math.sqrt(sample.depth.size/1500)))
        points, _ = tracker.rays(sample, pose, stride=stride)
        if sample.depth is None:
            points = points[::max(1, len(points)//1500)]
            colors = np.broadcast_to([133, 156, 175], points.shape)
        else:
            z = sample.depth[::stride, ::stride]
            colors = frame.bgr[::stride, ::stride, ::-1][(z >= .12) & (z <= 10.)]
        keys = np.floor(points/.08).astype(np.int64).tolist()
        for key, point, color in zip(keys, np.round(points, 3).tolist(), colors.tolist()):
            self.cells[tuple(key)] = point + color
        if len(self.cells) > 8192:
            self.cells = dict(list(self.cells.items())[-8192:])
        rows = list(self.cells.values())
        camera = None if sample.mount is None else pose @ sample.mount
        view = trajectory(np.stack(tracker.poses), camera, frame, tracker.stamps)
        return dict(view, points=rows[::max(1, math.ceil(len(rows)/768))])

    @staticmethod
    def final(result, frame):
        with (np.load(result/'estimate.npz', allow_pickle=False) as data,
              np.load(result/'rays.npz', allow_pickle=False) as rays):
            camera = None if frame.q is None else data['cameras'][-1]
            view = trajectory(data['bodies'], camera, frame, rays['timestamps'])
            points = data['points']
            rows = np.round(points[_indices(len(points), 768)], 3).tolist()
            return dict(view, points=[row + [133, 156, 175] for row in rows])
