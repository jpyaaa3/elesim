"""Offline first-return evidence against isolated foreground LiDAR hits."""
import numpy as np
from scipy.spatial import cKDTree


class RayVotes:
    """Use one nearest direction per scan and verify its true deskewed segment."""

    def __init__(self, points, voxel):
        self.points = points
        self.voxel = voxel
        self.support = np.zeros(len(points), np.int64)
        self.through = np.zeros(len(points), np.int64)

    def observe(self, hits, origins):
        eyes = np.broadcast_to(origins, hits.shape)
        directions = hits - eyes
        ranges = np.linalg.norm(directions, axis=1)
        valid = ranges > 1e-8
        if not valid.any():
            return
        eyes, ranges = eyes[valid], ranges[valid]
        unit = directions[valid] / ranges[:, None]
        # Collapse identical directions at the same origin to the first return.
        order = np.argsort(ranges, kind="stable")
        _, ids = np.unique(np.column_stack((eyes, unit))[order], axis=0, return_index=True)
        ids = order[ids]
        tree = cKDTree(unit[ids])
        centre = eyes.mean(axis=0)
        for start in range(0, len(self.points), 16384):
            points = self.points[start:start + 16384]
            # For timed scans the mean origin only proposes a candidate.
            # If motion spoils the association the exact test abstains.
            delta = points - centre
            delta /= np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-9)
            idx = ids[tree.query(delta)[1]]
            vector = points - eyes[idx]
            along = np.einsum("ij,ij->i", vector, unit[idx])
            lateral = np.linalg.norm(vector - along[:, None] * unit[idx], axis=1)
            # Narrow cone near the emitter, capped at half a cell farther away.
            close = (along > 0) & (lateral <= np.minimum(.01 * along, .5 * self.voxel))
            excess = ranges[idx] - along
            block = slice(start, start + len(points))
            self.support[block] += close & (abs(excess) <= self.voxel)
            # Short returns occlude the point. Only actual free segments vote.
            self.through[block] += close & (excess > 2 * self.voxel)

    def keep(self):
        return (self.through < 3) | (self.through <= 2 * self.support)
