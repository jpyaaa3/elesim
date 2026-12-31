"""Deterministic optical and spherical rays for development, independent of Genesis."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def pose(position, euler=(0., 0., 0.)):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", euler).as_matrix()
    T[:3, 3] = position
    return T


class Room:
    """Analytic ray/box renderer. The world frame starts at the standing body."""

    def __init__(self, seed):
        self.boxes = np.array([
            [[-2.9, -2.0, -.32], [3.5, 2.6, 2.35]],
            [[2.2, -.98, -.32], [2.9, -.41, .89]],
            [[1.75, .59, -.32], [2.2, 1.33, .29]],
            [[2.6, .2, 1.04], [3.5, 2.3, 1.11]],
            [[-1.95, .2, -.32], [-1.37, .67, .9]],
            [[-.88, -2., -.32], [.52, -1.55, .35]],
        ])
        rng = np.random.default_rng(seed)
        # Repeatable, continuous surface appearance at two spatial frequencies.
        self.tiles = []
        for i in range(len(self.boxes) * 6):
            coarse, fine = (cv2.resize(rng.integers(10, 246, (n, n, 3), dtype=np.uint8),
                                       (512, 512), interpolation=cv2.INTER_LINEAR)
                            for n in (32, 170))
            tile = cv2.addWeighted(coarse, .55, fine, .45, 0)
            cv2.putText(tile, str(i), (80, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 8)
            self.tiles.append(tile)

    def rays(self, T, local):
        origin = T[:3, 3]
        direction = local @ T[:3, :3].T
        reciprocal = 1. / np.where(np.abs(direction) < 1e-12, 1e-12, direction)
        dist = np.full(len(local), np.inf)
        face = np.full(len(local), -1)
        for i, (a, b) in enumerate(self.boxes):
            lo, hi = (a - origin) * reciprocal, (b - origin) * reciprocal
            near, far = np.minimum(lo, hi), np.maximum(lo, hi)
            # Rays leave the enclosing box and enter each item of furniture.
            axis = far.argmin(1) if i == 0 else near.argmax(1)
            d = (far if i == 0 else near)[np.arange(len(axis)), axis]
            take = (d > 0) & (d < dist) & (near.max(1) <= far.min(1))
            dist[take] = d[take]
            face[take] = 6*i + 2*axis[take] + (direction[np.flatnonzero(take), axis[take]] > 0)
        if np.any(face < 0):
            raise ValueError("sensor outside development room")
        return origin + direction * dist[:, None], dist, face

    def camera(self, T, K, shape):
        y, x = np.indices(shape, dtype=float)
        rays = np.stack(((x-K[0, 2])/K[0, 0], (y-K[1, 2])/K[1, 1], np.ones(shape)), -1)
        points, z, face = self.rays(T, rays.reshape(-1, 3))
        image = np.empty((len(face), 3), np.uint8)
        for f in np.unique(face):
            where = np.flatnonzero(face == f)
            uv = np.delete(points[where], (f % 6)//2, axis=1)
            # remap images have a 32767-pixel maximum dimension in OpenCV.
            lookup = np.zeros((len(where)//512+1, 512, 2), np.float32)
            lookup.reshape(-1, 2)[:len(where)] = uv * 160
            image[where] = cv2.remap(self.tiles[f], lookup, None, cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_WRAP).reshape(-1, 3)[:len(where)]
        return image.reshape(*shape, 3), z.reshape(shape).astype(np.float32)

    def lidar(self, T):
        # Synthetic spherical coverage; intentionally independent of both cameras.
        yaw, pitch = np.meshgrid(np.linspace(-np.pi, np.pi, 180, endpoint=False),
                                 np.linspace(-.62, .8, 32))
        directions = np.stack((np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw),
                               np.sin(pitch)), -1).reshape(-1, 3)
        _, distance, _ = self.rays(T, directions)
        return (directions * distance[:, None]).astype(np.float32)
