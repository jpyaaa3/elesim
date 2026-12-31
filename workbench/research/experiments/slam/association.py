"""Do several wrist views disambiguate same-colour surfaces in a sparse scan?

python3 -m workbench.research.experiments.slam.association OUTPUT
The mask generator is a deliberately simple RGB connected-component baseline.
Check visibility against either a LiDAR mesh or synthetic wrist depth.
No detector or SAM weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from elesim_pilot.slam.association import mask_consensus
from elesim_pilot.slam.geometry import Wrist, inverse, transform
from elesim_pilot.slam.surface import build_surface
from elesim_pilot.slam.texture import _rasterize
from .pipe import _K, _SHAPE, arm_q_at
from .room import Room, pose


def _scene(case):
    # The side of the near panel overlaps the far one's silhouette initially.
    # With forward travel a strip of background becomes visible between them.
    if case == "parallax":
        boxes = [[[1.65, -.144, .025], [1.67, .185, .27]],
                 [[1.20, .072, .042], [1.22, .164, .245]]]
    elif case == "gap":
        # A 15 mm slot between neighbouring LiDAR rays.
        boxes = [[[1.65, -.144, .025], [1.67, .015, .27]],
                 [[1.65, .030, .025], [1.67, .185, .27]]]
    elif case == "flush":
        boxes = [[[1.65, -.144, .025], [1.67, .015, .27]],
                 [[1.65, .015, .025], [1.67, .185, .27]]]
    elif case == "one":
        boxes = [[[1.65, -.144, .025], [1.67, .185, .27]]]
    else:
        raise ValueError(case)
    room = Room(17)
    room.boxes = np.concatenate((room.boxes, boxes))
    neutral, red = (np.full((16, 16, 3), bgr, np.uint8)
                    for bgr in ((89, 82, 73), (29, 63, 214)))
    room.tiles = [neutral]*len(room.tiles) + [red]*(6*len(boxes))
    return room


def _observe(points, camera, image, depth):
    foreground = cv2.inRange(image, (0, 0, 160), (80, 120, 255))
    # Exclude uncertain contour pixels after defining connectivity.
    count, labels = cv2.connectedComponents(foreground, connectivity=4)
    labels[cv2.erode(foreground, np.ones((3, 3), np.uint8)) == 0] = 0
    x, y, z = (transform(inverse(camera), points) @ _K.T).T
    h, w = depth.shape
    idx = np.flatnonzero((z >= .12) & (z <= 4.) & (x >= 0) & (x <= (w-1)*z)
                         & (y >= 0) & (y <= (h-1)*z))
    u, v = (np.rint(axis[idx]/z[idx]).astype(int) for axis in (x, y))
    valid = (depth[v, u] > 0) & (np.abs(z[idx]-depth[v, u]) <= .015)
    ids = np.zeros(len(points), np.int32)
    ids[idx[valid]] = labels[v[valid], u[valid]]
    preview = image.copy()
    for a, b in zip(u[ids[idx] != 0], v[ids[idx] != 0]):
        cv2.circle(preview, (a, b), 2, (112, 238, 255), -1, cv2.LINE_AA)
    return ids, count-1, preview


def _tally(same, linked, eligible):
    return dict(eligible=int(eligible.sum()), same_object=int((same & eligible).sum()),
                different_objects=int((~same & eligible).sum()),
                correct_links=int((same & linked & eligible).sum()),
                false_links=int((~same & linked & eligible).sum()),
                missed_links=int((same & ~linked & eligible).sum()))


def _evaluate(views, lidar, cloud, room):
    candidates = np.flatnonzero(np.any([ids for _, ids in views], axis=0))
    if not 2 <= len(candidates) <= 1000:
        raise ValueError("fixture requires 2 to 1000 projected points")
    pairs = candidates[np.column_stack(np.triu_indices(len(candidates), k=1))]
    first = mask_consensus(pairs, views[:1], min_views=1)
    voted = mask_consensus(pairs, views)
    # Ground truth object index used for evaluation only, after association.
    _, _, face = room.rays(lidar, cloud / np.linalg.norm(cloud, axis=1)[:, None])
    a, b = (face // 6)[pairs].T
    common = (first.joint > 0) & (voted.joint >= 3)
    return dict(projected=len(candidates), pairs=len(pairs),
                  under_three=int((voted.joint < 3).sum()),
                  first=_tally(a == b, first.accepted, common),
                  consensus=_tally(a == b, voted.accepted, common),
                  all_pairs=_tally(a == b, voted.accepted, np.ones(len(a), bool)))


def compare(room, cameras):
    lidar = pose((.28945, 0., -.046825), (0., 2.8782, 0.))
    cloud = room.lidar(lidar)
    points = transform(lidar, cloud)
    vertices, faces = build_surface(points, voxel_m=.035, sensor_origins=lidar[:3, 3])
    frames, counts, laser, optical = [], [], [], []
    pixels = hashlib.sha256()
    for camera in cameras:
        image, depth = room.camera(camera, _K, _SHAPE)
        pixels.update(image.tobytes())
        triangles = transform(inverse(camera), vertices)[faces]
        inv_z, _ = _rasterize(triangles, _K, _SHAPE)
        z = np.divide(1., inv_z, out=np.zeros_like(inv_z), where=inv_z > 0)
        ids, count, preview = _observe(points, camera, image, z)
        laser.append((camera[:3, 3], ids))
        optical.append((camera[:3, 3], _observe(points, camera, image, depth)[0]))
        counts.append(count)
        frames.append(preview)
    result = dict(lidar_sha256=hashlib.sha256(cloud.tobytes()).hexdigest(),
                  bgr_sha256=pixels.hexdigest(), regions=counts,
                  lidar=_evaluate(laser, lidar, cloud, room),
                  wrist=_evaluate(optical, lidar, cloud, room))
    return result, np.hstack([frames[0], frames[len(frames)//2], frames[-1]])


def experiment(root, data=Path("payload/data")):
    root.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", pose((.315, 0., .087)))
    cameras = [wrist(arm_q_at(t, straight=True)) for t in np.linspace(0., 5., 21)]
    report = dict(source="synthetic LiDAR and wrist, RGB components, LiDAR mesh or wrist depth visibility",
                  baseline_m=.02, visibility_m=.015, min_views=3, fraction=.8,
                  selection="first and consensus use the same jointly visible pairs",
                  calibration=wrist.digest, camera_centres_m=[c[:3, 3].tolist() for c in cameras],
                  cases={})
    rows = []
    for name in ("parallax", "gap", "flush", "one"):
        report["cases"][name], preview = compare(_scene(name), cameras)
        rows.append(preview)
    if not cv2.imwrite(str(root/"views.png"), np.vstack(rows)):
        raise OSError("cannot write association preview")
    (root/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    experiment(**vars(parser.parse_args()))
