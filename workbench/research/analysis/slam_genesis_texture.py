"""Evaluate schema-2 textures at common held-out Genesis wrist poses.

The caller reserves the RGB and optical z views from both planning and baking.
All data are already in world coordinates. No pose fitting or colour correction.
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from elesim_pilot.slam.texture import render_texture
from elesim_protocol.environment_artifact import ENVIRONMENT_SCHEMA, FILES, EnvironmentArtifact
from elesim_protocol.scene_artifact import regular_file
from .slam_score import _poses


_SHAPE = (240, 320)
_FIELDS = {"cameras", "K", "bgr", "depth_m", "bounds"}
_LIMIT = 128 << 20
_DEPTH_M = .03


def _reference(path):
    # The general room evaluator accepts at most 3D arrays. Check the colour
    # stack's 4D header and declared length too, before allocating any images.
    raw = regular_file(path, _LIMIT)
    with ZipFile(BytesIO(raw)) as archive:
        files = archive.infolist()
        if (len(files) != len(_FIELDS) or sum(f.file_size for f in files) > _LIMIT
                or set(archive.namelist()) != {key + ".npy" for key in _FIELDS}):
            raise ValueError("unexpected held-out view archive")
        for member in files:
            with archive.open(member) as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("expected NPY v1")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                if (dtype.kind not in "iuf" or len(shape) > 4 or min(shape, default=0) < 1
                        or math.prod(shape) * dtype.itemsize + stream.tell() != member.file_size):
                    raise ValueError("invalid held-out array")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        color, depth = data["bgr"], data["depth_m"]
        K, bounds, cameras = (data[k].astype(float) for k in ("K", "bounds", "cameras"))
    if (depth.ndim != 3 or depth.shape[1:] != _SHAPE or depth.dtype != np.float32
            or color.shape != depth.shape + (3,) or color.dtype != np.uint8):
        raise ValueError("expected corresponding 320x240 BGR8 and float32 optical z")
    cameras = _poses(cameras, len(color))
    origins = cameras[:, :3, 3]
    if (not np.isfinite(cameras).all() or bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or not np.all((origins > bounds[0]) & (origins < bounds[1]))):
        raise ValueError("expected finite cameras inside room bounds")
    if (K.shape != (3, 3) or not np.isfinite(K).all() or not np.allclose(K[2], [0, 0, 1])
            or min(K[0, 0], K[1, 1]) <= 0 or not np.isclose(K[1, 0], 0)):
        raise ValueError("invalid camera intrinsics")
    return sha256(raw).hexdigest(), cameras, K, color, depth, bounds


def _export(root):
    report = json.loads(regular_file(root / "report.json", 4 << 20))
    path = root / "bundle/scene.json"
    artifact = EnvironmentArtifact.load(path)
    raw = regular_file(path, 32 << 10)
    scene = json.loads(raw)
    if (scene["schema_version"] != ENVIRONMENT_SCHEMA or artifact.inspection_file is not None
            or sha256(raw).hexdigest() != artifact.revision
            or report["revision"] != artifact.revision or report["scene"] != "bundle/scene.json"
            or report["world_from_map"] != scene["world_from_map"]):
        raise ValueError("expected a matching schema 2 reconstruct report")

    def payload(key):
        relative, maximum = FILES[key]
        data = regular_file(path.parent / relative, maximum)
        if sha256(data).hexdigest() != scene["files"][key]["sha256"]:
            raise ValueError(f"changed {key} during evaluation")
        return data

    # EnvironmentArtifact verifies one ordered UV per triangle corner.
    vertices, faces, uv = [], [], []
    for line in BytesIO(payload("visual")):
        token, *values = line.split()
        if token == b"v":
            vertices.append(tuple(map(float, values)))
        elif token == b"vt":
            uv.append(tuple(map(float, values)))
        elif token == b"f":
            faces.append(tuple(int(pair.split(b"/")[0])-1 for pair in values))
    observed = np.frombuffer(payload("observed"), np.uint8).astype(bool)
    atlas = cv2.imdecode(np.frombuffer(payload("atlas"), np.uint8), cv2.IMREAD_COLOR)
    texture = (np.asarray(vertices), np.asarray(faces), atlas,
               np.asarray(uv).reshape(-1, 3, 2), observed)
    return artifact.revision, (artifact.sensor, artifact.calibration_id, scene["world_from_map"]), texture


def _room(camera, rays, bounds, depth):
    # The ray parameter is optical z because K^-1 [u,v,1] has z=1.
    # A robot pixel stops short of the room's first wall, floor or ceiling.
    direction = rays @ camera[:3, :3].T
    delta = np.where(direction > 0, bounds[1], bounds[0]) - camera[:3, 3]
    exit_z = np.divide(delta, direction, where=np.abs(direction) > 1e-12,
                       out=np.full_like(direction, np.inf)).min(axis=2)
    usable = np.isfinite(depth) & (depth > 0)
    # Allow millimetre quantization and the 0.5 mm checker paint offset.
    return usable & (np.abs(depth - exit_z) <= .005 + .0025 * exit_z)


def _statistics(masks, diff, detail):
    stats = {}
    for key, mask in masks.items():
        if key.startswith("geometry"):
            stats[key] = (int(mask.sum()), 0., 0.)
            continue
        for suffix, region in (("", mask), ("_detail", mask & detail)):
            errors = diff[region].astype(float)
            stats[key + suffix] = (len(errors), float(errors.sum()), float((errors**2).sum()))
    return stats


def _summary(rows, eligible, detailed):
    result = {}
    for key in rows[0]:
        count, total, squared = map(sum, zip(*(row[key] for row in rows)))
        denominator = detailed if key.endswith("_detail") else eligible
        item = dict(pixels=count, fraction=count / denominator if denominator else None)
        if not key.startswith("geometry"):
            item.update(mae_bgr=total / (3*count) if count else None,
                        rmse_bgr=math.sqrt(squared / (3*count)) if count else None)
        result[key] = item
    return result


def _support(eligible, detailed):
    return dict(eligible_pixels=eligible, detail_pixels=detailed,
                detail_fraction=detailed / eligible if eligible else None,
                meaningful_detail=bool(eligible and 100*detailed >= eligible))


def score(reference: Path, exports: dict[str, Path]) -> dict:
    """Return pixel-weighted errors, including all-policy common pixel masks."""
    if not exports or not all(isinstance(key, str) and key for key in exports):
        raise ValueError("expected named policies")
    digest, cameras, K, images, depths, bounds = _reference(Path(reference))
    models = {name: _export(Path(root)) for name, root in exports.items()}
    setup = next(iter(models.values()))[1]
    if any(model[1] != setup for model in models.values()):
        raise ValueError("different sensors, calibration or map placement")
    y, x = np.indices(_SHAPE)
    rays = np.stack((x, y, np.ones_like(y)), axis=-1) @ np.linalg.inv(K).T
    records = {name: [] for name in models}
    views = []
    kernel = np.ones((5, 5), np.uint8)
    for i, (pose, image, depth) in enumerate(zip(cameras, images, depths, strict=True)):
        eligible = _room(pose, rays, bounds, depth)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # A robot silhouette or missing pixel must not create a "detailed" edge.
        detail = cv2.erode(eligible.astype(np.uint8), kernel).astype(bool)
        detail &= cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel) >= 24
        n, d = int(eligible.sum()), int(detail.sum())
        counts = dict(index=i, **_support(n, d), policies={})
        masks, errors = {}, {}
        for name, (_, _, model) in models.items():
            rendered, colored, inverse = render_texture(
                *model, K, pose, _SHAPE, return_inverse_depth=True)
            hit = eligible & (inverse > 0)
            z = np.divide(1., inverse, out=np.zeros_like(inverse), where=hit)
            accurate = hit & (np.abs(z - depth) <= _DEPTH_M)
            masks[name] = dict(geometry=hit, geometry_consistent=accurate,
                               observed=hit & colored, observed_consistent=accurate & colored)
            errors[name] = cv2.absdiff(image, rendered)
        # Keep errors on all observed pixels too. Restricting to accurate depth
        # alone can conceal a wrongly textured occluding surface.
        common = np.logical_and.reduce([m["observed"] for m in masks.values()])
        consistent = np.logical_and.reduce([m["observed_consistent"] for m in masks.values()])
        for name, mask in masks.items():
            mask.update(common=common, common_consistent=consistent)
            stats = _statistics(mask, errors[name], detail)
            records[name].append(stats)
            counts["policies"][name] = _summary([stats], n, d)
        views.append(counts)
    n = sum(row["eligible_pixels"] for row in views)
    d = sum(row["detail_pixels"] for row in views)
    policies = {name: dict(revision=models[name][0], **_summary(rows, n, d))
                for name, rows in records.items()}
    return dict(schema_version=1, reference_sha256=digest, pixels=int(depths.size),
                **_support(n, d), views=views, policies=policies,
                room_tolerance="0.005 m + 0.0025 * room optical z",
                consistent_tolerance_m=_DEPTH_M,
                detail="5x5 reference gray range >=24 on eligible neighborhoods, meaningful at >=1%",
                fractions="of eligible pixels, or of eligible detail pixels for *_detail",
                common="intersection across all policies on the same held-out pixels")
