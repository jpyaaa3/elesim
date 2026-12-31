"""Compare schema-2 reconstruction exports on independent analytic views.

All first hits are eligible, including furniture. No room layout, training
views, registration fit or exposure correction enters this evaluator.
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from elesim_pilot.slam.texture import render_texture
from elesim_protocol.scene_artifact import regular_file
from .slam_genesis_texture import _DEPTH_M, _LIMIT, _SHAPE, _export, _support
from .slam_score import _poses


_JUMP = 2 * _DEPTH_M
_WINDOW = 9  # Radius of a 9x9 patch plus a 5 pixel local search.
_GEOMETRY = ("geometry", "geometry_consistent", "false_fill", "unobserved_false_fill", "behind")


def _read(path):
    raw = regular_file(path, _LIMIT)
    # This qualification archive deliberately omits all analytic box labels.
    with ZipFile(BytesIO(raw)) as archive:
        files = archive.infolist()
        if (len(files) != 4 or sum(f.file_size for f in files) > _LIMIT
                or set(archive.namelist()) != {"K.npy", "cameras.npy", "depth_m.npy", "bgr.npy"}):
            raise ValueError("unexpected qualification archive")
        for member in files:
            with archive.open(member) as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("expected NPY v1")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                if (dtype.kind not in "iuf" or len(shape) > 4 or min(shape, default=0) < 1
                        or math.prod(shape) * dtype.itemsize + stream.tell() != member.file_size):
                    raise ValueError("invalid held-out array")
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        K, depth = arrays["K"].astype(float), arrays["depth_m"]
        images, poses = arrays["bgr"], arrays["cameras"]
    if (depth.ndim != 3 or depth.shape[1:] != _SHAPE or depth.dtype.kind != "f"
            or not np.isfinite(depth).all() or not np.all((depth > 0) & (depth < 1000))
            or images.shape != depth.shape + (3,) or images.dtype != np.uint8):
        raise ValueError("expected 320x240 BGR8 and positive metric depth at every pixel")
    if (not np.isfinite(poses).all() or K.shape != (3, 3) or not np.isfinite(K).all()
            or not np.allclose(K[2], [0, 0, 1]) or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose([K[0, 1], K[1, 0]], 0)):
        raise ValueError("invalid calibrated cameras")
    return sha256(raw).hexdigest(), _poses(poses, len(images)), K, images, depth


def _footprint(rays, depth):
    """One-sided metric surface tangents, never spanning a depth discontinuity."""
    xyz = rays * depth[..., None]
    ids = np.arange(depth.size).reshape(depth.shape)
    tangents, edges = [], []
    for axis in (0, 1):
        delta = np.diff(xyz, axis=axis)
        jump = abs(delta[..., 2]) > _JUMP
        a, b = np.moveaxis(ids, axis, 0), np.moveaxis(jump, axis, 0)
        edges.append(np.stack([a[:-1][b], a[1:][b]]))
        # At a boundary use the neighbour on the same surface. A one-pixel
        # object without either tangent remains in the pixel denominator.
        pad = np.zeros_like(np.take(xyz, [0], axis=axis))
        pad[..., 2] = np.inf
        before, after = (np.concatenate(items, axis=axis) for items in ((pad, delta), (delta, pad)))
        tangent = np.where(abs(before[..., 2:]) <= abs(after[..., 2:]), before, after)
        tangent[abs(tangent[..., 2]) > _JUMP] = 0.
        tangents.append(tangent)
    area = np.linalg.norm(np.cross(*tangents), axis=2)
    a, b = np.hstack(edges)
    return area, (np.r_[a, b], np.r_[b, a])


def _edge_counts(pairs, image, rendered, masks):
    # A colour closer to the opposite side is a leakage indicator. Count
    # each pixel only once even when its surface has a corner.
    own, other = pairs
    colors = image.reshape(-1, 3).astype(np.int16)
    rgb = rendered.reshape(-1, 3)[own].astype(np.int16)
    a, b = colors[own], colors[other]
    observed = masks["observed"].ravel()[own]
    test = observed & (abs(a-b).mean(1) >= 32)
    leak = test & (abs(rgb-b).mean(1) + 10 < abs(rgb-a).mean(1))
    return np.array([np.unique(own).size, np.unique(own[observed]).size,
                     np.unique(own[masks["observed_consistent"].ravel()[own]]).size,
                     np.unique(own[test]).size, np.unique(own[leak]).size])


def _corners(gray, detail, pairs):
    interior = np.ones(_SHAPE, np.uint8)
    interior.ravel()[pairs[0]] = 0
    size = 2*_WINDOW+1
    safe = cv2.erode(interior, np.ones((size, size), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    points = cv2.goodFeaturesToTrack(gray, 128, .02, 12, mask=safe*detail)
    return [] if points is None else points.reshape(-1, 2).astype(int)


def _peak(window, patch):
    """Reject low-contrast, ambiguous and clipped correlation peaks."""
    if patch.std() < 6:
        return None
    scores = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    if peak < .75 or min(x, y) == 0 or max(x, y) == 10:
        return None
    scores[y-1:y+2, x-1:x+2] = -1
    if scores.max() > peak-.06:
        return None
    return x, y


def _displacement(gray, points, rendered, valid):
    # No fiducial coordinates are supplied. A mutual patch displacement is
    # a local diagnostic only. Preserve miss counts, never recenter the image.
    predicted = cv2.cvtColor(rendered, cv2.COLOR_BGR2GRAY)
    supported, shifts = 0, []
    for x, y in points:
        region = np.s_[y-_WINDOW:y+_WINDOW+1, x-_WINDOW:x+_WINDOW+1]
        if not valid[region].all():
            continue
        supported += 1
        ref, test = gray[region], predicted[region]
        best = _peak(test, ref[5:14, 5:14])
        if best is None:
            continue
        u, v = best
        if _peak(ref, test[v:v+9, u:u+9]) == (5, 5):
            shifts.append(math.hypot(u-5, v-5))
    return len(points), supported, shifts


def _stats(image, prediction, gray, detail, area, pairs, points):
    rendered, masks = prediction
    errors = cv2.absdiff(image, rendered)
    values = {}
    for name, mask in masks.items():
        for suffix in (("",) if name in _GEOMETRY else ("", "_detail")):
            use = mask & detail if suffix else mask
            counts = [int(use.sum()), float(area[use].sum())]
            if name not in _GEOMETRY:
                counts.extend(errors[use].sum(axis=0, dtype=float))
            values[name + suffix] = counts
    return (values, _edge_counts(pairs, image, rendered, masks),
            _displacement(gray, points, rendered, masks["observed_consistent"]))


def _summary(rows, support):
    result = {}
    for key in rows[0][0]:
        count, area, *error = np.sum([row[0][key] for row in rows], axis=0).tolist()
        pixels, m2 = support[2:] if key.endswith("_detail") else support[:2]
        item = dict(pixels=int(count), fraction=count/pixels if pixels else None,
                    area_m2=area, area_fraction=area/m2 if m2 else None)
        if error:
            item.update(mae_bgr=sum(error)/(3*count) if count else None,
                        mae_per_channel_bgr=[x/count for x in error] if count else None)
        result[key] = item
    result["missing_geometry_pixels"] = int(support[0]) - result["geometry"]["pixels"]
    result["missing_observed_pixels"] = int(support[0]) - result["observed"]["pixels"]
    n, observed, consistent, tested, leaked = np.sum([r[1] for r in rows], axis=0).tolist()
    result["edge"] = dict(pixels=n, observed=observed, observed_consistent=consistent,
                          tested=tested, contaminated=leaked, fraction=leaked/tested if tested else None)
    total, usable, offsets = zip(*(r[2] for r in rows))
    shifts = [v for group in offsets for v in group]
    enough = len(shifts) >= 6
    result["reprojection"] = dict(
        candidates=sum(total), supported=sum(usable), matched=len(shifts),
        missing=sum(total)-len(shifts), median_px=float(np.median(shifts)) if enough else None,
        p95_px=float(np.percentile(shifts, 95)) if enough else None)
    return result


def _report(support, missing_area, rows):
    pixels, area, detailed, detail_area = support
    return dict(**_support(int(pixels), int(detailed)), reference_area_m2=float(area),
                unsupported_area_pixels=int(missing_area), detail_area_m2=float(detail_area),
                exports={name: _summary(data, support) for name, data in rows.items()})


def score(reference: Path, exports: dict[str, Path]) -> dict:
    """Use the same registered views across exports with differing sensor modes."""
    if not exports or not all(isinstance(k, str) and k for k in exports):
        raise ValueError("expected named reconstruction exports")
    digest, poses, K, images, depths = _read(Path(reference))
    models = {name: _export(Path(root)) for name, root in exports.items()}
    placement = next(iter(models.values()))[1][2]
    if any(meta[2] != placement for _, meta, _ in models.values()):
        raise ValueError("different world placements")
    y, x = np.indices(_SHAPE)
    rays = np.stack((x, y, np.ones_like(x)), axis=2) @ np.linalg.inv(K).T
    totals, unsupported = np.zeros(4), 0
    records, views = {k: [] for k in models}, []
    for i, (pose, image, depth) in enumerate(zip(poses, images, depths, strict=True)):
        area, pairs = _footprint(rays, depth)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detail = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) >= 24
        points = _corners(gray, detail, pairs)
        support = (depth.size, area.sum(), detail.sum(), area[detail].sum())
        missing = int((area == 0).sum())
        totals += support
        unsupported += missing
        predictions = {}
        for name, (_, _, model) in models.items():
            rgb, observed, inverse = render_texture(*model, K, pose, _SHAPE, return_inverse_depth=True)
            hit = inverse > 0
            z = np.divide(1., inverse, where=hit, out=np.zeros_like(inverse))
            delta = z - depth
            accurate = hit & (abs(delta) <= _DEPTH_M)
            nearer = hit & (delta < -_DEPTH_M)
            predictions[name] = (rgb, dict(
                geometry=hit, geometry_consistent=accurate, observed=observed,
                observed_consistent=accurate & observed, false_fill=nearer,
                unobserved_false_fill=nearer & ~observed, behind=hit & (delta > _DEPTH_M)))
        common = np.logical_and.reduce([m["observed"] for _, m in predictions.values()])
        consistent = np.logical_and.reduce([m["observed_consistent"] for _, m in predictions.values()])
        for name, prediction in predictions.items():
            prediction[1].update(common=common, common_consistent=consistent)
            records[name].append(_stats(image, prediction, gray, detail, area, pairs, points))
        views.append(dict(index=i, **_report(support, missing, {k: v[-1:] for k, v in records.items()})))
    result = _report(totals, unsupported, records)
    for name, (revision, (sensor, calibration, _), _) in models.items():
        result["exports"][name].update(revision=revision, sensor=sensor, calibration_id=calibration)
    return dict(schema_version=1, reference_sha256=digest, world_from_map=placement, views=views,
                consistent_tolerance_m=_DEPTH_M,
                area="Sum of per-view reference footprints. One-sided tangents omit >6 cm steps. "
                     "Repeated surfaces count once per view. Pixel coverage includes every first hit.",
                fractions="All reference pixels or area. *_detail uses 5x5 gray range >=24.",
                false_fill="Predicted surface >3 cm in front of the first hit, regardless of texture.",
                edge="Adjacent >6 cm jumps. Test observed sides with >=32 mean BGR contrast. "
                     "Flag pixels closer to opposite-side color by >10 mean levels.",
                reprojection="Local displacement proxy only. Mutual 9x9 integer-pixel NCC >=.75 "
                             "with .06 peak margin inside +/-5 px on depth-consistent detail. "
                             "At least 6 matches for percentiles. No labeled fiducial positions.",
                **result)
