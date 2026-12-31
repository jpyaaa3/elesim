"""Bake and render a single UV atlas using only rectified optical RGB views."""
from __future__ import annotations

from pathlib import Path
import math

import cv2
import numpy as np

from .image_mask import patch_support


_NEAR = 1e-5
_UNKNOWN_BGR = 127
_MAX_SIDE = 4096


def _mesh(vertices, faces):
    v, f = np.asarray(vertices, dtype=float), np.asarray(faces)
    if (v.ndim != 2 or v.shape[1] != 3 or not 3 <= len(v) <= 100_000
            or not np.isfinite(v).all() or f.ndim != 2 or f.shape[1] != 3
            or not 1 <= len(f) <= 100_000 or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("invalid texture mesh")
    a, b, c = v[f].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    if np.any(np.linalg.norm(normals, axis=1) <= 1e-12):
        raise ValueError("degenerate texture triangle")
    return v, f, normals


def _camera(K, T_MC):
    K, pose = np.asarray(K, dtype=float), np.asarray(T_MC, dtype=float)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1]) or abs(np.linalg.det(K)) < 1e-12
            or pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(pose[:3, :3]) < 0):
        raise ValueError("expected pinhole intrinsics and camera-to-map rigid transform")
    return K, pose[:3, :3], pose[:3, 3]


def _clip(triangles):
    """Clip against the near plane so a partially visible wall still occludes."""
    front = triangles[:, :, 2] >= _NEAR
    inside = np.flatnonzero(front.all(axis=1))
    clipped, indices = [], []
    for i in np.flatnonzero(front.any(axis=1) & ~front.all(axis=1)):
        poly = []
        for j, p in enumerate(triangles[i]):
            q = triangles[i, j - 1]
            if front[i, j] != front[i, j - 1]:
                poly.append(q + (p - q) * ((_NEAR - q[2]) / (p[2] - q[2])))
            if front[i, j]:
                poly.append(p)
        for end in range(2, len(poly)):
            clipped.append([poly[0], poly[end - 1], poly[end]])
            indices.append(i)
    if not clipped:
        return triangles[inside], inside
    return np.concatenate((triangles[inside], clipped)), np.concatenate((inside, indices))


def _rasterize(camera_triangles, K, shape, *, occluder=None):
    """Rasterize reciprocal depth at integer pixel centres, including back faces."""
    h, w = shape
    depth = np.zeros(h * w)
    owner = np.full(h * w, -1, dtype=np.int32)
    _rasterize_into(camera_triangles, K, shape, depth, owner, blocking=False)
    if occluder is not None:
        # Share the z-buffer, but never give a blocker a texture face ID.
        _rasterize_into(occluder, K, shape, depth, owner, blocking=True)
        # Exclude blocked bilinear taps, including ties at coincident surfaces.
        depth[owner < 0] = 0
    return depth.reshape(shape), owner.reshape(shape)


def _rasterize_into(camera_triangles, K, shape, depth, owner, *, blocking):
    h, w = shape
    triangles, ids = _clip(camera_triangles)
    projected = triangles @ K.T
    xy = projected[:, :, :2] / projected[:, :, 2:]
    lo = np.ceil(np.clip(xy.min(1), 0, [w, h])).astype(int)
    hi = np.floor(np.clip(xy.max(1), -1, [w - 1, h - 1])).astype(int)
    size = np.maximum(0, hi - lo + 1)
    a = xy[:, 0]
    b, c = xy[:, 1] - a, xy[:, 2] - a
    area = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    # Traverse clipped bounding boxes in chunks, even for full-screen faces.
    ends = np.cumsum(np.prod(size, axis=1) * (np.abs(area) > 1e-9))
    starts = np.r_[0, ends[:-1]]
    inv_z = 1. / triangles[:, :, 2]
    batch = 131_072
    for start in range(0, int(ends[-1]) if len(ends) else 0, batch):
        index = np.arange(start, min(start + batch, ends[-1]))
        face = np.searchsorted(ends, index, side="right")
        dy, dx = np.divmod(index - starts[face], size[face, 0])
        x, y = lo[face, 0] + dx, lo[face, 1] + dy
        u, v = x - a[face, 0], y - a[face, 1]
        s = (u * c[face, 1] - v * c[face, 0]) / area[face]
        t = (v * b[face, 0] - u * b[face, 1]) / area[face]
        keep = (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)
        p = (y * w + x)[keep]
        face, s, t = face[keep], s[keep], t[keep]
        d = inv_z[face, 0] * (1 - s - t) + inv_z[face, 1] * s + inv_z[face, 2] * t
        np.maximum.at(depth, p, d)
        nearest = d == depth[p]
        owner[p[nearest]] = -1 if blocking else ids[face[nearest]]


def _layout(count):
    # Separate islands and duplicate their boundary texels into the gutter.
    # Normalized OBJ UVs refer to texel centres with V increasing upwards.
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    side = min(128, max(9, 1024 // cols))
    row, col = np.divmod(np.arange(count), cols)
    offsets = np.column_stack((col, row)) * side
    corners = np.array([[1, 1], [side - 2, 1], [1, side - 2]])
    uv = (offsets[:, None, :] + corners + .5) / [cols * side, rows * side]
    uv[:, :, 1] = 1 - uv[:, :, 1]
    span = side - 3
    y, x = np.clip(np.indices((side, side)).reshape(2, -1) - 1, 0, span)
    # Project each gutter pixel onto the closest point of the triangle.
    # Projecting and looking up only unique samples halves the per-view work.
    excess = np.maximum(x + y - span, 0)
    x -= excess // 2
    y -= excess - excess // 2
    samples, padding = np.unique(y * side + x, return_inverse=True)
    y, x = np.divmod(samples, side)
    weights = np.column_stack([span - x - y, x, y]) / span
    return uv, weights, padding.reshape(-1), rows, cols, side


def _sample(image, mask, inv_buffer, plane, xy):
    """Bilinear interpolation without leaking invalid or foreground pixels."""
    h, w = image.shape[:2]
    finite = np.isfinite(xy).all(axis=2)
    inside = finite & (xy >= 0).all(2) & (xy <= [w - 1, h - 1]).all(2)
    u, v = np.where(inside[..., None], xy, 0).transpose(2, 0, 1)
    x, y = u.astype(int), v.astype(int)
    color = np.zeros((*x.shape, 3))
    weight = np.zeros(x.shape)
    for px, wx in ((x, 1 - (u - x)), (np.minimum(x + 1, w - 1), u - x)):
        for py, wy in ((y, 1 - (v - y)), (np.minimum(y + 1, h - 1), v - y)):
            # 1/z is affine over the projected face. Evaluate it at the exact
            # pixel used for filtering, rather than tolerating a metric offset.
            inv_z = plane[:, 0:1] * px + plane[:, 1:2] * py + plane[:, 2:3]
            surface = inv_buffer[py, px]
            valid = (surface > 0) & (inv_z >= surface * (1 - 1e-6))
            if mask is not None:
                valid &= mask[py, px]
            wgt = wx * wy * valid
            color += image[py, px] * wgt[..., None]
            weight += wgt
    # A silhouette can have just one tap on the surface. Renormalize only
    # supported taps so an empty neighbour cannot paint a hidden face.
    valid = inside & (weight > 1e-6)
    color /= np.maximum(weight[..., None], 1e-6)
    return np.rint(color).clip(0, 255).astype(np.uint8), valid


def bake_texture(vertices, faces, views, *, occluder=None):
    """Return a BGR atlas, OBJ corner UVs and fully observed face flags.

    Each view supplies (uint8 BGR, K, T_MC, valid_mask or None). The optional
    occluder=(vertices, faces) is a second mesh in the same map frame. It
    blocks rays without receiving UVs or requiring any sensor depth.
    Unknown texels stay neutral. A partial face does not count as full coverage.
    """
    vertices, faces, normals = _mesh(vertices, faces)
    if occluder is not None:
        if not isinstance(occluder, (tuple, list)) or len(occluder) != 2:
            raise ValueError("expected occluder=(vertices, faces)")
        block_vertices, block_faces, _ = _mesh(*occluder)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    uv, weights, padding, rows, cols, side = _layout(len(faces))
    tiles = np.full((rows * cols, len(weights), 3), _UNKNOWN_BGR, np.uint8)
    quality = np.zeros((len(faces), len(weights)), np.float32)
    batch = max(1, 65536 // len(weights))
    for image, K, pose, mask in views:
        image = np.asarray(image)
        if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
                or min(image.shape[:2]) < 2):
            raise ValueError("expected a BGR uint8 image")
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape != image.shape[:2] or mask.dtype != np.bool_:
                raise ValueError("expected a boolean pixel mask matching the image")
        K, R, eye = _camera(K, pose)
        if mask is not None and not mask.any():
            continue
        triangles = ((vertices - eye) @ R)[faces]
        center = triangles.mean(axis=1)
        n = normals @ R
        offset = np.einsum("ij,ij->i", center, n)
        facing = (offset < -1e-9) & (triangles[:, :, 2].max(1) >= _NEAR)
        if not facing.any():
            continue
        blockers = None if occluder is None else ((block_vertices - eye) @ R)[block_faces]
        depth, owner = _rasterize(triangles, K, image.shape[:2], occluder=blockers)
        visible = np.bincount(owner[owner >= 0], minlength=len(faces)) > 0
        # Prefer a sharp, close, head-on view. Never average different frames
        # at an edge: misregistration would yield a doubled texture.
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        response = cv2.Laplacian(grey, cv2.CV_32F)
        if mask is not None:
            # High-contrast decals on the arm must not change view selection.
            response = response[patch_support(mask, grey.shape, 1)]
        contrast = response.std() if response.size else 0.
        sharpness = 1 + .25 * contrast / (contrast + 10)
        score = sharpness * K[0, 0] * K[1, 1] * (-offset) / np.maximum(
            np.linalg.norm(center, axis=1), _NEAR) ** 3
        candidates = np.flatnonzero(facing & visible & (score > quality.min(1)))
        inv_K = np.linalg.inv(K)
        for begin in range(0, len(candidates), batch):
            ids = candidates[begin:begin + batch]
            camera = weights @ triangles[ids]
            projection = camera @ K.T
            xy = projection[:, :, :2] / np.maximum(projection[:, :, 2:], _NEAR)
            plane = (n[ids] @ inv_K) / offset[ids, None]
            color, valid = _sample(image, mask, depth, plane, xy)
            valid &= camera[:, :, 2] >= _NEAR
            valid &= score[ids, None] > quality[ids]
            i, j = np.nonzero(valid)
            tiles[ids[i], j] = color[i, j]
            quality[ids[i], j] = score[ids[i]]
    atlas = tiles[:, padding].reshape(rows, cols, side, side, 3).transpose(0, 2, 1, 3, 4)
    observed = (quality[:, (weights > 0).all(1)] > 0).all(1)
    return atlas.reshape(rows * side, cols * side, 3), uv, observed


def _texture(atlas_bgr, uv, count):
    image, uv = np.asarray(atlas_bgr), np.asarray(uv, dtype=float)
    if (image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8
            or not 1 <= min(image.shape[:2]) or max(image.shape[:2]) > _MAX_SIDE
            or uv.shape != (count, 3, 2) or not np.isfinite(uv).all()
            or np.any(uv < 0) or np.any(uv > 1)):
        raise ValueError("invalid atlas or OBJ corner UVs")
    return image, uv


def render_texture(vertices, faces, atlas_bgr, uv, observed, K, T_MC, shape, *, return_inverse_depth=False):
    """Render BGR, a valid-colour mask and optionally the geometric reciprocal depth.

    Unknown colours and back faces still occlude other surfaces. A ray that
    hits no geometry has zero reciprocal depth.
    """
    vertices, faces, normals = _mesh(vertices, faces)
    atlas, uv = _texture(atlas_bgr, uv, len(faces))
    observed = np.asarray(observed)
    h, w = shape
    if (observed.shape != (len(faces),) or observed.dtype != np.bool_
            or not 1 <= min(h, w) or max(h, w) > _MAX_SIDE):
        raise ValueError("invalid face mask or output shape")
    K, R, eye = _camera(K, T_MC)
    triangles = ((vertices - eye) @ R)[faces]
    depth, owner = _rasterize(triangles, K, shape)
    facing = np.einsum("ij,ij->i", normals @ R, triangles[:, 0]) < 0
    valid = (owner >= 0) & (observed & facing)[owner]
    y, x = np.nonzero(valid)
    out = np.full((h, w, 3), _UNKNOWN_BGR, np.uint8)
    inv_K = np.linalg.inv(K)
    # Reconstruct the 3-D hit before computing barycentrics. A 2-D affine
    # warp is visibly wrong for tilted walls and wide-angle views.
    for begin in range(0, len(x), 65536):
        u, v = x[begin:begin + 65536], y[begin:begin + 65536]
        hit = np.column_stack([u, v, np.ones(len(u))]) @ inv_K.T / depth[v, u, None]
        ids = owner[v, u]
        a, b, c = triangles[ids].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.sum(normal**2, axis=1)[:, None]
        s = np.einsum("ij,ij->i", np.cross(hit - a, c - a), normal)
        t = np.einsum("ij,ij->i", np.cross(b - a, hit - a), normal)
        coords = np.einsum("ij,ijk->ik", np.column_stack([1 - s - t, s, t]), uv[ids])
        coords[:, 1] = 1 - coords[:, 1]
        # Keep remap dimensions under OpenCV's signed-short limit.
        pixel = (coords * atlas.shape[1::-1] - .5).astype(np.float32)
        for start in range(0, len(pixel), 16_384):
            region = slice(start, start + 16_384)
            out[v[region], u[region]] = cv2.remap(
                atlas, pixel[region, None, :], None, cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE)[:, 0]
    return (out, valid, depth) if return_inverse_depth else (out, valid)


def write_textured_obj(directory, vertices, faces, atlas_bgr, uv):
    """Write only the three fixed visual files into a fresh bundle staging area."""
    vertices, faces, _ = _mesh(vertices, faces)
    atlas, uv = _texture(atlas_bgr, uv, len(faces))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ok, png = cv2.imencode(".png", atlas)
    if not ok:
        raise ValueError("could not encode texture")
    with (directory / "atlas_000.png").open("xb") as stream:
        stream.write(png.tobytes())
    with (directory / "environment.mtl").open("x", encoding="ascii", newline="\n") as stream:
        stream.write("newmtl environment\nKd 1 1 1\nmap_Kd atlas_000.png\n")
    obj = directory / "environment.obj"
    with obj.open("x", encoding="ascii", newline="\n") as stream:
        stream.write("mtllib environment.mtl\n")
        for x, y, z in vertices:
            stream.write(f"v {x:.12g} {y:.12g} {z:.12g}\n")
        for u, v in uv.reshape(-1, 2):
            stream.write(f"vt {u:.10g} {v:.10g}\n")
        stream.write("usemtl environment\n")
        for i, (a, b, c) in enumerate(faces.astype(np.int64) + 1):
            stream.write(f"f {a}/{3*i+1} {b}/{3*i+2} {c}/{3*i+3}\n")
    return obj
