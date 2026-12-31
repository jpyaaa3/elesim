"""Publish final SLAM geometry, calibrated poses and UV texture as one revision."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from elesim_protocol.environment_artifact import (
    ENVIRONMENT_SCHEMA, FILES, INSPECTION_FILES, INSPECTION_SCHEMA, MAX_COLLISION_SHELLS,
    EnvironmentArtifact,
)
from elesim_protocol.scene_artifact import MAX_FACES, MAX_VERTICES
from .texture import write_textured_obj


def _sheet_edges(v, f):
    """Identify shared edges that the collision shell can weld in world axes."""
    p = v[f]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    axis = np.argmax(np.abs(normal), axis=1)
    sign = np.sign(normal[np.arange(len(f)), axis]).astype(int)
    group = axis * 2 + (sign > 0)
    # Each corner initially owns its own vertex. Weld the ends of a shared
    # edge only when exactly two faces traverse it in opposite directions.
    next_corner = np.arange(f.size).reshape(-1, 3)[:, [1, 2, 0]].ravel()
    a = f.ravel()
    b = a[next_corner]
    key = (group.repeat(3) * len(v) + np.minimum(a, b)) * len(v) + np.maximum(a, b)
    order = key.argsort(kind="stable")
    start, count = np.unique(key[order], return_index=True, return_counts=True)[1:]
    first = start[count == 2]
    i, j = order[first], order[first+1]
    opposite = a[i] == b[j]
    i, j = i[opposite], j[opposite]
    return axis, sign, next_corner, i, j


def filter_patches(vertices, faces, world_from_map, min_area_m2):
    """Optionally discard entire small sheets before baking either representation.

    Each sheet is measured in m², irrespective of sampling density. Removing
    fragments creates unknown space. Never connect or fill neighbouring gaps.
    """
    if type(min_area_m2) not in (float, int) or not np.isfinite(min_area_m2) or min_area_m2 < 0:
        raise ValueError('expected a nonnegative minimum patch area')
    transform = np.asarray(world_from_map, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError('expected a finite world_from_map matrix')
    world = vertices @ transform[:3, :3].T + transform[:3, 3]
    _, _, _, i, j = _sheet_edges(world, faces)
    graph = coo_matrix((np.ones(len(i), bool), (i//3, j//3)), shape=(len(faces), len(faces)))
    n, labels = connected_components(graph, directed=False)
    a, b, c = world[faces].transpose(1, 0, 2)
    area = .5 * np.linalg.norm(np.cross(b-a, c-a), axis=1)
    total = np.bincount(labels, weights=area)
    valid = total >= min_area_m2
    keep = valid[labels]
    if not keep.any():
        raise ValueError('all surface patches below minimum area')
    report = dict(min_area_m2=min_area_m2, input_patches=int(n), kept_patches=int(valid.sum()),
                  omitted_faces=int((~keep).sum()), omitted_area_m2=float(total[~valid].sum()))
    if keep.all() and n > MAX_COLLISION_SHELLS:
        # Preview a second, optional export. Keep ties together. Round the
        # threshold up to the next 10 cm², never to a fraction of a face.
        largest_discard = np.partition(total, n - MAX_COLLISION_SHELLS - 1)[n - MAX_COLLISION_SHELLS - 1]
        threshold = (np.floor(largest_discard * 1000.) + 1.) / 1000.
        remove = total < threshold
        if 0 < (~remove).sum() <= MAX_COLLISION_SHELLS:
            report["retry"] = dict(min_area_m2=float(threshold), kept_patches=int((~remove).sum()),
                                   omitted_patches=int(remove.sum()), omitted_area_m2=float(total[remove].sum()))
    if keep.all():
        return (vertices, faces), report
    used, indices = np.unique(faces[keep], return_inverse=True)
    return (vertices[used], indices.reshape(-1, 3)), report


def _collision_proxy(v, f, thickness):
    """Back each observed triangle with a thin prism, joining compatible edges.

    Keep the measured front surface exactly. Extrude along its dominant signed
    axis, away from the observer. Incompatible sheets and single-vertex contacts
    keep separate corner IDs, avoiding spurious bridges across gaps.
    """
    axis, sign, next_corner, i, j = _sheet_edges(v, f)
    a = f.ravel()
    src, dst = np.r_[i, next_corner[i]], np.r_[next_corner[j], j]
    links = coo_matrix((np.ones(len(src), bool), (src, dst)), shape=(f.size, f.size))
    n, corner = connected_components(links, directed=False)
    boundary = np.ones(f.size, dtype=bool)
    boundary[i] = boundary[j] = False
    if 2*n > MAX_VERTICES or 2*(len(f) + boundary.sum()) > MAX_FACES:
        raise ValueError("collision shell exceeds budget; tile map or increase surface voxel_m")
    first = np.unique(corner, return_index=True)[1]
    top = v[a[first]]
    shift = np.eye(3)[axis[first // 3]] * sign[first // 3, None] * thickness
    front = corner.reshape(-1, 3)
    s, t = corner[boundary], corner[next_corner[boundary]]
    sides = np.vstack((np.column_stack((t, s, s+n)), np.column_stack((t, s+n, t+n))))
    return np.vstack((top, top-shift)), np.vstack((front, front[:, ::-1]+n, sides))


def _write_collision(path, vertices, faces, thickness):
    shell, tris = _collision_proxy(vertices, faces, thickness)
    with path.open("x", encoding="ascii", newline="\n") as stream:
        for x, y, z in shell:
            stream.write(f"v {x:.12g} {y:.12g} {z:.12g}\n")
        for a, b, c in tris + 1:
            stream.write(f"f {a} {b} {c}\n")


def _json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
                    encoding="utf-8")


@dataclass(frozen=True)
class InspectionMesh:
    """A visual-only supplement in the same map axes as the primary mesh."""

    vertices: np.ndarray
    faces: np.ndarray
    atlas_bgr: np.ndarray
    uv: np.ndarray
    observed: np.ndarray
    provenance: dict


def export_environment(directory, vertices, faces, atlas_bgr, uv, observed, *,
                       world_from_map, trajectory, calibration_id, camera_trajectory=None,
                       timestamps=None, sensor="rgbd", scene_id="environment", map_revision=1,
                       alignment="explicit", thickness_m=.01, inspection: InspectionMesh | None = None):
    """Export map-frame vertices and N×4×4 poses, applying T_WM exactly once.

    Returns the published scene.json path. Callers must provide the map origin
    and gravity alignment. A closed proxy is not a certification of foot contact.
    """
    destination = Path(directory).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("environment revisions are immutable")
    if any(parent.is_symlink() for parent in destination.parents):
        raise ValueError("environment output has a symlink ancestor")
    transform = np.asarray(world_from_map, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("expected a finite world_from_map matrix")
    v = np.asarray(vertices, dtype=float)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("expected map vertices")
    world = v @ transform[:3, :3].T + transform[:3, 3]
    f, observed = np.asarray(faces), np.asarray(observed)
    if f.ndim != 2 or observed.dtype != np.bool_ or observed.shape != (len(f),):
        raise ValueError("expected a boolean coverage flag for each face")
    if type(thickness_m) not in (float, int) or not 0 < thickness_m <= 1:
        raise ValueError("expected a positive shell thickness of at most one metre")

    def poses(values):
        poses = np.asarray(values, dtype=float)
        if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not 1 <= len(poses) <= 50_000:
            raise ValueError("invalid trajectory dimensions")
        return (transform @ poses).tolist()

    path_data = {
        "world_from_body": poses(trajectory),
        "world_from_camera": None if camera_trajectory is None else poses(camera_trajectory),
        "timestamps": None if timestamps is None else np.asarray(timestamps).tolist(),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".environment-", dir=destination.parent) as temp:
        stage = Path(temp)
        write_textured_obj(stage / "visual", world, f, atlas_bgr, uv)
        (stage / "collision").mkdir()
        _write_collision(stage / "collision/environment.obj", world, f.astype(np.int64), thickness_m)
        (stage / "metadata").mkdir()
        (stage / "metadata/observed.u8").write_bytes(observed.astype(np.uint8).tobytes())
        _json(stage / "metadata/trajectory.json", path_data)
        roles = FILES
        if inspection is not None:
            if (sensor != "lidar" or inspection.observed.dtype != np.bool_
                    or inspection.observed.shape != (len(inspection.faces),)):
                raise ValueError("expected a LiDAR parent and one inspection flag per face")
            layer = stage / "inspection"
            extra = inspection.vertices @ transform[:3, :3].T + transform[:3, 3]
            write_textured_obj(layer, extra, inspection.faces, inspection.atlas_bgr, inspection.uv)
            (layer / "observed.u8").write_bytes(inspection.observed.astype(np.uint8).tobytes())
            roles = FILES | INSPECTION_FILES
        files = {}
        for role, (name, limit) in roles.items():
            path = stage / name
            size = path.stat().st_size
            if size > limit:
                raise ValueError(f"environment {role} exceeds file budget")
            files[role] = dict(path=name, bytes=size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        manifest = dict(schema_version=ENVIRONMENT_SCHEMA, scene_id=scene_id, frame_id="world",
                        axes="Z-up", units="m", files=files, world_from_map=transform.tolist(),
                        alignment=alignment, map_revision=map_revision, sensor=sensor,
                        calibration_id=calibration_id, collision_thickness_m=thickness_m)
        if inspection is not None:
            manifest.update(schema_version=INSPECTION_SCHEMA, inspection=inspection.provenance)
        _json(stage / "scene.json", manifest)
        EnvironmentArtifact.load(stage / "scene.json")
        # Sibling staging guarantees one filesystem. A published revision is
        # nonempty, so a racing second rename cannot replace the first.
        stage.rename(destination)
    return destination / "scene.json"
