"""Static textured environments and optional wrist visuals. File validation only."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import zlib

import numpy as np

from .scene_artifact import (
    MAX_FACES, MAX_MESH_BYTES, MAX_VERTICES, identifier, regular_file, validate_obj,
)


ENVIRONMENT_SCHEMA = 2
INSPECTION_SCHEMA = 3
# One independent Genesis distance grid per connected collision shell.
# This limit affects loading, not preservation of a full-resolution bundle.
MAX_COLLISION_SHELLS = 64
MATERIAL = b"newmtl environment\nKd 1 1 1\nmap_Kd atlas_000.png\n"
# No extension-based lookup, URI, embedded path or arbitrary sidecar.
FILES = {
    "visual": ("visual/environment.obj", 32 << 20),
    "material": ("visual/environment.mtl", len(MATERIAL)),
    "atlas": ("visual/atlas_000.png", 52 << 20),
    "collision": ("collision/environment.obj", MAX_MESH_BYTES),
    "observed": ("metadata/observed.u8", MAX_FACES),
    "trajectory": ("metadata/trajectory.json", 8 << 20),
}
INSPECTION_FILES = {
    "inspection_visual": ("inspection/environment.obj", FILES["visual"][1]),
    "inspection_material": ("inspection/environment.mtl", len(MATERIAL)),
    "inspection_atlas": ("inspection/atlas_000.png", FILES["atlas"][1]),
    "inspection_observed": ("inspection/observed.u8", MAX_FACES),
}
_FIELDS = {"schema_version", "scene_id", "frame_id", "units", "axes", "files",
           "world_from_map", "alignment", "map_revision", "sensor", "calibration_id",
           "collision_thickness_m"}
_INSPECTION_DIGESTS = {"sensor_digest", "report_sha256", "estimate_sha256", "rays_sha256"}


def _parse(data, fields=None):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate environment field")
        return obj

    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    except RecursionError as e:
        raise ValueError("invalid environment nesting") from e
    if not isinstance(raw, dict) or (fields is not None and set(raw) != fields):
        raise ValueError("invalid environment fields")
    return raw


def _file_roles(raw):
    version = raw.get("schema_version")
    if type(version) is not int or version not in (ENVIRONMENT_SCHEMA, INSPECTION_SCHEMA):
        raise ValueError("unsupported environment schema")
    if version == ENVIRONMENT_SCHEMA:
        if set(raw) != _FIELDS:
            raise ValueError("invalid environment fields")
        return FILES
    if set(raw) != _FIELDS | {"inspection"} or raw["sensor"] != "lidar":
        raise ValueError("inspection requires a LiDAR environment")
    info = raw["inspection"]
    if (not isinstance(info, dict) or set(info) != _INSPECTION_DIGESTS | {"mode"}
            or info["mode"] not in ("rgbd", "stereo")
            or any(not isinstance(info[key], str) or not re.fullmatch("[0-9a-f]{64}", info[key])
                   for key in _INSPECTION_DIGESTS)):
        raise ValueError("invalid inspection provenance")
    return FILES | INSPECTION_FILES


def _numeric(values, depth=3):
    if isinstance(values, list):
        return depth > 0 and all(_numeric(x, depth - 1) for x in values)
    return type(values) in (int, float) and -1e15 < values < 1e15


def _poses(values, count):
    if not _numeric(values):
        raise ValueError("expected finite numeric transform")
    poses = np.asarray(values, dtype=float)
    if poses.shape != (count, 4, 4):
        raise ValueError("invalid transform dimensions")
    R = poses[:, :3, :3]
    if (not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-7, rtol=0)
            or not np.allclose(R.transpose(0, 2, 1) @ R, np.eye(3), atol=1e-5, rtol=0)
            or np.any(np.linalg.det(R) < 0)):
        raise ValueError("expected rigid transform")


def _trajectory(data):
    raw = _parse(data, {"world_from_body", "world_from_camera", "timestamps"})
    body = raw["world_from_body"]
    if not isinstance(body, list) or not 1 <= len(body) <= 50_000:
        raise ValueError("invalid trajectory length")
    _poses(body, len(body))
    if raw["world_from_camera"] is not None:
        _poses(raw["world_from_camera"], len(body))
    stamps = raw["timestamps"]
    if stamps is not None and (not _numeric(stamps) or np.shape(stamps) != (len(body),)
                               or np.any(np.diff(stamps) <= 0)):
        raise ValueError("expected increasing trajectory timestamps")


def _png(data):
    """Allow the writer's RGB8 format only. Bound inflation before any renderer."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("invalid atlas PNG")
    offset = 8
    packed = bytearray()
    expected = 0
    while offset + 12 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 8 + size
        if end + 4 > len(data) or zlib.crc32(data[offset+4:end]) != int.from_bytes(data[end:end+4], "big"):
            raise ValueError("invalid atlas PNG chunk")
        chunk = data[offset+8:end]
        if offset == 8 and kind == b"IHDR" and size == 13:
            w, h = struct.unpack_from(">II", chunk)
            if not 1 <= w <= 4096 or not 1 <= h <= 4096 or chunk[8:] != bytes([8, 2, 0, 0, 0]):
                raise ValueError("invalid atlas dimensions or format")
            expected = h * (3 * w + 1)
        elif expected and kind == b"IDAT":
            packed.extend(chunk)
        elif kind == b"IEND" and not size and packed and end + 4 == len(data):
            break
        else:
            raise ValueError("unsupported atlas PNG chunk")
        offset = end + 4
    else:
        raise ValueError("missing atlas PNG end")
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(packed, expected + 1)
    except zlib.error as e:
        raise ValueError("invalid atlas compression") from e
    if (len(raw) != expected or not decoder.eof or decoder.unused_data
            or max(raw[::3*w + 1]) > 4):
        raise ValueError("invalid decoded atlas")


_NUMBER = re.compile(rb"-?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?")
_FACE = re.compile(rb"([1-9][0-9]{0,5})/([1-9][0-9]{0,5})")


def _visual(data):
    """Parse only v, vt, f v/vt and the unique fixed material binding."""
    if not data.startswith(b"mtllib environment.mtl\n"):
        raise ValueError("invalid visual material reference")
    geometry = bytearray()
    material = False
    count = 0
    uv = []
    stream = BytesIO(data)
    stream.readline()
    for line in stream:
        if len(line) > 256 or not line.endswith(b"\n"):
            raise ValueError("visual OBJ line exceeds budget")
        line = line[:-1]
        tag, *fields = line.split(b" ")
        if tag == b"v" and not uv and not material and len(fields) == 3:
            if not all(_NUMBER.fullmatch(x) for x in fields):
                raise ValueError("invalid vertex")
            geometry.extend(line + b"\n")
        elif tag == b"vt" and not material and len(fields) == 2:
            if not all(_NUMBER.fullmatch(x) and 0 <= float(x) <= 1 for x in fields):
                raise ValueError("invalid normalized UV")
            uv.append(tuple(map(float, fields)))
            if len(uv) > MAX_FACES * 3:
                raise ValueError("too many texture coordinates")
        elif not material and line == b"usemtl environment":
            material = True
        elif material and tag == b"f" and len(fields) == 3:
            geometry.extend(b"f")
            for j, field in enumerate(fields):
                pair = _FACE.fullmatch(field)
                if pair is None or int(pair[2]) != 3 * count + j + 1:
                    raise ValueError("invalid visual corner index")
                geometry.extend(b" " + pair[1])
            geometry.extend(b"\n")
            count += 1
        else:
            raise ValueError("unsupported visual OBJ record")
    if not count or len(uv) != 3 * count:
        raise ValueError("missing visual UVs or triangles")
    p = np.asarray(uv).reshape(-1, 3, 2)
    ab, ac = (p[:, 1:] - p[:, :1]).transpose(1, 0, 2)
    if np.any(np.abs(ab[:, 0]*ac[:, 1] - ab[:, 1]*ac[:, 0]) <= 1e-12):
        raise ValueError("degenerate UV triangle")
    return _geometry(bytes(geometry))


def _geometry(data):
    nv, nf = validate_obj(data)
    vertices = np.empty((nv, 3))
    faces = np.empty((nf, 3), np.int64)
    i = j = 0
    for line in BytesIO(data):
        tag, *fields = line.removesuffix(b"\n").split(b" ")
        if tag == b"v" and len(fields) == 3 and all(_NUMBER.fullmatch(x) for x in fields):
            vertices[i] = tuple(map(float, fields))
            i += 1
        elif tag == b"f" and len(fields) == 3 and all(x.isdigit() for x in fields):
            faces[j] = tuple(map(int, fields))
            j += 1
        else:
            raise ValueError("invalid geometry record")
    return vertices, faces - 1


def _collision(data, visual, thickness):
    """Check shell alignment and edge closure, not physical contact suitability."""
    v, f = _geometry(data)
    vertices, faces = visual
    n = len(v) // 2
    m = len(faces)
    if (2*n != len(v) or len(f) < 2*m or f[:m].max() >= n
            or not np.array_equal(v[f[:m]], vertices[faces])
            or not np.array_equal(f[m:2*m], f[:m, ::-1] + n)
            or not np.allclose(np.linalg.norm(v[n:] - v[:n], axis=1), thickness, atol=1e-8)):
        raise ValueError("collision shell differs from the visual surface")
    front = v[f[:m]]
    normals = np.cross(front[:, 1] - front[:, 0], front[:, 2] - front[:, 0])
    shifts = v[f[:m] + n] - front
    if np.any(np.einsum("ij,ikj->ik", normals, shifts) >= 0):
        raise ValueError("collision shell extends in front of the measured surface")
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    forward = np.sort(a * (MAX_VERTICES+1) + b)
    reverse = np.sort(b * (MAX_VERTICES+1) + a)
    if not np.array_equal(forward, reverse) or np.any(np.diff(forward) == 0):
        raise ValueError("collision shell has open, nonmanifold or inconsistent edges")


@dataclass(frozen=True)
class EnvironmentArtifact:
    scene_id: str
    frame_id: str
    revision: str
    visual_file: Path
    collision_file: Path
    atlas_file: Path
    observed_file: Path
    trajectory_file: Path
    calibration_id: str
    sensor: str
    map_revision: int
    inspection_file: Path | None = None

    @classmethod
    def load(cls, manifest, *, expected_frame="world") -> "EnvironmentArtifact":
        path = Path(manifest).expanduser().absolute()
        data = regular_file(path, 32 << 10)
        raw = _parse(data)
        roles = _file_roles(raw)
        if (raw["frame_id"] != expected_frame or expected_frame != "world"
                or raw["units"] != "m" or raw["axes"] != "Z-up"):
            raise ValueError("invalid environment frame/units")
        if (raw["sensor"] not in ("rgbd", "stereo", "lidar")
                or type(raw["map_revision"]) is not int or raw["map_revision"] < 1
                or type(raw["collision_thickness_m"]) not in (float, int)
                or not 0 < raw["collision_thickness_m"] <= 1):
            raise ValueError("invalid environment provenance")
        for key in ("alignment", "calibration_id"):
            if not isinstance(raw[key], str) or not raw[key].strip() or len(raw[key]) > 256:
                raise ValueError(f"invalid {key}")
        identifier(raw["scene_id"])
        _poses([raw["world_from_map"]], 1)
        files = raw["files"]
        if not isinstance(files, dict) or set(files) != set(roles):
            raise ValueError("invalid environment file roles")
        paths = {role: path.parent / name for role, (name, _) in roles.items()}

        def read(role):
            name, limit = roles[role]
            spec = files[role]
            if (not isinstance(spec, dict) or set(spec) != {"path", "bytes", "sha256"}
                    or spec["path"] != name or type(spec["bytes"]) is not int):
                raise ValueError("invalid environment file reference")
            payload = regular_file(paths[role], limit)
            if len(payload) != spec["bytes"] or hashlib.sha256(payload).hexdigest() != spec["sha256"]:
                raise ValueError(f"environment digest or size mismatch: {role}")
            return payload

        def surface(prefix):
            visual = _visual(read(prefix + "visual"))
            if read(prefix + "material") != MATERIAL:
                raise ValueError("invalid environment material")
            _png(read(prefix + "atlas"))
            mask = read(prefix + "observed")
            if len(mask) != len(visual[1]) or max(mask) > 1:
                raise ValueError("invalid face coverage mask")
            return visual

        # Both visuals are already in world coordinates. Only the LiDAR
        # surface is paired with a collision shell in an inspection bundle.
        base = surface("")
        _collision(read("collision"), base, raw["collision_thickness_m"])
        _trajectory(read("trajectory"))
        if "inspection" in raw:
            surface("inspection_")
        return cls(raw["scene_id"], raw["frame_id"], hashlib.sha256(data).hexdigest(),
                   paths["visual"], paths["collision"], paths["atlas"], paths["observed"],
                   paths["trajectory"], raw["calibration_id"], raw["sensor"], raw["map_revision"],
                   paths.get("inspection_visual"))
