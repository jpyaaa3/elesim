"""Reconstruct a textured environment from a sensor recording and its Pilot replay."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

from elesim_protocol.scene_artifact import regular_file
from ..vision.floor_calibration import camera_transform
from .export import export_environment, filter_patches
from .recording import read_recording
from .surface import build_surface
from .texture import bake_texture, render_texture


@dataclass(frozen=True)
class BodyPhoto:
    """Rectified front RGB matched to a tracked scan, with optical axes in body coordinates."""

    seq: int
    bgr: np.ndarray
    K: np.ndarray
    body_from_camera: np.ndarray
    valid: np.ndarray

    def view(self, sequence, bodies):
        matches = np.flatnonzero(sequence == self.seq)
        if len(matches) != 1:
            raise ValueError("front photo requires one tracked body pose")
        return self.bgr, self.K, bodies[matches[0]] @ self.body_from_camera, self.valid

    def metadata(self):
        return dict(seq=int(self.seq), K=self.K.tolist(), body_from_camera=self.body_from_camera.tolist(),
                    size=list(self.bgr.shape[:2][::-1]), bgr_sha256=sha256(self.bgr.tobytes()).hexdigest(),
                    mask_sha256=sha256(self.valid.tobytes()).hexdigest())


def _archive(directory, name, fields, hashes):
    data = regular_file(directory / name, 64 << 20)
    hashes[name] = sha256(data).hexdigest()
    arrays = []
    with ZipFile(BytesIO(data)) as archive:
        entries = archive.infolist()
        if (len(entries) > 16 or len(set(archive.namelist())) != len(entries)
                or sum(f.file_size for f in entries) > 64 << 20):
            raise ValueError("invalid replay archive size")
        if ("camera_seq.npy" in archive.namelist()) != ("camera_seq" in fields):
            raise ValueError("camera sequence and replay summary disagree")
        for key in fields:
            member = key + ".npy"
            if member not in archive.namelist():
                raise ValueError("missing replay fields")
            # Replay writes small numeric NPY 1.0 members. Validate the declared
            # shape against actual bytes before allocating any array by shape.
            data = archive.read(member)
            stream = BytesIO(data)
            if np.lib.format.read_magic(stream) != (1, 0):
                raise ValueError("unexpected replay array format")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            empty = (key == "cameras" and shape == (0, 4, 4)) or (key == "camera_seq" and shape == (0,))
            if (dtype.kind not in "fiu" or not 1 <= len(shape) <= 3 or (min(shape) <= 0 and not empty)
                    or math.prod(shape) * dtype.itemsize != len(data) - stream.tell()):
                raise ValueError("invalid replay array dimensions")
            array = np.frombuffer(data, dtype, offset=stream.tell()).reshape(
                shape, order="F" if fortran else "C")
            if not np.isfinite(array).all():
                raise ValueError("invalid replay array")
            arrays.append(array)
    return arrays


def _estimates(directory, report, hashes, *, surface=False):
    """Index optimized optical poses by body row, never by compacted image order."""
    fields = ["seq", "bodies", "cameras"]
    if "camera_nodes" in report:
        fields.append("camera_seq")
    if surface:
        fields.append("points")
    seq, bodies, poses, *extra = _archive(directory, "estimate.npz", fields, hashes)
    n = seq.size
    if (not 1 <= n <= 5000 or report["tracked"] != n or seq.dtype.kind not in "iu"
            or seq.shape != (n,) or np.any(seq[1:] <= seq[:-1]) or seq[0] < 0
            or bodies.shape != (n, 4, 4)):
        raise ValueError("inconsistent replay dimensions or order")
    camera_seq = seq
    if "camera_nodes" in report:
        count = report["camera_nodes"]
        camera_seq = extra.pop(0)
        if (report["mode"] != "lidar" or type(count) is not int or not 0 <= count < n
                or camera_seq.dtype.kind not in "iu" or camera_seq.shape != (count,)
                or np.any(camera_seq[1:] <= camera_seq[:-1])):
            raise ValueError("invalid partial camera sequence")
    rows = {int(key): i for i, key in enumerate(seq)}
    if poses.shape != (len(camera_seq), 4, 4) or any(int(key) not in rows for key in camera_seq):
        raise ValueError("camera poses do not match tracked sequences")
    for pose in bodies:
        camera_transform(pose)
    cameras = {rows[int(key)]: camera_transform(pose) for key, pose in zip(camera_seq, poses)}
    return seq, bodies, cameras, extra[0] if surface else None


def _paired(frames, seq, timestamps, cameras):
    """Consume even untracked frames so recording digest checks cannot be skipped."""
    i = 0
    for frame in frames:
        if i < len(seq) and frame.seq == int(seq[i]):
            if frame.stamp != timestamps[i]:
                raise ValueError("replay timestamp does not match the recording")
            if (i in cameras) != (frame.q is not None):
                raise ValueError("camera sequence does not match measured arm positions")
            yield i, frame
            i += 1
    if i != len(seq):
        raise ValueError("missing tracked sequence in recording")


def _has_photo(frame):
    """Old sessions use one timestamp. Explicit image times must agree within 10 ms."""
    stamp = frame.image_stamp
    return (frame.bgr is not None and frame.K is not None and frame.q is not None
            and (stamp is None or frame.stamp - .010 <= stamp <= frame.stamp + .010))


class _TextureErrors:
    def __init__(self, directory, prefix, examples):
        self.directory, self.prefix, self.examples = directory, prefix, examples
        self.rows = []
        self.total = self.pixels = self.error = self.squared = 0

    def add(self, i, frame, rendered, valid):
        image = frame.bgr
        if frame.valid_mask is not None:
            # Keep the full image denominator and the original held-out split.
            valid = valid & frame.valid_mask
        diff = cv2.absdiff(image, rendered)
        values = diff[valid].astype(np.float64)
        n = len(values)
        self.total += valid.size
        self.pixels += n
        self.error += values.sum()
        self.squared += (values ** 2).sum()
        diff[~valid] = 127
        name = None
        if i in self.examples:
            name = f"{self.prefix}comparison-{frame.seq}.png"
            if not cv2.imwrite(str(self.directory / name), np.hstack([image, rendered, diff])):
                raise OSError("failed to save comparison")
        self.rows.append(dict(seq=frame.seq, pixels=valid.size, compared=n, comparison=name,
                              mae_bgr=float(values.mean()) if n else None))

    def summary(self):
        return dict(views=self.rows, pixels=self.total, compared=self.pixels,
                    fraction=self.pixels / self.total if self.total else None,
                    mae_bgr=self.error / (3*self.pixels) if self.pixels else None,
                    rmse_bgr=float(np.sqrt(self.squared / (3*self.pixels))) if self.pixels else None)


def _evaluate(directory, pairs, held, cameras, mesh, texture, inspection):
    """Score the same unused photographs for the primary and combined scenes."""
    indices = np.flatnonzero(held)
    examples = set(indices[np.linspace(0, len(indices)-1, min(len(indices), 12), dtype=int)])
    primary = _TextureErrors(directory, "", examples)
    combined = _TextureErrors(directory, "combined-", examples) if inspection is not None else None
    for i, frame in pairs:
        if not held[i]:
            continue
        camera = frame.K, cameras[i], frame.bgr.shape[:2]
        rgb, valid, depth = render_texture(*mesh, *texture, *camera, return_inverse_depth=True)
        primary.add(i, frame, rgb, valid)
        if combined is not None:
            extra, visible, z = render_texture(
                inspection.vertices, inspection.faces, inspection.atlas_bgr, inspection.uv,
                inspection.observed, *camera, return_inverse_depth=True)
            # Preserve the primary surface at equal depth. Even an unpainted
            # foreground blocks the more distant colour in the comparison.
            nearer = z > depth
            rgb[nearer], valid[nearer] = extra[nearer], visible[nearer]
            combined.add(i, frame, rgb, valid)
    return primary.summary(), combined.summary() if combined is not None else None


def reconstruct(sensors, result, output, *, world_from_map, surface_voxel=.10,
                view_stride=1, hold_out=5, alignment="explicit", collision_thickness=.01,
                min_patch_area=0., expected_inputs=None, expected_patches=None, inspection=None,
                optional_inspection=False, smooth_ground=False, wrist_gaps=False,
                body_photo: BodyPhoto | None = None):
    """Build a new bundle and evaluate every kth tracked RGB image (0 disables)."""
    started = perf_counter()
    if (type(view_stride) is not int or view_stride < 1 or type(hold_out) is not int
            or (hold_out != 0 and hold_out < 2)):
        raise ValueError("expected a positive view stride and holdout 0 or >=2")
    if type(collision_thickness) not in (float, int) or not 0 < collision_thickness <= 1:
        raise ValueError("expected a positive shell thickness of at most one metre")
    output = Path(output).expanduser().absolute()
    if output.is_symlink() or output.exists():
        raise FileExistsError("reconstruction output must be new")
    if any(path.is_symlink() for path in output.parents) or output.is_relative_to(Path(sensors).absolute()):
        raise ValueError("invalid output location")
    inputs = Path(result).expanduser().absolute()
    meta, frames = read_recording(sensors)
    raw = regular_file(inputs / "report.json", 4 << 20)
    report = json.loads(raw)
    if report["sensor_digest"] != meta["sha256"] or report["frames"] != meta["count"]:
        raise ValueError("sensor digest or frame count differs from replay")
    mode = report["mode"]
    if body_photo is not None and mode != "lidar":
        raise ValueError("front texture requires a LiDAR map")
    if smooth_ground:
        placement = np.asarray(world_from_map, dtype=float)
        if (mode != "lidar" or placement.shape != (4, 4) or not np.allclose(
                placement[:3, 2], [0., 0., 1.], atol=1e-8, rtol=0)):
            raise ValueError("ground smoothing requires a Z-up LiDAR map with yaw-only placement")
    if wrist_gaps and inspection != "rgbd":
        raise ValueError("wrist gaps require RGB-D inspection")
    if inspection is not None and mode != "lidar":
        raise ValueError("inspection requires a LiDAR parent")
    channel = {"rgbd": "depth_m", "stereo": "right_bgr", "lidar": "lidar", "fixed": "depth_m"}
    if mode not in channel or channel[mode] not in meta["channels"]:
        raise ValueError("range source unavailable")
    hashes = {"report.json": sha256(raw).hexdigest()}
    seq, bodies, cameras, points = _estimates(inputs, report, hashes, surface=True)
    origins, stamps = _archive(inputs, "rays.npz", ["origins", "timestamps"], hashes)
    if expected_inputs is not None and hashes != expected_inputs:
        raise ValueError("map changed since the collision patch proposal")
    n = seq.size
    if (stamps.shape != (n,) or points.shape != (report["points"], 3) or len(points) > 500_000
            or origins.shape != points.shape):
        raise ValueError("inconsistent replay dimensions or order")
    held, selected, available, with_depth = np.zeros((4, n), bool)

    def views():
        if body_photo is not None:
            yield body_photo.view(seq, bodies)
        # Gaps in wrist acquisition do not consume training or holdout slots.
        ordinal = 0
        for i, frame in _paired(frames, seq, stamps, cameras):
            if not _has_photo(frame):
                continue
            available[i] = True
            with_depth[i] = frame.depth_m is not None
            held[i] = bool(hold_out and (ordinal + 1) % hold_out == 0)
            selected[i] = not held[i] and ordinal % view_stride == 0
            ordinal += 1
            if selected[i]:
                yield frame.bgr, frame.K, cameras[i], frame.valid_mask

    mesh = build_surface(points, voxel_m=surface_voxel, sensor_origins=origins)
    mesh, patches = filter_patches(*mesh, world_from_map, min_patch_area)
    if expected_patches is not None:
        actual = dict(min_area_m2=min_patch_area, kept_patches=patches['kept_patches'],
                      omitted_patches=patches['input_patches'] - patches['kept_patches'],
                      omitted_area_m2=patches['omitted_area_m2'])
        if actual != expected_patches:
            raise ValueError("surface differs from the collision patch proposal")
    if smooth_ground:
        from .ground import smooth_ground as fit_ground
        mesh, ground_stats = fit_ground(*mesh, points, origins, surface_voxel, placement[:3, :3])
    surface_done = perf_counter()
    atlas, uv, observed = bake_texture(*mesh, views())
    baked = perf_counter()
    extra = None
    if inspection is not None:
        from .inspection import InspectionUnavailable, build_inspection

        # A long LiDAR session can include many colour-only observations.
        # Only the recorded close-up depth views can support the live supplement.
        chosen = selected & with_depth if optional_inspection and inspection == "rgbd" else selected
        try:
            extra, inspection_summary = build_inspection(
                sensors, meta, seq, stamps, bodies, cameras, chosen, mesh, hashes, inspection,
                wrist_gaps=wrist_gaps)
        except InspectionUnavailable as exc:
            if not optional_inspection:
                raise
            inspection_summary = dict(mode=inspection, faces=0, collision=False, reason=str(exc)[:256])
    inspected = perf_counter()
    vertices, faces = mesh
    a, b, c = vertices[faces].transpose(1, 0, 2)
    area = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bake-", dir=output.parent) as temp:
        stage = Path(temp)
        # Bundles store a camera path only when it covers the complete body timeline.
        camera_path = np.stack(list(cameras.values())) if len(cameras) == n else None
        manifest = export_environment(stage / "bundle", *mesh, atlas, uv, observed,
            world_from_map=world_from_map, alignment=alignment, trajectory=bodies,
            camera_trajectory=camera_path, timestamps=stamps, calibration_id=meta["calibration"],
            sensor="rgbd" if mode == "fixed" else mode, thickness_m=collision_thickness,
            inspection=extra)
        exported = perf_counter()
        evaluation = composite = None
        if held.any():
            again, frames = read_recording(sensors)
            if again["sha256"] != meta["sha256"]:
                raise ValueError("sensor recording changed during baking")
            evaluation, composite = _evaluate(stage, _paired(frames, seq, stamps, cameras),
                                              held, cameras, mesh, (atlas, uv, observed), extra)
        summary = dict(mode=mode, source=meta["source"], boot=meta["boot"],
            sensor_digest=meta["sha256"], input_sha256=hashes, tracked=n, points=len(points),
            world_from_map=np.asarray(world_from_map).tolist(), alignment=alignment,
            scene="bundle/scene.json", revision=sha256(manifest.read_bytes()).hexdigest(),
            surface_voxel_m=surface_voxel, collision_thickness_m=collision_thickness,
            vertices=len(vertices), faces=len(faces), patches=patches,
            observed_faces=int(observed.sum()), surface_area_m2=float(area.sum()),
            observed_area_m2=float(area[observed].sum()),
            observed_area_fraction=float(area[observed].sum()/area.sum()),
            atlas_shape=list(atlas.shape), view_stride=view_stride, hold_out=hold_out,
            baked_seq=seq[selected].tolist(), heldout=evaluation,
            timing_s=dict(load_and_surface=surface_done-started, texture=baked-surface_done,
                          export=exported-inspected, heldout=perf_counter()-exported))
        if body_photo is not None:
            summary["body_photo"] = body_photo.metadata()
        if inspection is not None:
            summary["inspection"] = inspection_summary
            summary["combined_heldout"] = composite
            summary["timing_s"]["inspection"] = inspected-baked
        if not available.all():
            summary.update(unavailable_camera_poses=n-len(cameras),
                           unavailable_rgb_views=int((~available).sum()))
        if smooth_ground:
            summary["ground_smoothing"] = ground_stats
        (stage / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sensors", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--world-from-map", nargs=4, required=True, type=float,
                        metavar=("X", "Y", "Z", "YAW_RAD"), help="map origin in world metres and yaw")
    parser.add_argument("--alignment", default="explicit")
    parser.add_argument("--smooth-ground", action="store_true",
                        help="fit local heights below the scanner in a Z-up LiDAR map")
    parser.add_argument("--surface-voxel", type=float, default=.10)
    parser.add_argument("--min-patch-area", type=float, default=0.,
                        help="Omit isolated sheets below this area in m² from both meshes. Default keeps all.")
    parser.add_argument("--collision-thickness", type=float, default=.01,
                        help="Backing depth in metres. Extra backing occupies unobserved space.")
    parser.add_argument("--inspection", choices=("rgbd", "stereo"),
                        help="Also bake a visual-only wrist layer from the same multi-channel recording.")
    parser.add_argument("--wrist-gaps", action="store_true",
                        help="also verify sparse gaps from separated RGB-D views")
    parser.add_argument("--view-stride", type=int, default=1)
    parser.add_argument("--hold-out", type=int, default=5,
                        help="withhold every kth tracked RGB image from baking, 0 to disable")
    args = parser.parse_args(argv)
    x, y, z, yaw = args.world_from_map
    c, s = np.cos(yaw), np.sin(yaw)
    transform = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]])
    cv2.setNumThreads(1)
    summary = reconstruct(args.sensors, args.result, args.output, world_from_map=transform,
                          alignment=args.alignment, surface_voxel=args.surface_voxel,
                          view_stride=args.view_stride, hold_out=args.hold_out,
                          collision_thickness=args.collision_thickness, min_patch_area=args.min_patch_area,
                          inspection=args.inspection, smooth_ground=args.smooth_ground, wrist_gaps=args.wrist_gaps)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
