"""A/B render of the straight synthetic duct with Sim's two visual replicas.

Use the parent of base/ and layer/ or pass the smoke_slam_duct session with
--dds-duct. The camera approaches the entrance
along the optical axis, then follows the recorded straight wrist trajectory.
This is a visual import test. No physics, robot, hand-added meshes or SLAM run.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np


WIDTH, HEIGHT = 480, 360
FPS = 24
FOV = float(np.degrees(2 * np.arctan(120 / 260)))  # 1.5x the 320x240 synthetic camera
NEAR, FAR = .015, 10.


def _inputs(root, *, dds_duct=False):
    from elesim_sim.simulation.scene_artifact import verify_scene_revision

    specs, reports, scenes = {}, [], []
    if dds_duct:
        capture = json.loads((root / "camera.json").read_text())
        if (capture["requested_mode"] != "lidar_inspection" or capture["mode"] != "lidar"
                or not capture["source"].startswith("sim_duct_")):
            raise ValueError("expected a synthetic DDS inspection")
        session = json.loads((root / "sensors/manifest.json").read_text())
    for name, schema in (("base", 2), ("layer", 3)):
        directory = root / ("environment" if dds_duct and name == "layer" else name)
        report = json.loads((directory / "report.json").read_text())
        path = directory / "bundle/scene.json"
        artifact = verify_scene_revision(path, report["revision"])
        data = json.loads(path.read_text())
        if dds_duct:
            if (report["sensor_digest"] != session["sha256"] or report["tracked"] != 21
                    or any(report[k] != capture[k] or report[k] != session[k] for k in ("source", "boot"))):
                raise ValueError("different synthetic DDS recording")
        elif report["source"] != "synthetic-duct":
            raise ValueError("expected a synthetic duct")
        if (data["schema_version"] != schema or artifact.revision != report["revision"]
                or artifact.sensor != "lidar"):
            raise ValueError(f"unexpected {name} duct export")
        specs[name] = path, artifact
        reports.append(report)
        scenes.append(data)
    base, layer = scenes
    for key in ("sensor_digest", "input_sha256"):
        if reports[0][key] != reports[1][key]:
            raise ValueError(f"different source {key}")
    parent = reports[0]
    inspection = layer["inspection"]
    if (inspection["sensor_digest"] != parent["sensor_digest"]
            or any(inspection[key + "_sha256"] != parent["input_sha256"][file]
                   for key, file in (("estimate", "estimate.npz"), ("report", "report.json"),
                                     ("rays", "rays.npz")))):
        raise ValueError("inspection provenance differs from LiDAR replay")
    if (any(base[k] != layer[k] for k in base if k not in ("schema_version", "files"))
            or any(spec != layer["files"][k] for k, spec in base["files"].items())):
        raise ValueError("only the added visual layer may differ")
    return specs, layer


def _path(artifact, video, *, dds_duct=False):
    data = json.loads(artifact.trajectory_file.read_text())
    cams = np.asarray(data["world_from_camera"], dtype=float)
    t = np.asarray(data["timestamps"])
    t = t - t[0]
    # These poses are already in world coordinates, including the optical roll.
    if (cams.ndim != 3 or len(cams) < 2 or t.shape != (len(cams),)
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        raise ValueError("invalid timed wrist trajectory")
    if dds_duct:
        if len(t) != 21 or np.any(np.diff(t) > 1.) or np.any(np.diff(t) < .24):
            raise ValueError("expected 21 paced DDS samples")
    elif not np.isclose(t[-1], 5.):
        raise ValueError("expected a five-second wrist trajectory")
    forward = cams[0, :3, 2]
    delta = cams[:, :3, 3] - cams[0, :3, 3]
    distance = delta @ forward
    if (not np.allclose(cams[:, :3, :3], cams[0, :3, :3], atol=1e-6)
            or not np.allclose(delta, distance[:, None] * forward, atol=1e-6)
            or not np.isclose(distance[-1], .13) or np.any(np.diff(distance) < -1e-6)):
        raise ValueError("expected the straight 130 mm insertion")
    # The outside lead-in is virtual. Preserve the observed DDS time base
    # including discovery delays, rounding the duration to one video frame.
    u = np.linspace(0., 1., 3 * FPS + 1 if video else 2)[:-1]
    lead = -.46 * (1 - u*u*(3 - 2*u))
    wrist = np.interp(np.linspace(0., t[-1], round(t[-1] * FPS) if video else 2), t, distance)
    positions = np.r_[lead, wrist]
    poses = np.repeat(cams[:1], len(positions), axis=0)
    poses[:, :3, 3] += positions[:, None] * forward
    poses[len(lead)], poses[-1] = cams[0], cams[-1]
    return poses, positions, {0: "outside", len(lead): "entrance", len(poses)-1: "inside"}


def _capture(camera, pose):
    pos = pose[:3, 3]
    camera.set_pose(pos=tuple(pos), lookat=tuple(pos + pose[:3, 2]), up=tuple(-pose[:3, 1]))
    rgb, depth, _, _ = camera.render(rgb=True, depth=True, force_render=True)
    raw = camera.get_transform()
    if hasattr(raw, "detach"):
        raw = raw.detach().cpu().numpy()
    actual = np.asarray(raw).reshape(4, 4) @ np.diag([1., -1., -1., 1.])
    if not np.allclose(actual, pose, rtol=0, atol=1e-5):
        raise RuntimeError("Genesis did not apply the requested optical pose")
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    if (rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8
            or depth.shape != (HEIGHT, WIDTH)):
        raise ValueError("unexpected Genesis RGB/depth format")
    # Save the exact millimetre buffers used by the comparison. Zero means no hit.
    valid = np.isfinite(depth) & (depth > NEAR) & (depth < FAR - .01)
    mm = np.rint(np.where(valid, depth, 0) * 1000).astype(np.uint16)
    return np.ascontiguousarray(rgb[:, :, ::-1]), mm


def _compare(a, b, z0, z1):
    # Reject colour-only differences caused by shading or antialiasing.
    changed = cv2.absdiff(a, b).max(axis=2) >= 12
    new = (z0 == 0) & (z1 > 0)
    nearer = (z1 > 0) & (z1 + 3 <= z0)
    added = changed & (new | nearer)
    return added, dict(base_hits=int(np.count_nonzero(z0)), layer_hits=int(np.count_nonzero(z1)),
                       new_hits=int(new.sum()), closer_hits=int(nearer.sum()),
                       visible_additions=int(added.sum()))


def _pair(a, b, distance):
    # Keep the two full-size renders untouched, including missing surfaces.
    page = np.full((HEIGHT + 96, WIDTH * 2 + 4, 3), (30, 22, 16), np.uint8)
    for x, img, title, accent in (
            (0, a, "LiDAR", (246, 193, 96)),
            (WIDTH + 4, b, "LiDAR + wrist", (117, 216, 93))):
        page[54:54 + HEIGHT, x:x + WIDTH] = img
        page[19:38, x + 20:x + 25] = accent
        cv2.putText(page, title, (x + 38, 37), cv2.FONT_HERSHEY_DUPLEX, .8,
                    (248, 247, 243), 1, cv2.LINE_AA)
    label = "Virtual approach" if distance < 0 else "Wrist path"
    cv2.putText(page, f"Genesis   /   Synthetic duct   /   {label}   {distance*1000:+.0f} mm",
                (20, HEIGHT + 81), cv2.FONT_HERSHEY_SIMPLEX, .56, (206, 191, 176), 1, cv2.LINE_AA)
    return page


def _movie(frames, output, report):
    encoder = shutil.which("ffmpeg")
    if not encoder:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            encoder = get_ffmpeg_exe()
        except (ImportError, RuntimeError, OSError):
            pass
    if not encoder:
        frames.rename(output / "frames")
        report["movie_frames"] = "frames/%04d.png"
        print("Retained lossless PNGs. In the output folder, run:")
        print(f"ffmpeg -framerate {FPS} -i frames/%04d.png -an -c:v libx264 "
              "-crf 16 -pix_fmt yuv420p -movflags +faststart comparison.mp4")
        return
    movie = output / "comparison.mp4"
    subprocess.run([encoder, "-hide_banner", "-loglevel", "error", "-n",
                    "-framerate", str(FPS), "-i", str(frames / "%04d.png"), "-an",
                    "-c:v", "libx264", "-threads", "2", "-crf", "16", "-pix_fmt",
                    "yuv420p", "-movflags", "+faststart", str(movie)], check=True)
    report["hashes"][movie.name] = hashlib.sha256(movie.read_bytes()).hexdigest()


def run(root, output, *, gpu, video, dds_duct=False):
    import genesis as gs
    from elesim_sim.simulation.scene_artifact import add_scene_artifact, verify_scene_revision
    from elesim_sim.vision.render_device import check_camera_renderer

    specs, layer = _inputs(root, dds_duct=dds_duct)
    poses, distances, anchors = _path(specs["base"][1], video, dds_duct=dds_duct)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(genesis=version("genesis-world"), gpu=gpu, inspection=layer["inspection"],
                  assets={k: v["sha256"] for k, v in layer["files"].items()},
                  resolution=[WIDTH, HEIGHT], fov_y=FOV, fps=FPS if video else None,
                  dds_duct=dds_duct, scenes={}, hashes={}, frames=[])

    def save(name, image):
        file = output / name
        if not cv2.imwrite(str(file), image):
            raise OSError(f"failed to save {file}")
        report["hashes"][name] = hashlib.sha256(file.read_bytes()).hexdigest()

    # Build and retire one replica at a time. Stage only the first render pass
    # and the optional movie frames, in a run-owned directory.
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        frames = staging / "frames"
        if video:
            frames.mkdir()
        gs.init(backend=gs.gpu if gpu else gs.cpu, logging_level="warning", seed=0)
        try:
            if gpu:
                import torch
                if torch.cuda.device_count() != 1 or gs.device.type != "cuda":
                    raise RuntimeError("expected a single CUDA device")
            for name, (path, artifact) in specs.items():
                scene = gs.Scene(show_viewer=False, vis_options=gs.options.VisOptions(
                    shadow=False, ambient_light=(.72, .72, .72), background_color=(.03, .055, .085)))
                try:
                    _, entities = add_scene_artifact(scene, gs, path, collision=False,
                                                     expected_revision=artifact.revision)
                    expected = {"environment_visual"}
                    if name == "layer":
                        expected.add("environment_inspection")
                    if set(entities) != expected:
                        raise ValueError(f"incorrect {name} visual handles")
                    camera = scene.add_camera(res=(WIDTH, HEIGHT), fov=FOV, near=NEAR, far=FAR,
                                              GUI=False, debug=False)
                    scene.build()
                    verify_scene_revision(path, artifact.revision)
                    device = check_camera_renderer(scene.visualizer.rasterizer._renderer,
                                                   use_gpu=gpu, label=name)
                    report["scenes"][name] = dict(revision=artifact.revision, renderer=device,
                                                  entities=sorted(entities))
                    for i, pose in enumerate(poses):
                        color, depth = _capture(camera, pose)
                        cache = staging / f"base-{i}.npz"
                        if i in anchors:
                            save(f"{anchors[i]}-{name}.png", color)
                            save(f"{anchors[i]}-{name}-mm.png", depth)
                        if name == "base":
                            np.savez(cache, color=color, depth=depth)
                            continue
                        with np.load(cache, allow_pickle=False) as data:
                            a, z0 = data["color"], data["depth"]
                        cache.unlink()
                        mask, stats = _compare(a, color, z0, depth)
                        pair = _pair(a, color, distances[i])
                        report["frames"].append(dict(index=i, anchor=anchors.get(i),
                            world_from_camera=pose.tolist(), **stats))
                        if i in anchors:
                            save(f"{anchors[i]}-pair.png", pair)
                            save(f"{anchors[i]}-added.png", mask.astype(np.uint8) * 255)
                            print(anchors[i], stats, flush=True)
                        if video and not cv2.imwrite(str(frames / f"{i:04}.png"), pair):
                            raise OSError("cannot stage movie frame")
                finally:
                    scene.destroy()
        finally:
            gs.destroy()
        if video:
            _movie(frames, output, report)
    passed = any(row["visible_additions"] > 0 for row in report["frames"] if row["anchor"])
    report["passed"] = passed
    (output / "render.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise RuntimeError("no pixel acquired visibly different, nearer geometry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--dds-duct", action="store_true", help="render the unfiltered smoke_slam_duct session")
    run(**vars(parser.parse_args()))
