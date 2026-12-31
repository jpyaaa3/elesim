"""Render the reference, a blind LiDAR replay, and the same map with inspection.

Camera-only Genesis replay. The reference and robot meshes are presentation
inputs. Only the two independently reconstructed bundles enter the map shots.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np


FPS = 24
NEAR, FAR = .008, 12.


def _read(path):
    return json.loads(path.read_text())


def _path(bundle, robot):
    path = _read(bundle/"metadata/trajectory.json")
    t = np.asarray(path["timestamps"])
    cams = np.asarray(path["world_from_camera"])
    if (t.shape != (21,) or cams.shape != (21, 4, 4)
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)):
        raise ValueError("expected 21 time-ordered optical poses")
    t -= t[0]
    dx = np.asarray(robot["dx_m"])
    if (dx.shape != t.shape or not np.allclose(robot["times"], t, atol=1.e-5)
            or not np.isclose(dx[-1], .13) or np.any(np.diff(dx) < -1.e-6)
            or abs(t[-1]-5.) > .1):
        raise ValueError("straight slide time or distance mismatch")
    expected = np.repeat(cams[:1], len(t), axis=0)
    expected[:, 0, 3] += dx
    if (not np.allclose(expected, cams, atol=1.e-6) or not np.allclose(cams[0, :3, 2], [1, 0, 0])
            or not cams[0, 0, 3] < .82 < cams[-1, 0, 3]):
        raise ValueError("camera path does not match the slider and vent")
    return t, dx, cams[0, :3, 3]


def _samples(n, preview):
    return (0, n//2, n-1) if preview else range(n)


def _ease(t):
    return t*t*(3.-2.*t)


def _shots(scene, trajectory, preview):
    t, dx, origin = trajectory
    # Use identical virtual cameras over both recovered surfaces. The
    # interpolated optical poses are displayed upright (180 degree roll).
    if scene in ("reference", "laser"):
        n = 5*FPS
        for i in _samples(n, preview):
            u = _ease(i/(n-1))
            pos = (-1.26+.93*u, -1.31+.07*u, 1.06-.30*u)
            look = (.18+.085*u, 0., .37+.038*u)
            yield "wide", i, 0., pos, look
    if scene == "reference":
        n = round(t[-1]*FPS)
        for i in _samples(n, preview):
            u = i/(n-1)
            distance = float(np.interp(u*t[-1], t, dx))
            pos = (.275+.155*_ease(u), -.51+.13*_ease(u), .65-.082*_ease(u))
            yield "arm", i, distance, pos, (.65+.070*u, 0., .49)
        return
    n = 3*FPS
    for i in _samples(n, preview):
        u = _ease(i/n)
        pos = origin + [-.54*(1.-u), 0., 0.]
        yield "approach", i, None, pos, pos+[1., 0., 0.]
    n = round(t[-1]*FPS)
    for i in _samples(n, preview):
        distance = float(np.interp(t[-1]*i/(n-1), t, dx))
        pos = origin + [distance, 0., 0.]
        yield "optical", i, distance, pos, pos+[1., 0., 0.]


def _reference(scene, gs, root, robot):
    def place(path, name, **kwargs):
        return scene.add_entity(gs.morphs.Mesh(
            file=str(path.resolve()), pos=(0., 0., 0.), file_meshes_are_zup=True,
            align=False, fixed=True, convexify=False, decimate=False, watertighten=None,
            visualization=True, collision=False), name=name, **kwargs)

    place(root/"factory/environment.obj", "design")
    moving = []
    for i, part in enumerate(robot["parts"]):
        file = Path(part["file"])
        if file.name != str(file) or file.suffix != ".obj":
            raise ValueError("expected a local robot OBJ")
        body = place(root/"robot"/file, f"link_group_{i}",
                     surface=gs.surfaces.Default(color=tuple(part["rgb"])))
        if part["sliding"]:
            moving.append(body)
    if not moving or len(moving) == len(robot["parts"]):
        raise ValueError("need the fixed assembly and the moving arm")
    return moving


def _visible_points(matrix, z, points, valid):
    """Project only measured returns with depth consistent with the front surface."""
    h, w = z.shape
    x, y, depth = ((points - matrix[:3, 3]) @ matrix[:3, :3] * [1, -1, -1]).T
    front = depth > NEAR
    f = .5*h / np.tan(np.deg2rad(41./2))
    u = np.floor(w/2 + f*x[front]/depth[front]).astype(int)
    v = np.floor(h/2 + f*y[front]/depth[front]).astype(int)
    inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u, v = u[inside], v[inside]
    keep = valid[v, u] & (np.abs(depth[front][inside] - z[v, u]) <= .025)
    return np.column_stack([u[keep], v[keep]]).astype(np.int16)


def _render(gs, name, root, output, info, preview, robot, trajectory, source, revision):
    from elesim_sim.simulation.scene_artifact import add_scene_artifact, verify_scene_revision
    from elesim_sim.vision.render_device import check_camera_renderer

    world = name == "reference"
    scene = gs.Scene(show_viewer=False, vis_options=gs.options.VisOptions(
        shadow=False, ambient_light=(.38, .39, .43) if world else (.65, .65, .65), background_color=(.036, .064, .096)))
    folder = output/name
    folder.mkdir()
    try:
        if world:
            moving = _reference(scene, gs, root, robot)
        else:
            moving = []
            _, entities = add_scene_artifact(scene, gs, source, collision=False,
                                             expected_revision=revision)
            if ("environment_inspection" in entities) != (name == "fusion"):
                raise ValueError("unexpected camera contribution")
        if name == "laser":
            replay = root/"lidar-only/map/estimate.npz"
            report = _read(source.parent.parent/"report.json")
            if sha256(replay.read_bytes()).hexdigest() != report["input_sha256"][replay.name]:
                raise ValueError("different laser point set")
            transform = np.asarray(report["world_from_map"])
            with np.load(replay, allow_pickle=False) as archive:
                points = archive["points"] @ transform[:3, :3].T + transform[:3, 3]
        cams = {}
        for key, size, fov in (("wide", (1280, 720), 41.), ("eye", (800, 600), 49.55)):
            if (name == "fusion" and key == "wide") or (world and key == "eye"):
                continue
            cams[key] = scene.add_camera(res=size, fov=fov, near=NEAR, far=FAR, GUI=False, debug=False)
        scene.build()
        if not world:
            verify_scene_revision(source, revision)
        renderer = check_camera_renderer(scene.visualizer.rasterizer._renderer, use_gpu=True, label=name)
        records = []
        info["scenes"][name] = dict(renderer=renderer, revision=revision, records=records)
        for shot, i, slide, pos, look in _shots(name, trajectory, preview):
            if shot == "arm":
                for entity in moving:
                    entity.set_pos((slide, 0., 0.), relative=False)
                    actual = entity.get_pos().reshape(-1, 3)[0].cpu().numpy()
                    if not np.allclose(actual, [slide, 0., 0.], atol=1.e-5):
                        raise RuntimeError("arm translation not applied")
            camera = cams["wide" if shot in ("wide", "arm") else "eye"]
            camera.set_pose(pos=tuple(pos), lookat=tuple(look), up=(0., 0., 1.))
            rgb, depth, _, _ = camera.render(rgb=True, depth=True, force_render=True)
            matrix = camera.get_transform()
            if hasattr(matrix, "detach"):
                matrix = matrix.detach().cpu().numpy()
            matrix = np.asarray(matrix).reshape(4, 4)
            direction = np.subtract(look, pos)
            if (not np.allclose(matrix[:3, 3], pos, atol=1.e-5) or
                    not np.allclose(-matrix[:3, 2], direction/np.linalg.norm(direction), atol=1.e-5)):
                raise RuntimeError("wrong camera pose")
            image, z = np.asarray(rgb), np.asarray(depth)
            valid = np.isfinite(z) & (z > NEAR) & (z < FAR-.01)
            file = folder/f"{shot}-{i:04d}.jpg"
            if not cv2.imwrite(str(file), image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise OSError("JPEG encode failed")
            records.append(dict(shot=shot, i=i, file=file.name, slide_m=slide,
                                camera=matrix.tolist(), hits=int(valid.sum()), pixels=int(valid.size),
                                sha256=sha256(file.read_bytes()).hexdigest()))
            if shot == "wide" and name == "laser":
                visible = _visible_points(matrix, z, points, valid)
                records[-1]["projected_points"] = visible.tolist()
            if i % FPS == 0:
                print(name, file.name, records[-1]["hits"], flush=True)
    finally:
        scene.destroy()


def run(root, session, output, preview):
    import genesis as gs
    import torch
    from elesim_sim.simulation.scene_artifact import verify_scene_revision

    if torch.cuda.device_count() != 1:
        raise RuntimeError("select a single GPU")
    cv2.setNumThreads(1)
    robot = _read(root/"robot/robot.json")
    comparison = _read(root/"lidar-only/comparison.json")
    sources = dict(laser=root/"lidar-only/environment/bundle", fusion=session/"environment/bundle")
    revisions = dict(laser=comparison["revision"], fusion=comparison["augmented"])
    if (comparison["original"] != robot["sensor_digest"] or comparison["inspection"]["collision"]
            or comparison["blind"] == comparison["original"]):
        raise ValueError("inconsistent synthetic inspection")
    for name, path in sources.items():
        verify_scene_revision(path/"scene.json", revisions[name])
        report = _read(path.parent/"report.json")
        if report["sensor_digest"] != comparison["blind" if name == "laser" else "original"]:
            raise ValueError("different sensor recording")
    trajectory = _path(sources["fusion"], robot)
    output.mkdir(parents=True, exist_ok=False)
    info = dict(genesis=version("genesis-world"), fps=FPS, preview=preview, scenes={},
                source=comparison, physics=False, camera="Genesis camera.render", times=robot["times"])
    gs.init(backend=gs.gpu, logging_level="warning", seed=0)
    try:
        for name in ("reference", "laser", "fusion"):
            path = None if name == "reference" else sources[name]/"scene.json"
            _render(gs, name, root, output, info, preview, robot, trajectory, path, revisions.get(name))
    finally:
        gs.destroy()
    laser, fusion = [info["scenes"][name]["records"] for name in ("laser", "fusion")]
    for left, right in zip([r for r in laser if r["shot"] != "wide"], fusion, strict=True):
        if (left["file"] != right["file"] or not np.allclose(left["camera"], right["camera"])
                or left["slide_m"] != right["slide_m"]):
            raise ValueError("different comparison views")
    if fusion[-1]["hits"] <= laser[-1]["hits"]:
        raise ValueError("no additional visible surface at the final pose")
    (output/"render.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preview", action="store_true")
    run(**vars(parser.parse_args()))
