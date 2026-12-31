"""Build and render both vent_live_pair maps and the separate static fixture.

These are upright virtual views in world coordinates. No robot, controller,
motion or sensor replay enters the render. The maps supply their own floor.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np

from elesim_protocol.scene_artifact import regular_file
from elesim_sim.simulation.scene_artifact import (
    add_scene_artifact, scene_floor_recipe, verify_built_environment, verify_scene_revision,
)
from workbench.tests.system.render_slam_layers import _compare
from workbench.tests.system.slam_step_vent import vent_room


SIZE = (1280, 720)
FOV, NEAR, FAR = 60., .015, 10.
# First frame the flange, then the mouth, then look through the entrance
# from the nominal lens height and lateral offset. All views look along +X.
VIEWS = {"front": (.05, 0., .475), "entrance": (.43, 0., .475), "inside": (.84, -.04332, .46794)}


def _inputs(pair):
    summary = json.loads(regular_file(pair/"comparison.json", 4 << 20))
    placement = np.eye(4)
    placement[2, 3] = .32
    blind, full = summary["blind"], summary["full"]
    layer = summary["inspection"]
    if (summary["world_from_map"] != placement.tolist() or layer["collision"]
            or summary["alignment"] != "operator-xyz-yaw-unverified"
            or layer["mode"] != "rgbd" or blind["baked_seq"]
            or bool(blind["observed_faces"]) != bool(summary.get("body_photo"))
            or blind["collision_sha256"] != full["collision_sha256"]
            or summary["original"] != full["sensor_digest"] or full["sensor_digest"] == blind["sensor_digest"]):
        raise ValueError("inconsistent fixed-base comparison")
    specs, timelines = {}, []
    for name in ("blind", "full"):
        expected = summary[name]
        root = pair/name/"environment"
        path = root/"bundle/scene.json"
        artifact = verify_scene_revision(path, expected["revision"])
        report = json.loads(regular_file(root/"report.json", 4 << 20))
        scene = json.loads(regular_file(path, 32 << 10))
        has_layer = name == "full" and layer["faces"] > 0
        if (expected["scene"] != f"{name}/environment/bundle/scene.json"
                or artifact.sensor != "lidar" or (artifact.inspection_file is not None) != has_layer
                or scene["files"]["collision"]["sha256"] != expected["collision_sha256"]
                or any(scene[k] != summary[k] or report[k] != summary[k] for k in ("world_from_map", "alignment"))
                or any(report[k] != expected[k] for k in ("sensor_digest", "revision", "faces",
                                                          "observed_faces", "baked_seq"))
                or report.get("body_photo") != summary.get("body_photo")
                or (name == "full" and report["inspection"] != layer)
                or (has_layer and scene["inspection"]["sensor_digest"] != summary["original"])):
            raise ValueError(f"unexpected {name} environment")
        trajectory = json.loads(artifact.trajectory_file.read_text())
        timelines.append((report["source"], report["boot"], trajectory["timestamps"], trajectory["world_from_body"]))
        specs[name] = path, artifact.revision
    if timelines[0] != timelines[1]:
        raise ValueError("different body trajectories or sessions")
    return specs, summary


def _capture(camera, pos):
    camera.set_pose(pos=pos, lookat=(pos[0]+1., *pos[1:]), up=(0., 0., 1.))
    rgb, depth, _, _ = camera.render(rgb=True, depth=True, force_render=True)
    matrix = camera.get_transform()
    if hasattr(matrix, "detach"):
        matrix = matrix.detach().cpu().numpy()
    matrix = np.asarray(matrix).reshape(4, 4)
    expected = np.eye(4)
    expected[:3, :3] = ((0., 0., -1.), (-1., 0., 0.), (0., 1., 0.))
    expected[:3, 3] = pos
    if not np.allclose(matrix, expected, rtol=0., atol=1e-5):
        raise RuntimeError("Genesis camera pose differs from the upright vent view")
    rgb, depth = np.asarray(rgb), np.asarray(depth)
    if rgb.dtype != np.uint8 or rgb.shape != (*SIZE[::-1], 3) or depth.shape != SIZE[::-1]:
        raise ValueError("unexpected Genesis RGB or depth capture")
    valid = np.isfinite(depth) & (depth > NEAR) & (depth < FAR-.01)
    mm = np.rint(np.where(valid, depth, 0.) * 1000.).astype(np.uint16)
    return np.ascontiguousarray(rgb[:, :, ::-1]), mm, matrix.tolist()


def _save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"cannot save {path}")
    return sha256(path.read_bytes()).hexdigest()


def _dolly(count):
    """Matched, upright observer path ending at the lip, independent of the wrist."""
    if not 2 <= count <= 180:
        raise ValueError("expected 2..180 A/B camera samples")
    start, stop = np.asarray(VIEWS["front"]), np.asarray(VIEWS["inside"])
    s = np.linspace(0., 1., count)[:, None]
    return start + s*s*(3.-2.*s)*(stop-start)


def _render(gs, output, name, path, revision, *, painted=False, dolly=0):
    from elesim_sim.vision.render_device import check_camera_renderer

    folder = output/name
    folder.mkdir()
    floor, _ = scene_floor_recipe(True, path, replica_revision=revision)
    if floor != (name == "reference" and not painted):
        raise ValueError("unexpected floor recipe")
    scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=.01, substeps=4),
                     vis_options=gs.options.VisOptions(shadow=False, ambient_light=(.65, .65, .65),
                                                      background_color=(.036, .064, .096)))
    try:
        if floor:
            scene.add_entity(gs.morphs.Plane())
        artifact, entities = add_scene_artifact(scene, gs, path, expected_revision=revision, collision=True)
        camera = scene.add_camera(res=SIZE, fov=FOV, near=NEAR, far=FAR, GUI=False, debug=False)
        scene.build()
        verify_scene_revision(path, revision)
        verify_built_environment(artifact, entities)
        device = check_camera_renderer(scene.visualizer.rasterizer._renderer, use_gpu=True, label=name)
        records = {}
        info = dict(renderer=device, revision=revision, entities=sorted(entities), plane=floor, views=records)
        if not floor:
            info["collision_geoms"] = len(entities["environment_collision"].geoms)
        for view, pos in VIEWS.items():
            color, mm, matrix = _capture(camera, pos)
            image = folder/f"{view}.png"
            depth = folder/f"{view}-mm.png"
            records[view] = dict(file=str(image.relative_to(output)), sha256=_save(image, color),
                                 depth_file=str(depth.relative_to(output)), depth_sha256=_save(depth, mm),
                                 hits=int(np.count_nonzero(mm)), world_from_gl_camera=matrix)
            print(name, view, records[view]["hits"], flush=True)
        if dolly:
            info["dolly"] = []
            for i, position in enumerate(_dolly(dolly)):
                color, depth, matrix = _capture(camera, tuple(position))
                image = folder/f"path-{i:03d}.jpg"
                # Comparison measurements use the lossless stationary captures.
                # These synchronized views are for presentation only.
                if not cv2.imwrite(str(image), color, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                    raise OSError(f"cannot write view {i}")
                info["dolly"].append(dict(file=str(image.relative_to(output)),
                        sha256=sha256(image.read_bytes()).hexdigest(), hits=int(np.count_nonzero(depth)),
                        world_from_gl_camera=matrix))
        return info
    finally:
        scene.destroy()


def _compare_views(output):
    stats = {}
    for view in VIEWS:
        def load(name):
            color = cv2.imread(str(output/name/f"{view}.png"))
            depth = cv2.imread(str(output/name/f"{view}-mm.png"), cv2.IMREAD_UNCHANGED)
            if color is None or depth is None or depth.dtype != np.uint16:
                raise ValueError("missing paired color or depth")
            return color, depth

        a, z0 = load("blind")
        b, z1 = load("full")
        _, stats[view] = _compare(a, b, z0, z1)
    return stats


def run(pair, output, painted=None, dolly=0):
    if dolly:
        _dolly(dolly)
    specs, summary = _inputs(pair)
    if output.resolve().is_relative_to(pair.resolve()):
        raise ValueError("output must be outside the paired replay")
    import genesis as gs
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("select a single GPU")
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=False)
    if painted is None:
        spec = vent_room(output, Path(__file__).resolve().parents[3]/"payload/data")
        specs["reference"] = Path(spec.scene_manifest), spec.scene_revision
    else:
        reference = verify_scene_revision(painted, "")
        if reference.scene_id != "synthetic_painted_vent":
            raise ValueError("unexpected reference fixture")
        specs["reference"] = painted, reference.revision
    report = dict(genesis=version("genesis-world"), resolution=SIZE, fov_y_deg=FOV, near=NEAR, far=FAR,
                  static_physics_build=True, simulation_steps=0, virtual_views=VIEWS,
                  camera="Genesis camera.render", comparison=summary, scenes={})
    gs.init(backend=gs.gpu, logging_level="warning", seed=0)
    try:
        if gs.device.type != "cuda":
            raise RuntimeError("expected a CUDA Genesis device")
        for name, (path, revision) in specs.items():
            report["scenes"][name] = _render(gs, output, name, path, revision, painted=painted is not None, dolly=dolly)
    finally:
        gs.destroy()
    report["paired_pixels"] = _compare_views(output)
    (output/"render.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(report["paired_pixels"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--dolly", type=int, default=0, help="additional matched camera samples")
    parser.add_argument("--painted", type=Path, help="path to recorded textured fixture scene.json")
    parser.add_argument("--output", type=Path, required=True)
    run(**vars(parser.parse_args()))
