"""Render a synthetic replay from measured map assets in actual headless Genesis.

Camera-only system probe. No tracking, evaluation truth, motion controller or ROS.
The inspection is a separate visual-only overlay, never a collision surface.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def inputs(root):
    world = root / 'world-07'
    manifest = world / 'bundle/scene.json'
    report = json.loads((world/'report.json').read_text())
    inspection = root/'rgbd-verified'
    local = json.loads((inspection/'report.json').read_text())
    motion = json.loads((root/'arm-display/measurements.json').read_text())
    if (report['input_sha256'] != local['parent_sha256'] or not local['verify_depth']
            or local['collision'] or report['mode'] != 'lidar' or local['mode'] != 'rgbd'
            or report['sensor_digest'] != motion['sensor_digest']
            or local['sensor_digest'] != motion['sensor_digest']):
        raise ValueError('unrelated wrist and LiDAR recordings')
    return manifest, report, motion, local


def run(root, target, *, shot, fps, width, gpu, preview):
    import genesis as gs
    from elesim_sim.simulation.scene_artifact import add_scene_artifact

    manifest, report, motion, local = inputs(root)
    target.mkdir(parents=True, exist_ok=False)
    gs.init(backend=gs.gpu if gpu else gs.cpu, logging_level='warning', seed=0, performance_mode=False)
    try:
        device = str(gs.device)
        if gpu:
            import torch
            if torch.cuda.device_count() != 1 or gs.device.type != 'cuda':
                raise RuntimeError('expected a single CUDA device')
            device = str(torch.cuda.get_device_properties(0))
        print(device, flush=True)
        scene = gs.Scene(show_viewer=False, vis_options=gs.options.VisOptions(
            shadow=False, ambient_light=(.72, .72, .72), background_color=(.03, .055, .085)))
        artifact, _ = add_scene_artifact(scene, gs, manifest,
            expected_revision=report['revision'], collision=False)
        poses = json.loads(artifact.trajectory_file.read_text())
        cameras = np.array(poses['world_from_camera'])
        stamps = np.array(poses['timestamps'])
        t, dx = np.array(motion['time_s']), np.array(motion['sliding_dx_m'])
        placement = np.array(json.loads(manifest.read_text())['world_from_map'])
        anchor = placement @ np.array(local['map_from_local'])
        expected = np.broadcast_to(anchor, cameras.shape).copy()
        expected[:, 0, 3] += dx
        if (not np.allclose(cameras, expected, atol=1e-6)
                or not np.allclose(stamps-stamps[0], t) or not np.isclose(t[-1], 5.)
                or not np.isclose(dx[-1], .13) or motion['max_abs_roll_bend_rad'] != 0.):
            raise ValueError('requires the measured straight 130 mm replay')

        def mesh(file, name, *, pos=(0., 0., 0.), quat=(1., 0., 0., 0.), color=None):
            geometry = gs.morphs.Mesh(file=str(file.resolve()), pos=pos, quat=quat, fixed=True,
                file_meshes_are_zup=True, align=False, decimate=False, convexify=False,
                watertighten=None, visualization=True, collision=False)
            kwargs = {} if color is None else dict(surface=gs.surfaces.Default(color=color))
            return scene.add_entity(geometry, name=name, **kwargs)

        if shot != 'base':
            quaternion = Rotation.from_matrix(anchor[:3, :3]).as_quat()[[3, 0, 1, 2]]
            mesh(root/'rgbd-verified/visual/environment.obj', 'wrist_inspection',
                 pos=tuple(anchor[:3, 3]), quat=tuple(quaternion))
        if shot == 'arm':
            mesh(root/'arm-display/fixed.obj', 'plate', color=(.32, .43, .52))
            moving = mesh(root/'arm-display/sliding.obj', 'arm', color=(.95, .59, .18))
        camera = scene.add_camera(res=(width, width*9//16), pos=(.25, -.32, .75),
            lookat=(.82, 0., .52), up=(0., 0., 1.), fov=48., near=.015, far=10., GUI=False)
        scene.build()
        print('Built', artifact.revision, flush=True)
        records = []
        for name, duration in ([('arm', 5)] if shot == 'arm' else [('mouth', 3), ('eye', 5)]):
            for i, u in enumerate(np.linspace(0., 1., 3 if preview else duration*fps)):
                offset = float(np.interp(5*u, t, dx))
                if name == 'arm':
                    moving.set_pos((offset, 0., 0.), relative=False)
                    actual = moving.get_pos().reshape(-1, 3)[0].cpu().numpy()
                    if np.linalg.norm(actual-[offset, 0., 0.]) > 1e-5:
                        raise RuntimeError(f'arm position did not update: {actual}')
                    pos = (.16+.17*u, -.75+.32*u, .83-.13*u)
                    look = (.51+.18*u, 0., .494)
                elif name == 'mouth':
                    v = u*u*(3.-2.*u)
                    pos = (.09+.42*v, -.25+.25*v, .66-.14*v)
                    look = (.82, 0., .52)
                else:
                    # Rotate the native upside-down optical image 180 degrees
                    # about its forward direction for an upright presentation.
                    pos = anchor[:3, 3] + [offset, 0., 0.]
                    look = pos + anchor[:3, 2]
                camera.set_pose(pos=tuple(pos), lookat=tuple(look), up=(0., 0., 1.))
                rgb, depth, _, _ = camera.render(rgb=True, depth=True, force_render=True)
                rgb, depth = np.asarray(rgb), np.asarray(depth)
                seen = np.isfinite(depth) & (depth > .015) & (depth < 9.99)
                file = target / f'{name}-{i:04d}.jpg'
                if not cv2.imwrite(str(file), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError('failed to save Genesis frame')
                records.append(dict(frame=file.name, pos=list(pos), lookat=list(look),
                    dx_m=offset if name != 'mouth' else None, visible=int(seen.sum()),
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
                if i % 24 == 0:
                    print(file.name, records[-1]['visible'], flush=True)
        info = dict(genesis=version('genesis-world'), device=device, revision=artifact.revision,
            shot=shot, fps=fps, preview=preview, sensor_digest=motion['sensor_digest'],
            capture='Genesis camera.render', physics=False, records=records)
        (target/'render.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    finally:
        gs.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--shot', choices=['base', 'combined', 'arm'], required=True)
    parser.add_argument('--fps', type=int, choices=[15, 24, 30], default=24)
    parser.add_argument('--width', type=int, choices=[640, 960, 1280], default=960)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--preview', action='store_true')
    run(**vars(parser.parse_args()))
