"""Physical Genesis rebuild, failed camera barrier, rollback and clear.

Run against the S02 artifact on an isolated headless development host.
Both cameras use a fresh visual replica at each edit. Independent camera workers,
UI and network authority must be verified separately.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np


def probe(path, revision, output, *, gpu):
    import genesis as gs
    from elesim_sim.simulation.scene_artifact import (
        add_scene_artifact, verify_built_environment, verify_scene_revision,
    )
    from elesim_sim.simulation.scene_rebuild import SceneRebuilder, add_collision_warmup, load_candidate

    artifact = load_candidate(path.parent, path.name, revision)
    output.mkdir(parents=True, exist_ok=False)
    gs.init(backend=gs.gpu if gpu else gs.cpu, logging_level='warning', performance_mode=False, seed=0)
    try:
        if not gs.use_ndarray:
            raise RuntimeError("dynamic arrays required")
        if gpu:
            import torch
            if torch.cuda.device_count() != 1 or gs.device.type != 'cuda':
                raise RuntimeError('expected one visible CUDA device')
            print(torch.cuda.get_device_properties(0), flush=True)
        scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=.01, substeps=4))
        scene.add_entity(gs.morphs.Plane(), name='default_floor')
        scene.add_entity(gs.morphs.Sphere(pos=(.1, .2, .25), radius=.05), name='probe')
        add_collision_warmup(scene, gs)
        scene.build()
        editor = SceneRebuilder(scene, gs, floor_enabled=True)
        pos = scene.get_entity('probe').get_pos().clone()
        events = []

        def render(stage, active):
            # InteractiveScene destroys its old renderer on replacement.
            # Recreate camera handles against the exact physics revision.
            replica = gs.Scene(show_viewer=False)
            try:
                if active:
                    add_scene_artifact(replica, gs, path, expected_revision=revision, collision=False)
                else:
                    replica.add_entity(gs.morphs.Plane())
                cameras = {name: replica.add_camera(res=(320, 240), pos=eye,
                    lookat=(2., 0., .55), up=(0., 0., 1.), fov=49.55, GUI=False)
                    for name, eye in [('observer', (.5, .1, .65)), ('wrist', (.81127, -.04332, .46794))]}
                replica.build()
                counts = {}
                for name, camera in cameras.items():
                    rgb, depth, _, _ = camera.render(rgb=True, depth=True, force_render=True)
                    rgb, depth = np.asarray(rgb), np.asarray(depth)
                    seen = (depth > .05) & (depth < 6.) & np.isfinite(depth)
                    counts[name] = int(np.sum(seen & (np.ptp(rgb.astype(float), axis=2) > 15)))
                    if not cv2.imwrite(str(output/f'{stage}-{name}.png'), rgb[:, :, ::-1]):
                        raise OSError('camera capture failed')
                    if active and counts[name] < 100:
                        raise ValueError('missing colored surface on ' + name)
                    reference = {'restored': 'loaded', 'cleared': 'start'}.get(stage)
                    if reference:
                        old = cv2.imread(str(output/f'{reference}-{name}.png'))
                        if not np.array_equal(rgb[:, :, ::-1], old):
                            raise ValueError('camera differs after recovery: ' + name)
                return counts
            finally:
                replica.destroy()

        def snapshot(stage, active):
            entities = {e.name: e for e in scene.entities}
            if any((name in entities) != active for name in (
                    'scene_environment_visual', 'scene_environment_collision')):
                raise ValueError('unexpected environment handles')
            if ('default_floor' in entities) == active or not scene.is_built:
                raise ValueError('incorrect default ground')
            if not np.allclose(entities['probe'].get_pos().cpu().numpy(), pos.cpu().numpy(), atol=1e-5):
                raise ValueError('probe state lost during rebuild')
            if active:
                verify_built_environment(artifact, {
                    'environment_collision': entities['scene_environment_collision']})
            counts = render(stage, active)
            entry = dict(stage=stage, colored=counts, revision=revision if active else '',
                         entities=sorted(entities))
            events.append(entry)
            print(entry, flush=True)

        def barrier(candidate, entities):
            if entities is None:
                snapshot('restored', any(event['stage'] == 'loaded' for event in events))
            else:
                snapshot('loaded' if candidate else 'cleared', candidate is not None)

        def inject_failure(candidate, entities):
            if entities is not None:
                snapshot('before-fault', False)
                raise RuntimeError('injected camera startup failure')
            barrier(candidate, entities)

        snapshot('start', False)
        editor.replace(artifact, rebind=lambda: None, cameras=barrier,
                       validate=lambda: verify_scene_revision(path, revision))
        try:
            editor.replace(None, rebind=lambda: None, cameras=inject_failure)
        except RuntimeError as exc:
            if 'previous scene restored: injected camera startup failure' not in str(exc):
                raise
        else:
            raise AssertionError('camera failure was ignored')
        if [e['stage'] for e in events] != ['start', 'loaded', 'before-fault', 'restored']:
            raise AssertionError('missing activation or recovery')
        editor.replace(None, rebind=lambda: None, cameras=barrier)
        result = dict(genesis=version('genesis-world'), gpu=gpu, revision=revision,
                      scope='same-process physics, fresh visual replica, injected barrier failure', events=events)
        (output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    finally:
        gs.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('revision')
    parser.add_argument('output', type=Path)
    parser.add_argument('--gpu', action='store_true')
    probe(**vars(parser.parse_args()))
