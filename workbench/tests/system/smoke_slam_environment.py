"""Load the synthetic room bundle into real Genesis and independent render scenes."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np


def probe(manifest, output, revision, role, *, gpu=False, contact=False, floor_xy=(1., 0.)):
    import genesis as gs
    from elesim_sim.simulation.scene_artifact import add_scene_artifact, verify_built_environment

    output.mkdir(parents=True, exist_ok=False)
    if contact and role != 'physics':
        raise ValueError('contact requires the physics scene')
    gs.init(backend=gs.gpu if gpu else gs.cpu, logging_level="warning", seed=0)
    try:
        if gpu:
            import torch
            if torch.cuda.device_count() != 1 or gs.device.type != "cuda":
                raise RuntimeError('expected exactly one visible CUDA device')
            print(torch.cuda.get_device_properties(0), flush=True)
        scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=.01, substeps=4))
        artifact, entities = add_scene_artifact(
            scene, gs, manifest, expected_revision=revision, collision=role == 'physics')
        if ('environment_collision' in entities) != (role == 'physics'):
            raise ValueError('unexpected collision entity set')
        if contact:
            # The default S02 floor point lies behind the duct entrance in
            # the vent fixture. Probe a declared floor patch in world metres.
            # No default Plane is present to prop up a failed collision surface.
            x, y = map(float, floor_xy)
            if not np.isfinite([x, y]).all():
                raise ValueError("expected a finite floor probe location")
            ball = scene.add_entity(gs.morphs.Sphere(pos=(x, y, .18), radius=.05))
        # The synthetic fixture looks along +X. Its first optical frame is
        # inverted about the viewing direction relative to the observer.
        wrist = role == "hand-eye"
        camera = scene.add_camera(res=(320, 240),
            pos=(.81127, -.04332, .46794) if wrist else (.5, .1, .65),
            lookat=(2., -.04332, .46794) if wrist else (2., 0., .55),
            up=(0., 0., -1. if wrist else 1.), fov=49.55, GUI=False)
        scene.build()
        if role == 'physics':
            verify_built_environment(artifact, entities)
        rgb, depth, _, _ = camera.render(rgb=True, depth=True, force_render=True)
        rgb, depth = np.asarray(rgb), np.asarray(depth)
        visible = np.isfinite(depth) & (depth > .05) & (depth < 6.)
        colored = visible & (np.ptp(rgb.astype(float), axis=2) > 15)
        if not cv2.imwrite(str(output / 'image.png'), rgb[:, :, ::-1]):
            raise OSError('could not save Genesis image')
        result = dict(genesis=version('genesis-world'), role=role, gpu=gpu,
                      revision=artifact.revision, visible=int(visible.sum()),
                      colored=int(colored.sum()), entities=sorted(entities))
        if contact:
            result["floor_xy_m"] = [x, y]
            result["collision_geoms"] = len(entities['environment_collision'].geoms)
            heights = []
            hits = 0
            for _ in range(75):
                scene.step()
                heights.append(float(ball.get_pos().reshape(-1)[2].item()))
                contacts = ball.get_contacts(with_entity=entities['environment_collision'], is_padded=True)
                hits += int(contacts['valid_mask'].any().item())
            result.update(contact_ticks=hits, minimum_z=min(heights), final_z=heights[-1])
        (output / 'render.json').write_text(json.dumps(result, indent=2) + '\n')
        print(result, flush=True)
        if result["colored"] < 100:
            raise ValueError("no evidence of non-grey surface in the synthetic fixture")
        if contact and (hits == 0 or abs(heights[-1] - .05) > .015 or min(heights) < .025):
            raise ValueError("sphere failed to settle on reconstructed floor")
    finally:
        gs.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--contact", action="store_true")
    parser.add_argument("--floor-xy", type=float, nargs=2, default=(1., 0.), metavar=("X", "Y"))
    parser.add_argument("--role", choices=("physics", "hand-eye", "observer"), required=True)
    args = parser.parse_args()
    probe(args.manifest, args.output, args.revision, args.role, gpu=args.gpu, contact=args.contact,
          floor_xy=args.floor_xy)
