"""Independent sphere drops on a reconstructed straight-duct map in Genesis."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np


def probes():
    floor = [(x/100, y/100, 0.) for x in range(-80, 61, 20) for y in range(-90, 91, 15)]
    return np.asarray(floor + [(x, 0., .36) for x in (1.1, 1.45, 1.8)])


def classify(positions, contacts):
    points = probes()
    if (positions.shape != (75, len(points), 3) or contacts.shape != positions.shape[:2]
            or contacts.dtype != bool or not np.isfinite(positions).all()):
        raise ValueError("invalid probe records")
    z = positions[:, :, 2] - points[:, 2]
    good = contacts.any(axis=0) & (abs(z[-1]-.05) <= .015) & (z.min(axis=0) >= .025)
    return [dict(x=x, y=y, surface_m=h, supported=bool(good[i]), contact_ticks=int(contacts[:, i].sum()),
                 min_height_m=float(z[:, i].min()), final_height_m=float(z[-1, i]),
                 drift_xy_m=float(np.linalg.norm(positions[-1, i, :2]-[x, y])))
            for i, (x, y, h) in enumerate(points)]


def run(manifest, revision, output):
    import genesis as gs
    import torch
    from elesim_sim.simulation.scene_artifact import add_scene_artifact, verify_built_environment
    from elesim_protocol.environment_artifact import EnvironmentArtifact

    output.mkdir(parents=True, exist_ok=False)
    gs.init(backend=gs.gpu, logging_level="warning", seed=0)
    try:
        if gs.device.type != "cuda" or torch.cuda.device_count() != 1:
            raise RuntimeError("requires exactly one visible GPU")
        points = probes()
        scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=.01, substeps=4))
        artifact, entities = add_scene_artifact(scene, gs, manifest, expected_revision=revision, collision=True)
        if not isinstance(artifact, EnvironmentArtifact):
            raise ValueError("expected SLAM environment")
        ball = scene.add_entity(gs.morphs.Sphere(pos=(0., 0., .18), radius=.05))
        scene.build(n_envs=len(points))
        verify_built_environment(artifact, entities)
        if any(isinstance(m, gs.morphs.Plane) for e in scene.entities for m in e.desc.morphs):
            raise RuntimeError("unexpected support plane")
        collider = entities["environment_collision"]
        starts = points + [0., 0., .18]
        ball.set_pos(torch.as_tensor(starts, device=gs.device, dtype=gs.tc_float))
        np.testing.assert_allclose(ball.get_pos().cpu().numpy(), starts, atol=1e-6)
        positions, contacts = [], []
        for _ in range(75):
            scene.step()
            positions.append(ball.get_pos().cpu().numpy().copy())
            valid = ball.get_contacts(with_entity=collider, is_padded=True)["valid_mask"]
            if valid.ndim != 2 or valid.shape[0] != len(points):
                raise ValueError(f"unexpected contact layout {valid.shape}")
            contacts.append(valid.any(dim=1).cpu().numpy().copy())
        xyz, mask = np.stack(positions), np.stack(contacts)
        rows = classify(xyz, mask)
        np.savez(output/"drops.npz", points=points, positions=xyz, contacts=mask)
        result = dict(revision=artifact.revision, collision=sha256(artifact.collision_file.read_bytes()).hexdigest(),
                      inspection=artifact.inspection_file is not None, grids=len(collider.geoms),
                      genesis=version("genesis-world"), gpu=torch.cuda.get_device_name(), probes=rows)
        (output/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        print("floor", sum(r["supported"] for r in rows[:-3]), "of", len(rows)-3, "duct", rows[-3:])
    finally:
        gs.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("revision")
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
