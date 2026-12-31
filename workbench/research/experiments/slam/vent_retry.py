"""Explicitly retry a synthetic vent pair with the original Pilot patch proposals."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from elesim_pilot.slam.export import filter_patches
from elesim_pilot.slam.surface import build_surface
from elesim_protocol.environment_artifact import EnvironmentArtifact, MAX_COLLISION_SHELLS
from elesim_protocol.scene_artifact import regular_file
from .vent_live_pair import _compare, _scene


def _proposal(pair, summary, side):
    root = pair / side / "environment"
    report = json.loads(regular_file(root/"report.json", 4 << 20))
    artifact = EnvironmentArtifact.load(root/"bundle/scene.json")
    if (not report["patches"].get("retry") or report["patches"]["min_area_m2"] != 0
            or artifact.revision != report["revision"] or report["revision"] != summary[side]["revision"]
            or report["sensor_digest"] != summary[side]["sensor_digest"]
            or report["surface_voxel_m"] != summary["surface_voxel_m"]
            or sha256(artifact.collision_file.read_bytes()).hexdigest() != summary[side]["collision_sha256"]):
        raise ValueError("invalid source for collision retry")
    return report


def run(pair, sensors, output, *, wrist_gaps=False):
    raw = regular_file(pair/"comparison.json", 4 << 20)
    summary = json.loads(raw)
    stress = summary.get("stress", {})
    if (stress.get("synthetic") is not True or "retry" in summary
            or stress.get("digest") != summary["original"] or not stress.get("parent")
            or stress["parent"] == stress["digest"]
            or summary["full"]["sensor_digest"] != summary["original"]
            or summary["blind"]["collision_sha256"] != summary["full"]["collision_sha256"]
            or any(output.resolve().is_relative_to(p.resolve()) for p in (pair, sensors))):
        raise ValueError("expected an original stress pair and a separate output")
    sides = ("blind", "full")
    proposals = {side: _proposal(pair, summary, side) for side in sides}
    patch = proposals["full"]["patches"]["retry"]
    if patch != proposals["blind"]["patches"]["retry"] or not 0 < patch["kept_patches"] <= MAX_COLLISION_SHELLS:
        raise ValueError("different or infeasible collision proposals")
    output.mkdir(parents=True, exist_ok=False)
    for side in sides:
        dest = output/side/"map"
        dest.mkdir(parents=True)
        for name in ("estimate.npz", "rays.npz", "report.json"):
            data = regular_file(pair/side/"map"/name, 128 << 20)
            if sha256(data).hexdigest() != proposals[side]["input_sha256"][name]:
                raise ValueError("replay changed after proposal")
            (dest/name).write_bytes(data)
    _compare(output/"full/map", output/"blind/map", photos=False)
    # Equal rays require just one independent check of the area threshold.
    # Keeping the same faces does not by itself authenticate the proposal.
    root = output/"full/map"
    with np.load(root/"estimate.npz", allow_pickle=False) as estimate, np.load(
            root/"rays.npz", allow_pickle=False) as rays:
        mesh = build_surface(estimate["points"], voxel_m=summary["surface_voxel_m"],
                             sensor_origins=rays["origins"])
    _, baseline = filter_patches(*mesh, summary["world_from_map"], 0.)
    if any(original["patches"] != baseline for original in proposals.values()):
        raise ValueError("collision proposal differs from original replay")
    for side, source in zip(sides, (pair/"blind/sensors", sensors)):
        scene, report = _scene(source, output/side, summary["surface_voxel_m"], inspection=side=="full",
                               proposal=proposals[side], wrist_gaps=wrist_gaps and side == "full")
        if (scene["sensor_digest"] != summary[side]["sensor_digest"]
                or report["patches"]["kept_patches"] != patch["kept_patches"]
                or report["world_from_map"] != summary["world_from_map"]
                or report["alignment"] != summary["alignment"]):
            raise ValueError("retried export does not match source")
        summary[side] = scene
        if side == "full":
            summary["inspection"] = report["inspection"]
    if (summary["blind"]["collision_sha256"] != summary["full"]["collision_sha256"]
            or summary["blind"]["observed_faces"] or summary["blind"]["baked_seq"]
            or summary["blind"]["faces"] != summary["full"]["faces"] or summary["inspection"]["collision"]):
        raise ValueError("retry altered the paired comparison")
    if wrist_gaps:
        summary["wrist_gaps"] = True
    summary["retry"] = dict(parent=sha256(raw).hexdigest(), proposal=patch,
                            revisions={side: proposals[side]["revision"] for side in sides})
    (output/"comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrist-gaps", action="store_true", help="check additional independent wrist views on the full side")
    for arg in ("pair", "sensors", "output"):
        parser.add_argument("--"+arg, required=True, type=Path)
    print(json.dumps(run(**vars(parser.parse_args()))["retry"], allow_nan=False))
