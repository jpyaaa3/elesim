"""Generate two paired D2-only gripper diagnostics outside the A/B panels."""
from hashlib import sha256

import numpy as np

from ..experiments.go2_gen2_carry import common_plant
from ..experiments.go2_gen2_grip_sweep import ACCEL, MASSES, SPEED, envelope, full_path
from ..experiments.go2_gen2_payload import MODEL, compose_urdf
from ..experiments.go2_gen2_physics import trajectory
from ..experiments.go2_gen2_static import check_xml
from .go2_gen2_development import certify_arm, controller, diagnose, settings
from .go2_gen2_second_screen import sweep
from .go2_gen2_stage_two_development import scene_id
from .go2_gen2_surface_transport import COMMANDS, STRATUM, drive_for


HALF = 210
SPLIT = "grip_sweep"
# Linear mm, roll degrees, then total bends over five joints each.
STROKES = ((78, 76, 56, -52), (72, -68, 48, -57), (56, 48, 51, -42), (64, -56, 43, -55),
           (45, 40, 35, -42), (58, -45, 38, -41), (75, 62, 51, -49), (74, -80, 58, -58))


def _rows():
    limits = settings()
    if not np.allclose(limits, (SPEED, ACCEL), rtol=0, atol=1.e-14):
        raise ValueError("changed servo settings")
    paths = {k: sweep(HALF, *s) for k, s in zip(COMMANDS, STROKES, strict=True)}
    options = {k: envelope(q) for k, q in paths.items()}
    checks = diagnose(HALF, paths_in=paths)["paths"]
    for index, mass in enumerate(MASSES):
        xml, report = compose_urdf("G", mass)
        panel = []
        for key, q in paths.items():
            # Identical input across masses, including switch phase and ground.
            drive = drive_for(seed=2703276, split=SPLIT, stratum=STRATUM, index=0, key=key)
            full = full_path(q, drive["n"])
            probe = dict(checks[key], **options[key], q=q.tolist(), arm="sweep",
                         trace_substeps=False, pulse_tick=None, point=None)
            if not probe["legacy_segment"]["minimum_margin_m"] > 0:
                raise ValueError("no continuous collision margin")
            cert = dict(scope="G-only tickwise diagnostic", path_samples=len(full),
                        path_sha256=sha256(full.tobytes()).hexdigest(),
                        model_sha256=report["source_sha256"])
            plant = dict(static_pose=q[0].tolist(), certificate=cert, expected=report, robot_xml=xml.decode())
            check_xml(MODEL.read_bytes(), plant)
            case = controller(dict(
                drive, name=f"grip4-{index}-{key}", split=SPLIT, stratum=STRATUM,
                analysis_only=True, promote=False, gen2_grip_sweep=True,
                gen2_first=True, gen2_stage_two=True, gen2_stage_three=True, gen2_diagonal_catch=True,
                gen2_terminal="angular135", dynamic=True, domain="gen2-arm", arm_diagnostics=True,
                gen2_dynamic_support="carriage", arm_certificate=certify_arm(),
                gen2_probe=probe, gen2_carry=plant), "D2")
            trajectory(case)
            case["scene"] = scene_id(case)
            panel.append(case)
        yield panel


def panels():
    pairs = list(_rows())
    for rows in pairs:
        common_plant(rows)
    if len({c["scene"] for rows in pairs for c in rows}) != 2*len(COMMANDS):
        raise ValueError("repeated scene")
    return pairs
