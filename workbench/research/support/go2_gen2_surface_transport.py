"""Public D2-only input probes for friction and a moving carried load.

Generate no actor assignments or development approvals. A batch shares one
inertial model. Each of its eight rail paths still needs its own certificate.
"""
from random import Random

from ..experiments.go2_robust_factor_design import COMMANDS
from .go2_gen2_surface_commands import case_for as drive_for

SEED = 2703225
SPLIT = "surface_transport"
STRATUM = "friction_load_arm"
LOADS = (("G", .375), ("H", .75), ("G", .50), ("H", 1.))
# (stroke in mm, one-way time in 100 Hz samples). The last entry uses
# the certified S-curve to reach 65% without exceeding the acceleration cap.
STROKES = ((20, 125), (32, 154), (44, 169), (56, 181),
           (68, 194), (80, 212), (92, 223), (100, 198))


def _material(spec):
    a, b = spec["before"], spec["after"]
    if a == b:
        return "low" if a < .8 else "high"
    return "up" if a < b else "down"


def allocations(index, *, seed=SEED, split=SPLIT):
    """Return unexpanded plans for one assembly, in the canonical key order."""
    if type(index) is not int or not 0 <= index < len(LOADS):
        raise ValueError("invalid stage-three transport batch")
    mode, kg = LOADS[index]
    drives = {key: drive_for(seed=seed, split=split, stratum=STRATUM, index=index, key=key)
              for key in COMMANDS}
    # Each material gets one short and one long stroke per batch. Rotate
    # across the four loads so each individual stroke meets all four maps.
    stream = repr(("transport_rail", seed, split))
    order = Random(stream).sample(("low", "high", "up", "down"), 4)
    # Don't use the plant index directly. It also selects a row of the
    # surface design, which can tie a direction to the same stroke.
    rotation = Random(stream + "/slots").sample(range(4), 4)[index]
    strokes = {}
    for i, treatment in enumerate(order):
        pair = [k for k, c in drives.items() if _material(c["gen2_surface"]) == treatment]
        if len(pair) != 2:
            raise ValueError("unbalanced transport materials")
        Random(f"{stream}/{index}/{treatment}").shuffle(pair)
        slot = (rotation + i) % 4
        strokes[pair[0]], strokes[pair[1]] = STROKES[slot], STROKES[slot+4]
    return [dict(index=index, key=k, split=split, mode=mode, mass_kg=kg,
                 span_mm=strokes[k][0], half_ticks=strokes[k][1], drive=c)
            for k, c in drives.items()]


def _case(plan):
    from ..experiments.go2_compound_domains import certify_arm
    from ..experiments.go2_gen2_payload import MODEL, compose_urdf
    from ..experiments.go2_gen2_physics import trajectory
    from ..experiments.go2_gen2_static import check_xml
    from ..experiments.go2_gen2_surface_rail import rail_certificate, validate_rail
    from ..experiments.go2_repair_evaluation import controller
    from .go2_gen2_stage_two_development import scene_id

    drive, half = plan["drive"], plan["half_ticks"]
    q, cert = rail_certificate(plan["span_mm"], half, release=drive["n"])
    rail = cert["rail"]
    start = rail["settle"] + 1
    probe = dict(rail["checks"], q=q[start:start+2*half+1].tolist(), half_ticks=half,
                 axis=0, trace_substeps=False, pulse_tick=None, point=None, arm="axis")
    binding = dict(approval=cert, path_sha256=cert["path_sha256"]) if plan["mode"] == "H" else {}
    xml, report = compose_urdf(plan["mode"], plan["mass_kg"], **binding)
    plant = dict(static_pose=q[0].tolist(), certificate=cert, expected=report, robot_xml=xml.decode())
    check_xml(MODEL.read_bytes(), plant)
    case = controller(dict(
        drive, name=f"surface3-carry-{plan['index']}-{plan['key']}",
        split=plan["split"], stratum=STRATUM, analysis_only=True, promote=False,
        gen2_first=True, gen2_stage_two=True, gen2_stage_three=True, gen2_diagonal_catch=True,
        gen2_terminal="angular135", dynamic=True, domain="gen2-arm", arm_diagnostics=True,
        gen2_dynamic_support="carriage", arm_certificate=certify_arm(),
        gen2_probe=probe, gen2_carry=plant), "D2")
    validate_rail(case, trajectory(case))
    case["scene"] = scene_id(case)
    return case


def case_for(index, key, *, seed=SEED, split=SPLIT):
    """Build a single diagnostic scene without applying a virtual load to Sim."""
    if key not in COMMANDS:
        raise ValueError("invalid transport direction")
    return _case(allocations(index, seed=seed, split=split)[COMMANDS.index(key)])


def materialize(index, *, seed=SEED, split=SPLIT):
    """Build the eight certified inputs for one D2-only acquisition."""
    from ..experiments.go2_gen2_carry import common_plant

    cases = [_case(p) for p in allocations(index, seed=seed, split=split)]
    common_plant(cases)
    if len({c["scene"] for c in cases}) != len(COMMANDS):
        raise ValueError("repeated transport input")
    return cases
