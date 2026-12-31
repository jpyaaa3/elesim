"""Prepare stage-three loaded development inputs without selecting actors.

A gripper load moves on all four axes. A D100 object moves on the certified
carriage, preserving both contacts. The caller must register the resulting
inputs and check the actual motion independently in the physical worker.
"""
from hashlib import sha256
from random import Random

import numpy as np

from ..experiments.go2_gen2_carry import common_plant
from ..experiments.go2_gen2_grip_sweep import ACCEL, SPEED, envelope, full_path
from ..experiments.go2_gen2_payload import MODEL, compose_urdf
from ..experiments.go2_gen2_physics import trajectory
from ..experiments.go2_gen2_static import check_xml
from . import go2_gen2_surface_transport as transport
from .go2_gen2_development import certify_arm, controller, diagnose, settings
from .go2_gen2_grip_sweep import STROKES, sweep
from .go2_gen2_stage_two_development import COMMANDS, scene_id


# Each material gets one short and one long stroke with opposite roll signs.
# Reuse the tested G endpoints, assigning them through the same Latin square
# that selects the two D100 rail lengths for each material.
_GRIP = dict(zip(transport.STROKES, (STROKES[i] for i in (4, 5, 2, 3, 7, 6, 1, 0)), strict=True))


def allocations(drives, *, index, seed, split):
    """Bind only the supplied immutable drives, before checking any geometry."""
    plans = transport.allocations(index, seed=seed, split=split)
    if tuple(drives) != tuple(p["drive"] for p in plans):
        raise ValueError("changed stage-three loaded drive or order")
    if plans[0]["mode"] == "G":
        # A single duration within each batch allows all paths to be checked
        # together. Distinct values change the 100 Hz trajectory across loads.
        halves = Random(repr(("field_grip", seed, split))).sample(range(210, 221), 2)
        for p in plans:
            p["stroke"] = _GRIP[p.pop("span_mm"), p["half_ticks"]]
            p["half_ticks"] = halves[index//2]
    return plans


def gripper_paths(plans):
    """Check the common assembly and each sampled sweep before assigning a role."""
    if not np.allclose(settings(), (SPEED, ACCEL), rtol=0, atol=1.e-14):
        raise ValueError("changed servo settings")
    half = plans[0]["half_ticks"]
    if (len(plans) != len(COMMANDS) or any(p["mode"] != "G" or p["half_ticks"] != half
            or p["mass_kg"] != plans[0]["mass_kg"] for p in plans)):
        raise ValueError("mixed four-axis assembly or clock")
    paths = {p["key"]: sweep(half, *p["stroke"]) for p in plans}
    limits = {key: envelope(q) for key, q in paths.items()}
    report = diagnose(half, paths_in=paths)
    if (report["dt"] != .01 or report["half_ticks"] != half or report["assembly"] != "zed-mini"
            or set(report["paths"]) != set(COMMANDS)):
        raise ValueError("incomplete four-axis geometry checks")
    xml, inertia = compose_urdf("G", plans[0]["mass_kg"])
    for p in plans:
        key = p["key"]
        q = paths[key]
        checks = report["paths"][key]
        # pilot_direct describes an unused endpoint jump. The worker must
        # deliver each certified sample and never command the peak directly.
        gaps = np.asarray(checks["body_floor_min_mm"])
        margin = checks["legacy_segment"]["minimum_margin_m"]
        if (not all(checks[k]["accepted"] is True for k in
                    ("pilot_tickwise", "sim_samples", "legacy_segment"))
                or gaps.shape != (2,) or not np.isfinite(gaps).all() or gaps.min() <= 20.
                or not np.isfinite(margin) or margin <= 0.):
            raise ValueError("four-axis path failed clearance")
        probe = dict(checks, **limits[key], q=q.tolist(), arm="sweep",
                     trace_substeps=False, pulse_tick=None, point=None)
        if checks["target_sha256"] != sha256(q.astype("<f8").tobytes()).hexdigest():
            raise ValueError("different four-axis clearance trace")
        yield p, q, probe, xml, inertia


def _gripper(plans):
    cases = []
    for p, q, probe, xml, inertia in gripper_paths(plans):
        drive = p["drive"]
        full = full_path(q, drive["n"])
        cert = dict(scope="G-only tickwise development", path_samples=len(full),
                    path_sha256=sha256(full.tobytes()).hexdigest(), model_sha256=inertia["source_sha256"])
        plant = dict(static_pose=q[0].tolist(), certificate=cert, expected=inertia, robot_xml=xml.decode())
        check_xml(MODEL.read_bytes(), plant)
        case = controller(dict(
            drive, split=p["split"], stratum=transport.STRATUM, analysis_only=True, promote=False,
            gen2_grip_sweep=True, gen2_first=True, gen2_stage_two=True, gen2_stage_three=True,
            gen2_diagonal_catch=True, gen2_terminal="angular135", dynamic=True, domain="gen2-arm",
            arm_diagnostics=True, gen2_dynamic_support="carriage", arm_certificate=certify_arm(),
            gen2_probe=probe, gen2_carry=plant), "D2")
        if not np.array_equal(trajectory(case), q):
            raise ValueError("changed four-axis path")
        cases.append(case)
    return cases


def materialize(drives, *, index, seed, split):
    """Return an ordered, pre-role D2 batch for one certified physical model."""
    plans = allocations(drives, index=index, seed=seed, split=split)
    mode, mass = transport.LOADS[index]
    if mode == "G":
        cases = _gripper(plans)
    else:
        cases = [transport._case(plan) for plan in plans]
        common_plant(cases)
    for case, key in zip(cases, COMMANDS, strict=True):
        actual = case["gen2_carry"]["expected"]
        if (case["key"] != key or actual["mode"] != mode or actual["payload"]["mass_kg"] != mass
                or case["path"] != "D2" or case["tail"] != 300
                or not case["release_arm_servo"] or not case["analysis_only"] or case["promote"]):
            raise ValueError("incorrect development assembly or drive")
        case.update(name=f"surface3-{split}-carry-{index}-{key}", seed=seed, gen2_surface_field=True)
        case["scene"] = scene_id(case)
    if len({c["scene"] for c in cases}) != len(COMMANDS):
        raise ValueError("repeated development input")
    return cases
