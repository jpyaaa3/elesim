"""Physical G-path checks after independent frozen-row and role verification.

The isolated worker has no geometry builder. It checks the supplied plant,
drive and full command clock here. Assembly also compares the rest of the
XML with the actual pristine model before loading it into the simulator.
"""
from hashlib import sha256
from xml.etree import ElementTree as ET

import numpy as np

if __package__:
    from .go2_gen2_grip_sweep import envelope, full_path
    from .go2_gen2_physics import trajectory
    from .go2_gen2_surface import surface
else:
    from go2_gen2_grip_sweep import envelope, full_path
    from go2_gen2_physics import trajectory
    from go2_gen2_surface import surface


# Pristine ZED Mini gripper_base inertial values in the link frame, SI.
_SOURCE = "a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157"
_MASS = .0866233367
_CENTER = np.array([.007382233, 0., -.016172105])
_INERTIA = np.array([[8.02295019e-5, 0., 1.38842598e-6],
                     [0., 3.11945189e-5, 0.], [1.38842598e-6, 0., 9.53372449e-5]])
_FLAGS = ("gen2_surface_field", "gen2_grip_sweep", "gen2_stage_two", "gen2_stage_three",
          "gen2_first", "gen2_diagonal_catch", "dynamic", "arm_diagnostics",
          "release_arm_servo", "analysis_only")
_FORBIDDEN = ("gen2_ideal", "gen2_walk_support", "gen2_static", "training_limit", "train_block",
              "correction", "cmd", "switch", "gen2_surface_roles", "pitch_feedback")


def _match(actual, expected, tolerance=1.e-12):
    a = np.asarray(actual, dtype=float)
    if a.shape != np.shape(expected) or not np.allclose(a, expected, atol=tolerance, rtol=0.):
        raise ValueError("inconsistent field gripper data")


def _plant(cfg, *, training=False):
    report = cfg["expected"]
    load = report["payload"]
    kg = load["mass_kg"]
    xml = cfg["robot_xml"].encode()
    mass_ok = type(kg) in (int, float) and (0. < kg <= .5 if training else kg in (.375, .5))
    if (report["mode"] != "G" or not mass_ok or report["source_sha256"] != _SOURCE
            or report["matched_sphere"] is not False or report["path_sha256"] is not None
            or "approval_sha256" in report or sha256(xml).hexdigest() != report["model_sha256"]):
        raise ValueError("invalid field gripper assembly")
    point = np.asarray(report["contact_m"])
    _match(point, [.02092, 0., -.073], 1.e-8)
    _match(load["center_m"], point)
    sphere = np.eye(3)*(2*kg*.02**2/5)
    _match(load["inertia_kg_m2"], sphere)
    combined = _MASS + kg
    center = (_MASS*_CENTER + kg*point)/combined
    delta = point - _CENTER
    tensor = _INERTIA + sphere + _MASS*kg/combined*(np.dot(delta, delta)*np.eye(3)-np.outer(delta, delta))
    grip = report["gripper_base"]
    _match(grip["mass_kg"], combined)
    _match(grip["center_m"], center)
    _match(grip["inertia_kg_m2"], tensor)
    root = ET.fromstring(xml)
    tag, = root.findall("./link[@name='gripper_base']/inertial")
    _match(tag.find("mass").attrib["value"], combined)
    _match(tag.find("origin").attrib["xyz"].split(), center)
    _match(tag.find("origin").attrib["rpy"].split(), np.zeros(3))
    values = tag.find("inertia").attrib
    _match([values[k] for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")], tensor[np.triu_indices(3)])
    _match(report["node9_fixed"]["mass_kg"], .2325121473+kg)
    _match(report["zero_pose"]["mass_kg"], sum(float(m.attrib["value"])
                                              for m in root.findall("./link/inertial/mass")), 1.e-10)
    return 0 if kg == .375 else 2


def _path(case):
    n = case["n"]
    if (not all(case.get(k) is True for k in _FLAGS) or any(k in case for k in _FORBIDDEN)
            or case.get("boot", True) is not True or case["promote"] is not False
            or case["path"] != "D2" or case["stratum"] != "friction_load_arm"
            or case["gen2_dynamic_support"] != "carriage" or case["domain"] != "gen2-arm"
            or case["gen2_terminal"] != "angular135" or case.get("pose", "home") != "home"
            or case.get("settle", 180) != 180 or case["tail"] != 300
            or type(n) is not int or not 470 <= n <= 517 or np.all(surface(case)[2] == .8)):
        raise ValueError("invalid field gripper drive")
    cfg, probe = case["gen2_carry"], case["gen2_probe"]
    index = _plant(cfg)
    prefix = case["gen2_screen"]+"-" if "gen2_screen" in case else ""
    key, split = case["key"], case["split"]
    if (key not in ("WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE")
            or case["name"] != f"{prefix}surface3-{split}-carry-{index}-{key}"):
        raise ValueError("wrong field gripper group")
    q = _sweep(case)
    path = full_path(q, n)
    if cfg["certificate"] != dict(scope="G-only tickwise development", path_samples=len(path),
                                  model_sha256=_SOURCE, path_sha256=sha256(path.tobytes()).hexdigest()):
        raise ValueError("different full field gripper path")
    return path


def _sweep(case):
    cfg, probe = case["gen2_carry"], case["gen2_probe"]
    q = trajectory(case)
    half = probe["half_ticks"]
    gaps = np.asarray(probe["body_floor_min_mm"])
    margin = probe["legacy_segment"]["minimum_margin_m"]
    if (not 210 <= half <= 220 or probe["arm"] != "sweep" or probe["axes"] != [0, 1, 2, 3]
            or probe["trace_substeps"] is not False or probe["pulse_tick"] is not None
            or probe["point"] is not None or not np.array_equal(cfg["static_pose"], q[0])
            or not all(probe[k]["accepted"] is True for k in ("pilot_tickwise", "sim_samples", "legacy_segment"))
            or gaps.shape != (2,) or not np.isfinite(gaps).all() or gaps.min() <= 20.
            or not np.isfinite(margin) or margin <= 0.):
        raise ValueError("uncertified field gripper motion")
    # envelope checks both analytic and sampled bounds. Reconstruct its
    # quintic premise independently of the submitted target hash.
    k = np.arange(half+1, dtype=np.int64)
    u = k**3*(10*half**2 - 15*half*k + 6*k**2)/half**5
    _match(q[:half+1], q[0] + np.outer(u, q[half]-q[0]), 1.e-14)
    _match(probe["peak"], q[half])
    _match(probe["peak_abs_speed"], abs(np.diff(q, axis=0)).max(axis=0)/.01)
    for field, value in envelope(q).items():
        _match(probe[field], value)
    return q


def training_path(case):
    """Reconstruct a signed or preflight G sweep on the original stop clock."""
    n = case.get("n")
    flags = _FLAGS[1:-1]
    excluded = set(_FORBIDDEN) - {"train_block", "training_limit"}
    excluded.update(("gen2_surface_field", "gen2_field_roles", "gen2_screen", "analysis_only",
                     "promote", "ablate", "gen2_stage_four", "gen2_impacts"))
    if (case.get("split") != "train" or not all(case.get(k) is True for k in flags)
            or excluded.intersection(case) or case.get("boot", True) is not True
            or case.get("path") != "D2" or case.get("stratum") != "friction_load_arm"
            or case.get("gen2_dynamic_support") != "carriage" or case.get("domain") != "gen2-arm"
            or case.get("gen2_terminal") != "angular135" or case.get("pose", "home") != "home"
            or case.get("settle", 180) != 180 or case.get("tail") != 300
            or type(n) is not int or not 470 <= n <= 517 or np.all(surface(case)[2] == .8)):
        raise ValueError("invalid training gripper drive")
    cfg = case["gen2_carry"]
    _plant(cfg, training=True)
    # Geometry was certified on the moving segment. Rebuild its timing
    # separately so a stale Home dwell cannot move the release event.
    raw = dict(case)
    stamp = raw.pop("gen2_brake_sweep", None)
    q = _sweep(raw)
    path = full_path(q, n)
    if "gen2_brake_sweep" in case:
        half = len(q)//2
        start = n - 3*half//2
        last = start + 2*half
        original = sha256(path.tobytes()).hexdigest()
        path[:] = q[0]
        path[181+start:182+last] = q
        expected = dict(start=start, last=last, release=n, source_sha256=original,
                        path_sha256=sha256(path.tobytes()).hexdigest())
        if (stamp != expected or any(type(stamp[k]) is not int for k in ("start", "last", "release"))
                or half % 2 or start < 0 or not n < last < n+200):
            raise ValueError("invalid training gripper timing")
    if cfg["certificate"] != dict(scope="G-only tickwise training", path_samples=len(path),
                                  model_sha256=_SOURCE, path_sha256=sha256(path.tobytes()).hexdigest()):
        raise ValueError("different full training gripper path")
    return path


def gripper_path(case):
    """Return every 100 Hz sample from initial Stand through final hold."""
    try:
        return _path(case)
    except (KeyError, TypeError, IndexError, AttributeError, ET.ParseError, OverflowError) as exc:
        raise ValueError("incomplete field gripper input") from exc
