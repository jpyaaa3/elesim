"""Stage-three D100 carriage paths on a flat floor with variable friction.

Offline generation uses Pilot and Sim. The staged worker reconstructs the
approved targets and actuator bounds without importing either application.
"""
from hashlib import sha256
from math import isfinite, sqrt
from xml.etree import ElementTree as ET

import numpy as np


_SPEED = .149766
_ACCEL = .1072885
_START_MM = -2
_ANGLES = (-10.5, -169.5)
_CONTACTS = ["node3", "gripper_base"]
_CHECKS = ("pilot_direct", "pilot_tickwise", "sim_samples", "legacy_segment")


def _initial():
    return np.r_[_START_MM * .001, np.deg2rad(-90.), np.deg2rad(_ANGLES) / 5.]


def _travel(span_mm, half_ticks):
    if (type(span_mm) not in (int, float) or not 20 <= span_mm <= 100
            or type(half_ticks) is not int or not 1 <= half_ticks <= 626):
        raise ValueError("invalid stage-three stroke")
    h = half_ticks
    length = span_mm * .001
    duration = h * .01
    if span_mm == 100 and h == 198:
        # A quintic cannot reach the 65% endpoint within the acceleration
        # limit. Ramp acceleration over four samples on both sides of a
        # plateau, then mirror the motion about the middle of the cruise.
        profile = "s_curve"
        fraction = .65
        speed = fraction * _SPEED
        ramp = .04
        rise = duration - length / speed
        accel = speed / (rise - ramp)
        if not 2*ramp < rise < duration/2:
            raise ValueError("invalid acceleration plateau")

        def distance(i):
            if 2*i > h:
                return length - distance(h-i)
            t = .01*i
            if t >= rise:
                return speed * (t - rise/2)
            # Integrate the piecewise-linear acceleration twice.
            return accel/(6*ramp) * (t**3 - max(0., t-ramp)**3
                                     - max(0., t-rise+ramp)**3)
    else:
        profile = "quintic"
        fraction = 1.875*length/(duration*_SPEED)
        accel = 10/sqrt(3)*length/duration**2

        def distance(i):
            return float(span_mm)*i**3*(10*h*h-15*i*h+6*i*i)/(1000*h**5)

    if not (.20 <= fraction <= .65 and accel <= _ACCEL):
        raise ValueError("stage-three speed or acceleration")
    points = np.array([distance(i) for i in range(h+1)])
    sweep = np.r_[points, points[-2::-1]]
    velocity = np.diff(sweep, prepend=0., append=0.) * 100.
    if (not (np.diff(points) > 0.).all() or abs(points[-1] - length) > 1e-12
            or not .20 <= abs(velocity).max()/_SPEED <= .65 + 1.e-12
            or abs(np.diff(velocity)).max()*100. > _ACCEL):
        raise ValueError("stage-three sampled drive limit")
    return sweep, dict(profile=profile, span_mm=span_mm, half_ticks=h,
                       speed_fraction=fraction, peak_accel=accel)


def _path(pose, span_mm, half_ticks, settle, release, tail):
    sweep, spec = _travel(span_mm, half_ticks)
    if (type(settle) is not int or settle != 180 or type(tail) is not int or tail != 300
            or type(release) is not int or release < len(sweep)
            or not np.array_equal(pose, _initial())):
        raise ValueError("stage-three start pose or rail clock")
    path = np.tile(np.asarray(pose, dtype="<f8"), (settle + release + tail + 1, 1))
    samples = path[settle+1:settle+1+len(sweep)]
    samples[:, 0] -= sweep
    return path, samples, dict(spec, settle=settle, release=release,
                               sweep_sha256=sha256(samples.tobytes()).hexdigest())


def rail_path(pose, span_mm, half_ticks, *, settle=180, release=470, tail=300):
    """Return all commanded samples, including warm-up and post-stop hold."""
    return _path(pose, span_mm, half_ticks, settle, release, tail)[0]


def _check_clearance(checks):
    if not all(checks[k]["accepted"] is True for k in _CHECKS):
        raise ValueError("stage-three rail path denied")
    margins = [*checks["body_floor_min_mm"], 1000*checks["legacy_segment"]["minimum_margin_m"]]
    if (len(margins) != 3 or not all(map(isfinite, margins))
            or min(margins[:2]) <= 20. or margins[2] <= 0.):
        raise ValueError("stage-three rail clearance")
    return min(margins[0]-20., margins[1]-20., margins[2])


def rail_certificate(span_mm, half_ticks, *, index=42, settle=180, release=470):
    """Certify one rigid grasp after attachment. Walking needs a separate audit."""
    from ..support.go2_gen2_development import settings
    from .go2_gen2_arm import diagnose
    from .go2_gen2_hug import MODEL, geometry, static_certificate

    if index != 42 or tuple(float(a[0]) for a in settings()) != (_SPEED, _ACCEL):
        raise ValueError("unregistered stage-three anchor or servo profile")
    path, samples, spec = _path(_initial(), span_mm, half_ticks, settle, release, 300)
    rail = ET.parse(MODEL).find("./joint[@name='j_plate_housing']")
    limit = rail.find("limit")
    if (rail.get("type") != "prismatic" or rail.find("axis").get("xyz") != "1 0 0"
            or path[:, 0].min() < float(limit.get("lower"))
            or path[:, 0].max() > float(limit.get("upper"))):
        raise ValueError("unsupported rail geometry")
    # Reuse the forward/inverse solver branch and contact identity. The old
    # -20 mm start would hit the Pilot self-collision guard at full stroke.
    # Recompute both endpoints and the continuous bound at the shifted start.
    _, anchor = static_certificate(index=index, ticks=3)
    if (anchor["contact_links"] != _CONTACTS or tuple(anchor["q_deg"]) != _ANGLES
            or anchor["diameter_mm"] != 100 or anchor["height_m"] != .2):
        raise ValueError("different held object")
    start = geometry(index, linear_mm=_START_MM)
    end = geometry(index, linear_mm=_START_MM-span_mm)
    if not np.allclose(np.subtract(start["center"], end["center"]), [span_mm, 0., 0.],
                       atol=1.e-8, rtol=0):
        raise ValueError("non-rigid cylinder translation")
    # All collision meshes except the plate follow the same rigid carriage.
    for name, gap in start["gaps"].items():
        if name != "plate" and not np.allclose(gap, end["gaps"][name], atol=1.e-8, rtol=0):
            raise ValueError("non-rigid carriage")
    contacts = [start["gaps"][name] for name in _CONTACTS]
    if not all(-2. <= lo <= hi + 1.e-8 and hi <= 2. for lo, hi in contacts):
        raise ValueError("unverified cylinder contact")
    report = diagnose(half_ticks, paths_in={"loaded": samples})
    checks = report["paths"]["loaded"]
    if checks["target_sha256"] != spec["sweep_sha256"]:
        raise ValueError("different clearance trace")
    axis = np.asarray(start["axis"])
    floor = (1000*report["base_height_m"] + start["center"][2]
             - abs(axis[2])*start["height_mm"]/2 - np.linalg.norm(axis[:2])*start["diameter"]/2)
    # Continuous lower bound for fixed bodies and initial leg positions.
    clearance = min(_check_clearance(checks), floor - 20.,
                    min(start["body"].values()) - span_mm - 20.,
                    start["gaps"]["plate"][0] - span_mm, anchor["solver"]["preparation_margin_mm"],
                    *(gap[0] for name, gap in start["gaps"].items() if name not in _CONTACTS))
    if not isfinite(clearance) or clearance <= 0.:
        raise ValueError("insufficient continuous clearance")
    return path, dict(anchor, path_samples=len(path), path_sha256=sha256(path.tobytes()).hexdigest(),
                      contact_errors_mm=[[hi for lo, hi in contacts]] * len(path),
                      clearance_margin_mm=[float(clearance)] * len(path),
                      rail=dict(spec, checks=checks),
                      scope="stage-three rigid rail on nominal legs, measured walking audit required")


def validate_rail(case, samples):
    """Reconstruct registered samples before and after the isolated Sim run."""
    plant = case["gen2_carry"]
    cert = plant["certificate"]
    spec, probe = cert["rail"], case["gen2_probe"]
    if (not isinstance(case.get("gen2_surface"), dict)
            or case.get("gen2_first") is not True or case.get("dynamic") is not True
            or case.get("release_arm_servo") is not True or case.get("domain") != "gen2-arm"
            or case.get("gen2_dynamic_support") != "carriage" or case.get("gen2_ideal")
            or "gen2_walk_support" in case or cert["anchor_index"] != 42
            or tuple(cert["q_deg"]) != _ANGLES or cert["contact_links"] != _CONTACTS
            or cert["diameter_mm"] != 100 or cert["height_m"] != .2):
        raise ValueError("invalid stage-three moving load")
    path, expected, clock = _path(plant["static_pose"], spec["span_mm"], spec["half_ticks"],
                                   case.get("settle", 180), case["n"], case["tail"])
    checks = spec["checks"]
    _check_clearance(checks)
    if (spec != dict(clock, checks=checks) or probe["half_ticks"] != clock["half_ticks"]
            or probe["axis"] != 0 or probe["arm"] != "axis" or probe["trace_substeps"] is not False
            or probe["point"] is not None or probe["pulse_tick"] is not None
            or not all(probe.get(k) == v for k, v in checks.items())
            or checks["target_sha256"] != clock["sweep_sha256"]
            or cert["path_samples"] != len(path) or cert["path_sha256"] != sha256(path.tobytes()).hexdigest()
            or not np.array_equal(samples, expected) or not np.array_equal(probe["q"], expected)):
        raise ValueError("different stage-three rail trajectory")
    return path
