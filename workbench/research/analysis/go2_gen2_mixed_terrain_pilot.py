"""Public mixed-plant readback for one unforced, plain and traced triple."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_functional_stop import analyze as stop
from .go2_gen2_grip_sweep import _spheres
from .go2_gen2_impact_calibration import replay_counts
from .go2_gen2_impact_readback import verify_pair
from .go2_gen2_impact_response import response
from .go2_gen2_impact_timing import timing
from .go2_gen2_mixed_terrain import audit, impact
from .go2_gen2_phase_motion import _measure
from .go2_gen2_screen import NATIVE, STAND, STAND_FILE, digest, replay
from .go2_gen2_stage_two_transport import tracking
from ..experiments import go2_gen2_mixed_terrain_pilot as roles
from ..experiments.go2_gen2_surface_phase_path import commanded_path
from ..experiments.go2_robust_terrain import Course, require


def _clearance(z, t):
    """Conservative 100 Hz signed floor margin for the 347 planning spheres."""
    terrain = Course(t)
    # All pilot fields are constant across the transverse axis. The maximum
    # piecewise-linear slope bounds distance to the graph from each centre.
    gradient = max(np.abs(np.diff(terrain.grid, axis=i)).max() for i in (0, 1))/terrain.dx
    norm = np.hypot(1., gradient)
    names = list(z["links"])
    samples = z["held_samples"]
    split = 14 + len(names)*3
    xyz = samples[:, 14:split].reshape(len(samples), -1, 3)
    q = samples[:, split:].reshape(len(samples), -1, 4)
    minimum = np.inf
    for name, spheres in _spheres().items():
        j = names.index(name)
        rot = Rotation.from_quat(q[:, j, [1, 2, 3, 0]]).as_matrix()
        points = xyz[:, j, None]+spheres[:, :3] @ rot.transpose(0, 2, 1)
        xy = points[:, :, :2]
        require(terrain.contains(xy).all(), "arm outside measured terrain")
        margin = (points[:, :, 2]-terrain.interpolate(xy))/norm-spheres[:, 3]
        minimum = min(minimum, float(margin.min()))
    return minimum*1000


def _read(case, z, ref):
    actor = case["gen2_screen"]
    registered = roles.check_role(case, actor)
    surface = audit(z, case)
    require(str(z["rl_checkpoint"]) == roles.WEIGHTS[actor] and not len(z["attempts"])
            and bool(z["boot"]), "different actor or predictive solver intervention")
    replay(z, Path(case["robust"]["path"]), ref["feet"])
    tracking(z, case)
    # The phase790 arm geometry compares held_samples to absolute base poses.
    # Preserve the unmodified local safety log for the separate Stand verdict.
    raw = dict(z)
    world = raw["terrain_world"]
    rows = raw["rows"].copy()
    rows[:, 1:4] = world[:, 0]
    rows[:, 44:56] = world[:, 1:].reshape(len(rows), 12)
    raw["rows"] = rows
    motion = _measure(case, raw, registered, commanded_path(registered))
    floor = _clearance(raw, case["gen2_terrain"])
    return dict(terrain=surface, motion=motion, terrain_floor_bound_mm=floor,
                exposed=bool(surface["complete"] and surface["exposed"]
                             and motion["motion_verified"] and floor > 20.))


def review_triplet(idle, plain, trace, *, cases, stand=None):
    """Inputs are opened NPZ mappings and the three independent signed plan rows.

    Keep early protected failures in the returned evidence. A malformed
    schedule or a mismatch between twin measurements rejects the comparison.
    """
    require(len(cases) == 3, "expected one terrain triple")
    registrations = [roles._original(c) for c in cases]
    require(tuple(item[2] for item in registrations) == roles.MODES
            and all(x[:2] == registrations[0][:2] for x in registrations),
            "unmatched terrain, actor or role")
    require(digest(STAND_FILE) == STAND, "changed Stand calibration")
    with np.load(STAND_FILE, allow_pickle=False) as loaded:
        ref = dict(loaded)
    if stand is not None:
        for key in ("body", "feet", "rpy"):
            require(np.array_equal(stand[key], ref[key]), "different pilot Stand")
    measurements = {k: _read(c, z, ref) for k, c, z in
                    zip(roles.MODES, cases, (idle, plain, trace), strict=True)}
    stops = dict(idle=stop(cases[0], idle, ref), trace=stop(cases[2], trace, ref))
    delivered = impact(trace, cases[2])
    result = dict(actor=cases[0]["gen2_screen"], terrain=registrations[0][1], trials=measurements,
                  stops=stops, delivered=delivered, exposed=False, walking_ok=False,
                  analysis_only=True, promote=False)
    if not all(m["terrain"]["complete"] for m in measurements.values()):
        return result
    reports = verify_pair(trace, plain)
    for key in ("terrain_contacts", "terrain_contact_ground", "terrain_world", "terrain_ground",
                "gen2_reaction", "gen2_material", "robust_targets", "held_samples"):
        require(np.array_equal(plain[key], trace[key]), "instrumentation changed "+key)
    report, = reports
    effect = response(idle, plain, report)
    kernels = replay_counts(trace, plain, reports, NATIVE)
    observed = timing(plain, cases[1]["n"], reports)
    window, = observed["windows"]
    arm = window["arm"]
    overlap = bool(arm["tracking_ok"] and min(arm["following_ticks"]) == window["release"]-window["start"])
    exposed = (all(m["exposed"] for m in measurements.values()) and delivered["exposed"]
               and delivered["recovery_observed"] and effect["first_delta_mps"] > 0. and overlap)
    stable = all(s["complete"] and s["functional"]["ok"] and not s["excess_ticks"]
                 and not s["support_loss"]["ticks"] and not s["low_body"]["ticks"]
                 for s in stops.values())
    result.update(exposed=bool(exposed), walking_ok=bool(stable and exposed), kernels=kernels,
                  timing=observed, effect=effect, four_axes_followed=overlap)
    return result
