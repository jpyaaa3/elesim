"""Public stage-five single-impact registration, shared across policy seeds.

Use one set of unforced public trajectories to freeze the draws. Every policy
still needs its own matched unforced replay and live exposure audit. These
profiles neither authorize a stronger pulse nor count as measured delivery.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import cos, pi, sin, sqrt

import numpy as np

from ..analysis.go2_compound_score import commanded
from ..analysis.go2_gen2_impact_limit import plan
from ..analysis.go2_gen2_impact_timing import arm_motion, dry_overlap
from ..experiments.go2_gen2_impact import REGIONS, Impact, parse_plan
from ..experiments.go2_gen2_surface_credit import KEYS, SEEDS
from .go2_gen2_criteria import RANDOM
from .go2_gen2_impact_surface import Surface
from .go2_gen2_stage_two_development import scene_id


PANEL_SEED = 5100791
LEVELS = (.9, 1.4, 2.)
PHASES = ("cruise", "transfer", "brake", "arm")
# Each region occurs on both sides, routes and direction families. No single
# phase or drive sees the same region twice. Shuffle the labels independently.
_REGION_PAIRS = ((0, 1), (0, 1), (2, 0), (1, 3), (2, 3), (4, 5), (3, 2), (5, 4))


@dataclass(frozen=True)
class Draw:
    key: str
    route: int
    phase: str
    region: str
    side: str
    spherical: bool
    vector: tuple
    point_seed: int
    center: int


def _indices(rng):
    # Assign Q/E to opposite phase pairs on each translation. Reverse their
    # order on the next axis so every phase sees W/S/A/D and two of each yaw.
    result = {}
    axes = iter(rng.permutation(list("WSAD")))
    for offset in (0, 1):
        turns = rng.permutation(["Q", "E"])
        for side in (0, 1):
            axis = next(axes)
            result[axis+turns[side]] = offset + 4*side
            result[axis+turns[1-side]] = offset + 4*side + 2
    return result


def allocations(seed=PANEL_SEED):
    """Two routes per drive. Sample uniform azimuth and uniform sphere height by strata."""
    if type(seed) is not int or seed < 0 or seed in SEEDS:
        raise ValueError("expected a distinct public panel seed")
    drive, clock, site, force = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
    phases = clock.permutation(PHASES).tolist()
    regions = site.permutation(REGIONS).tolist()
    sides = site.permutation(["left", "right"]).tolist()
    heights = [force.permutation(4).tolist(), force.permutation(4).tolist()]
    rotation = int(force.integers(8))
    draws = []
    indices = _indices(drive)
    for key in KEYS:
        index = indices[key]
        for route in (0, 1):
            family = (index//4) ^ route
            phase = (index + route) % 4
            # Each family hits all eight azimuth sectors. Each phase hits all
            # four quadrants, with opposite horizontal signs on the two routes.
            quadrant = (index + 2*family + rotation//2) % 4
            sector = 2*quadrant + (route ^ (rotation % 2))
            azimuth = (sector + force.random()) * pi/4
            z = 0.
            if family:
                sign = phase//2 ^ route
                z = (2*sign-1)*(heights[sign].pop()+force.random())/4
            radius = sqrt(1.-z*z)
            vector = (radius*cos(azimuth), radius*sin(azimuth), z)
            draws.append(Draw(key, route, phases[phase], regions[_REGION_PAIRS[index][route]],
                              sides[index % 2 ^ family], bool(family), vector,
                              int(site.integers(2**63)), int(clock.integers(175, 226))))
    return tuple(draws)


def _reference(draw, prior):
    base = json.loads(str(prior["case"]))
    n = base["n"]
    floor = base.get("gen2_surface", {"before": .8, "after": .8})
    if (base.get("split") not in ("open", "public") or base.get("key") != draw.key
            or type(n) is not int or base.get("tail") != RANDOM.tail
            or any(base.get(k) for k in ("switch", "terrain", "slope", "rough", "gen2_carry", "payload"))
            or base.get("mu", 1.) != 1. or floor["before"] != .8 or floor["after"] != .8
            or (draw.phase == "arm" and base.get("dynamic") is not True)):
        raise ValueError("expected a matched public single-impact reference")
    ticks = n + RANDOM.tail
    rows = prior["rows"]
    links, pos, quat = prior["links"], prior["pos"], prior["quat"]
    if (rows.shape != (ticks+1, 59) or not np.isfinite(rows).all()
            or not np.array_equal(rows[:, 0], np.arange(ticks+1))
            or not np.array_equal(rows[:, 56:], commanded(dict(key=draw.key, n=n), ticks))
            or not np.array_equal(rows[:, 56:], commanded(base, ticks))
            or pos.shape != (ticks//4+1, len(links), 3) or quat.shape != (*pos.shape[:2], 4)):
        raise ValueError("missing public motion or pose history")
    return base


def _history(prior):
    """Bind the sampled poses and physical anchor evidence separately from the case."""
    stamp = sha256()
    keys = ["rows", "write", "trace", "stages", "entry", "timing", "links", "pos", "quat"]
    if "arm_target" in prior:
        keys.extend(("arm_target", "arm_measured", "arm_tracking_ok", "g2_motion"))
    for key in keys:
        a = np.asarray(prior[key])
        if a.dtype.hasobject:
            raise ValueError("unregistered object in reference history")
        stamp.update(json.dumps([key, a.dtype.str, a.shape]).encode())
        stamp.update(a.tobytes())
    return stamp.hexdigest()


def _covers(draw, prior, n, start, timing):
    width = timing["effective_ticks"]
    if draw.phase != "brake" and start+width > n:
        return False
    at = timing["onsets"] | {draw.phase: start}
    if not dry_overlap(prior, n, at, stage=5, width=width)[draw.phase]:
        return False
    if draw.phase == "arm":
        arm = arm_motion(prior, start, start+width, len(prior["write"]))
        demand = np.diff(prior["arm_target"][start-1:start+width], axis=0) != 0.
        return (arm["prescribed"] == width and demand.any(axis=1).all()
                and all(np.array(arm["following_ticks"])[demand.any(axis=0)]))
    return True


def _clock(draw, prior, n):
    # The 40 N cap can move a centered onset to another saved pose. Prefer
    # one common onset that exposes the requested phase at all three widths.
    timings = []
    for ns in LEVELS:
        provisional = Impact(draw.region, "base", (0., 0., 0.), 0, 5, ns, draw.vector)
        timing = plan(prior, provisional, center=draw.center)
        if not timing["overlap"].get(draw.phase):
            raise ValueError("missing undisturbed phase overlap")
        timings.append(timing)
    for start in dict.fromkeys(t["onsets"][draw.phase] for t in timings):
        if all(_covers(draw, prior, n, start, t) for t in timings):
            return start, timings
    raise ValueError("no common unforced impact window")


def _register(draw, prior, urdf):
    base = _reference(draw, prior)
    start, timings = _clock(draw, prior, base["n"])
    frame = start//4
    mesh = Surface(urdf, prior["links"], prior["pos"][frame], prior["quat"][frame])
    point = mesh.sample(draw.region, np.random.default_rng(draw.point_seed), side=draw.side)
    surface = {k: point[k] for k in ("region", "link", "point_local_m", "outward_local")}
    levels = []
    for ns, timing in zip(LEVELS, timings, strict=True):
        event = dict(deepcopy(surface), start=start, requested_ticks=5, impulse_ns=ns,
                     direction_world=list(draw.vector))
        plain = dict(stage=5, events=[event], trace_substeps=False)
        (impact,), ((forces, deadline),) = parse_plan(plain, base["n"]+base["tail"])
        if (len(forces) != timing["effective_ticks"] or deadline != start+len(forces)+50
                or timing["target_peak_n"] > 40. or impact.region != draw.region):
            raise ValueError("different registered pulse")
        mesh.exposure(impact)
        scene = scene_id(dict(base, gen2_impacts=plain))
        levels.append(dict(impulse_ns=ns, requested_ticks=5, effective_ticks=len(forces),
                           target_peak_n=timing["target_peak_n"], recovery_end=deadline, scene=scene,
                           plain=plain, trace=dict(deepcopy(plain), trace_substeps=True)))
    stamp = sha256(json.dumps(base, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(asdict(draw), reference_scene=scene_id(base), reference_case_sha256=stamp,
                reference_trace_sha256=_history(prior),
                onset=start, point=point, levels=levels, verified_live=False)


def schedule_panel(references, urdf, *, seed=PANEL_SEED):
    """Map (key, route) to unforced D2 logs. Return one preregistration for both actors."""
    draws = allocations(seed)
    if set(references) != {(d.key, d.route) for d in draws}:
        raise ValueError("expected eight public drives with two routes each")
    slots = [_register(d, references[d.key, d.route], urdf) for d in draws]
    if (any(slots[i]["reference_scene"] == slots[i+1]["reference_scene"] for i in range(0, 16, 2))
            or len({p["scene"] for row in slots for p in row["levels"]}) != 16*len(LEVELS)):
        raise ValueError("duplicated route or impact input")
    return dict(stage=5, panel_seed=seed, policy_seeds=list(SEEDS), slots=slots,
                training=False, promote=False, verified_live=False)
