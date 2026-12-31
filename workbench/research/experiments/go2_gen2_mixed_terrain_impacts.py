"""Register a single signed Gen2 force pulse before the plant starts.

Sample a *continuous* point within the side faces of the ZED Mini URDF
collision geometries.  These are eligible proposals only.  The independent
ray, actual link poses and 4-substep wrench readback must all verify at run
time.  Nothing is resampled based on a trajectory or a reward.
"""
import numpy as np

if __package__:
    from .go2_gen2_impact import REGIONS, direction, parse_plan
else:
    from go2_gen2_impact import REGIONS, direction, parse_plan


_TRAIN = {226101: ("WE", "AQ", "SQ", "DE"), 226102: ("SE", "DQ", "AE", "WQ")}


def _patch(region, rng, roll):
    side = float(rng.choice([-1., 1.]))
    # Changing the application point also changes the torque about link COM.
    u = rng.uniform
    if region == "body":
        link, point = "base", [u(-.073, .073), side*.04675, u(.009, .045)]
    elif region == "plate":
        # Raised rear housing of the fixed plate, outside the linear rail.
        link, point = "plate", [u(-.53, -.445), side*.055, u(.047, .095)]
    elif region == "housing":
        link, point = "housing", [u(-.19, -.02), side*.060, u(.026, .088)]
    elif region == "arm":
        # The node side pointing upward, also throughout a +/-90 degree roll.
        side = 1. if roll >= 0. else -1.
        link = "node"+str(rng.integers(1, 5))
        point = [u(.014, .036), side*.044, u(-.024, .024)]
    elif region in ("front_leg", "rear_leg"):
        # Outboard circular hip cap. Avoid foot undersides and shallow rays
        # that can enter the ground during a large stance-width adjustment.
        link = ("F" if region == "front_leg" else "R")+("L" if side > 0 else "R")+"_hip"
        point = [u(-.022, .022), side*.100, u(-.021, .021)]
    else:
        raise ValueError("unknown collision patch")
    return dict(region=region, link=link, point_local_m=point, outward_local=[0., side, 0.])


def _profile(row, region, phase, seed, *, upper):
    rng = np.random.default_rng(seed)
    n, probe = row["n"], row["gen2_probe"]
    half = probe["half_ticks"]
    offset = row.get("gen2_brake_sweep", {}).get("start", 0)
    series = np.asarray(probe["q"], dtype=float)
    if series.shape != (2*half+1, 4) or not np.isfinite(series).all():
        raise ValueError("missing actual arm trajectory")
    width = int(rng.integers(10, 21))
    # Relative to the registered release and arm clocks, never to an observed
    # contact. Overlap with a handoff is measured separately after execution.
    start = (int(rng.integers(46, 101)), offset+int(half*rng.uniform(.35, .75)),
             offset+int(half*rng.uniform(1.20, 1.70)), n-int(rng.integers(1, width)))[phase]
    j = int(np.clip(start-offset, 0, 2*half))
    patch = _patch(region, rng, series[j, 1])
    event = dict(**patch, start=start, requested_ticks=width,
                 impulse_ns=.9 if upper else float(rng.uniform(.1, .9)),
                 direction_world=list(direction(rng, spherical=False)))
    profile = dict(stage=4, trace_substeps=True, events=[event])
    parse_plan(profile, n+row["tail"])
    return profile


def wrap_impacts(row):
    """Four fresh H impacts per training seed, shared by an antithetic pair."""
    seed = row["seed"]
    if seed not in _TRAIN or row.get("key") not in _TRAIN[seed]:
        raise ValueError("unregistered H training impact")
    slot = _TRAIN[seed].index(row["key"])
    i = 4*(seed-226101)+slot
    return _profile(row, REGIONS[i % 6], slot, [261231, seed, i], upper=i in (0, 6))


def public_impacts(row, index, *, seed=261229976):
    """Public physics diagnostics. Assign G indices 0..7 and H indices 8..15."""
    if type(index) is not int or not 0 <= index < 16 or type(seed) is not int or seed < 0:
        raise ValueError("expected one of sixteen public impact slots")
    # Shuffle phase, site and magnitude independently for the two assemblies.
    group, i = divmod(index, 8)
    rng = np.random.default_rng([seed, group, 0])
    sites = [*rng.permutation(REGIONS), *rng.choice(REGIONS, 2, replace=False)]
    phases = rng.permutation(np.repeat(np.arange(4), 2))
    return _profile(row, str(sites[i]), int(phases[i]), [seed, index, 1],
                    upper=i == int(rng.integers(8)))
