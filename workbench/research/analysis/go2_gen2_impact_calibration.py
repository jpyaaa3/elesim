"""Paired public collision-surface calibration. No candidate or held-out credit."""
import json

import numpy as np

from ..experiments.go2_gen2_impact import REGIONS, direction, parse_plan
from ..support.go2_gen2_impact_surface import Surface
from .go2_gen2_impact_readback import verify_pair
from .go2_gen2_impact_timing import anchors, timing


def schedule_panel(base, prior, urdf, seed):
    """Fix all inputs from a pre-existing undisturbed run, before any new physics."""
    moving = bool(base.get("dynamic"))
    if (base["path"] != "D2" or base.get("push") or "gen2_impacts" in base
            or json.loads(str(prior["case"])) != dict(base, boot=True) or str(prior["fault"])):
        raise ValueError("not a matched public D2 trace")
    n = base["n"]
    pos, quat, links = prior["pos"], prior["quat"], prior["links"]
    ticks = n+base["tail"]
    if (pos.shape != (ticks//4+1, len(links), 3) or quat.shape != (*pos.shape[:2], 4)
            or len(prior["write"]) != ticks):
        raise ValueError("missing public pose samples")
    at = anchors(prior, n)
    at["launch"] = 28
    # Across the two panels, each of the four physical phases occurs three
    # times. The moving panel includes one dedicated arm-motion exposure.
    phases = (("brake", "transfer", "arm", "launch", "cruise", "brake") if moving else
              ("launch", "cruise", "brake", "transfer", "transfer", "launch"))
    point_rng, force_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    rows, registration = [], {}
    cache = {}
    for i, (region, phase) in enumerate(zip(REGIONS, phases, strict=True)):
        k = at[phase]
        if k not in cache:
            cache[k] = Surface(urdf, links, pos[k//4], quat[k//4])
        mesh = cache[k]
        side = ("left", "right")[(i+int(moving)) % 2]
        point = mesh.sample(region, point_rng, side=side)
        impulse = (.1, .5, .9)[(i+int(moving)) % 3]
        event = {key:point[key] for key in ("region", "link", "point_local_m", "outward_local")}
        event.update(start=k, requested_ticks=12, impulse_ns=impulse,
                     direction_world=list(direction(force_rng, spherical=False)))
        registration[region] = dict(phase=phase, side=side, tick=k, point=point, impulse_ns=impulse)
        for hooked in (False, True):
            profile = dict(stage=4, events=[event], trace_substeps=hooked)
            events, _ = parse_plan(profile, ticks)
            mesh.exposure(events[0])
            name = base["name"]+"-"+region+("-trace" if hooked else "-plain")
            rows.append(dict(base, name=name, gen2_impacts=profile, gen2_replay=True))
    return rows, registration


def replay_counts(trace, normal, reports, native):
    """Require actual physical steps and identify executed replay, not just availability."""
    ticks = len(normal["write"])
    requested = np.zeros(ticks, dtype=bool)
    for r in reports:
        requested[r["start"]:r["release"]] = True
    if not requested.any():
        raise ValueError("missing perturbation")
    for hooked, z in ((True, trace), (False, normal)):
        raw = z["g2_replay"]
        if (not native or str(z["g2_native"]) != native or raw.dtype.kind not in "iu"
                or raw.shape != (ticks, 8) or not np.array_equal(raw[:, 0], np.arange(ticks))
                or not np.all(raw[:, 7] == 4) or not np.array_equal(raw[:, 1], z["g2_motion"][:, 1])
                or not np.array_equal(raw[:, 2], requested if hooked else np.zeros(ticks))):
            raise ValueError("unverified replay clock or instrumentation")
        samples = raw[requested]
        if hooked:
            if not np.all(samples[:, 3:7] == [0, -1, 0, 0]):
                raise ValueError("unexpected replay during substep sampling")
        elif (not np.isin(samples[:, 3], (0, 1)).all()
              or not np.isin(samples[:, 5], (0, 3)).all()
              or not np.isin(samples[:, 6], (0, 1)).all()
              or not np.array_equal(samples[:, 4], np.where(samples[:, 3], samples[:, 1], -1))
              or ((samples[:, 3] == 0) & ((samples[:, 5] != 0) | (samples[:, 6] != 0))).any()):
            raise ValueError("invalid native replay counters")
    ran = (samples[:, 5] == 3) & (samples[:, 6] == 1)
    return dict(force_ticks=len(samples), optimized_ticks=int(ran.sum()),
                ordinary_ticks=len(samples), native_all=bool(ran.all()),
                fallback_ticks=samples[~ran, 0].tolist(), moving_ticks=int(samples[:, 1].sum()))


def compare(prior, trace, normal, registration, native):
    reports = verify_pair(trace, normal)
    report, = reports
    at = report["start"]
    if (at != registration["tick"] or report["surface"]["collision"] != registration["point"]["collision"]
            or not np.array_equal(prior["rows"][:at+1], normal["rows"][:at+1])
            or not np.array_equal(prior["write"][:at], normal["write"][:at])):
        raise ValueError("different pre-impact history or point")
    case = json.loads(str(normal["case"]))
    measured = timing(normal, case["n"], reports)
    window, = measured["windows"]
    phase = registration["phase"]
    reached = dict(launch=at == 28, cruise=not window["transfers"],
                   transfer=bool(window["transfers"]), brake=window["active_ramp_ticks"] > 0,
                   arm=bool(window["arm"] and window["arm"]["tracking_ok"]
                            and max(window["arm"]["following_ticks"]) > 0))[phase]
    return dict(phase=phase, reached=reached, delivery=report, fault=str(normal["fault"]),
                timing=measured, kernels=replay_counts(trace, normal, reports, native))


def practice_profile(draw, prior, urdf, *, arm_q=None):
    """Use a public launch as a timing reference, with live exposure still mandatory."""
    from ..experiments.go2_gen2_impact import Impact
    from ..experiments.go2_gen2_impact_credit import ImpactCredit
    from ..support.go2_gen2_impact_schedule import PHASES

    base = json.loads(str(prior["case"]))
    if (draw.group not in (*PHASES, "edge") or base["key"] != draw.key or base["path"] != "D2"
            or base.get("gen2_impacts") or base.get("push") or base.get("switch")
            or str(prior["fault"]) or len(prior["write"]) != base["n"]+base["tail"]):
        raise ValueError("invalid public onset reference")
    # Precompute the duration after the 40 N constraint, before looking up a pose.
    provisional = Impact(draw.region, "base", (0., 0., 0.), 0, draw.width,
                         draw.impulse_ns, draw.vector)
    width = len(provisional.forces(4))
    timing_rng, point_rng = map(np.random.default_rng, np.random.SeedSequence(draw.point_seed).spawn(2))
    center = int(timing_rng.integers(100, min(draw.release, base["n"])-width-50))
    phase = "cruise" if draw.group == "isolated" else draw.group
    if draw.group == "edge":
        phase = ("brake", "transfer")[draw.point_seed % 2]
    if phase == "arm":
        from ..support.go2_gen2_impact_arm import impact_start
        if arm_q is None:
            raise ValueError("missing planned training arm")
        # Poses in the public reference are saved every fourth tick.
        # Select the actual force time from the new trajectory, not from
        # another arm's motion or the nearest recorded pose.
        k = impact_start(arm_q, width)
    else:
        if arm_q is not None:
            raise ValueError("unexpected arm path")
        k = anchors(prior, base["n"], center=center, width=width)[phase]
    start = k + (draw.release-base["n"] if phase == "brake" else 0)
    if phase != "brake" and start+width >= draw.release:
        raise ValueError("impact outside requested motion")
    frame = k//4
    mesh = Surface(urdf, prior["links"], prior["pos"][frame], prior["quat"][frame])
    point = mesh.sample(draw.region, point_rng, side=draw.side)
    event = {key: point[key] for key in ("region", "link", "point_local_m", "outward_local")}
    event.update(start=start, requested_ticks=draw.width, impulse_ns=draw.impulse_ns,
                 direction_world=list(draw.vector))
    profile = dict(stage=4, events=[event], trace_substeps=True)
    events, _ = parse_plan(profile, draw.release+300)
    mesh.exposure(events[0])
    clock = ImpactCredit.planned(dict(n=draw.release, tail=300, key=draw.key, gen2_impacts=profile))
    return profile, dict(reference_tick=frame*4, onset=start, deadline=clock.deadline, windows=clock.windows,
                         phase=phase, point=point, verified_live=False)


def training_registrations(root, seed, epoch):
    """Bind the public arm16 pose source, six-region samples and independent arm plan."""
    from ..experiments.go2_gen2_payload import MODEL
    from ..support.go2_gen2_impact_arm import registrations
    from ..support.go2_gen2_impact_schedule import practice, split_floor, _drive
    from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require

    receipt = read(checked_path(root, "receipt.json",
                   "fb105aa60be8fdab127dea20cf351128cd294a62c76ce8bc521562547c20c06d"))
    require(receipt["accepted"] is True and fingerprint(MODEL) ==
            "a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157",
            "unexpected geometry or public reference")
    draws = practice(seed, epoch)
    paths = registrations(seed, epoch)
    records, proof = {}, {}
    for slot, draw in enumerate(draws):
        if not draw.region:
            continue
        name = f"base-axis-{draw.key}.npz"
        pin = receipt["files"][name]
        path = checked_path(root, "results/"+name, pin)
        inputs = paths[draw.point_seed] if draw.group == "arm" else {}
        q = np.asarray(inputs["gen2_probe"]["q"]) if inputs else None
        with np.load(path, allow_pickle=False) as prior:
            profile, meta = practice_profile(draw, prior, MODEL, arm_q=q)
        physical = dict(inputs, gen2_impacts=profile)
        if draw.group == "edge":
            physical["gen2_surface"] = split_floor(seed, epoch, slot)
        case = _drive(draw, seed, physical)
        records.setdefault(draw.group, {})[draw.point_seed] = physical
        proof[draw.point_seed] = dict(meta, reference_sha256=pin, key=draw.key,
                                      side=draw.side, scene=case["scene"], group=draw.group)
    require(len(proof) == len({p["scene"] for p in proof.values()}) == 42, "duplicate training impact")
    return records, proof
