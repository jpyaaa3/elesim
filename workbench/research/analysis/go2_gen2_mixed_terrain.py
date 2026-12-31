"""Audit Gen2 physical injections separately from task success.

An honest prefix, including an early protected stop, is valid training data.
Only a complete, exposed run is eligible for an instrumentation pass.  Motor,
task and functional Stand gates remain separate.
"""
import numpy as np

if __package__:
    from .go2_gen2_surface import _trace, exposure
    from ..experiments.go2_gen2_mixed_terrain import checked
    from ..experiments.go2_robust_terrain import Course, RADIUS, _same, require
else:
    from go2_gen2_surface_audit import _trace, exposure
    from go2_gen2_mixed_terrain import checked
    from go2_robust_terrain import Course, RADIUS, _same, require


def _sample(z, key, shape):
    a = np.asarray(z[key])
    require(a.shape == shape and a.dtype.kind == "f" and np.isfinite(a).all(),
            "invalid terrain measurements: "+key)
    return a


def _manifold(z, trace, course):
    steps = len(trace.write)
    data = _sample(z, "terrain_contacts", (len(z["terrain_contacts"]), 9))
    height = _sample(z, "terrain_contact_ground", (len(data),))
    k, i = data[:, :2].astype(np.int64).T
    require(np.array_equal(data[:, :2], np.column_stack((k, i)))
            and ((0 <= k) & (k < steps) & (0 <= i) & (i < 4)).all()
            and (np.diff(k) >= 0).all(), "invalid contact ids or timeline")
    force = np.zeros_like(trace.reaction)
    np.add.at(force, (k, i), data[:, 5:8])
    require(np.allclose(force, trace.reaction, atol=1.e-4, rtol=1.e-5),
            "manifold disagrees with independently measured reaction")
    _same(data[:, 8], trace.material[k, i], "contact material mismatch", 1.e-7)
    xy = data[:, 2:4]
    valid = course.contains(xy)
    _same(height[valid], course.interpolate(xy[valid]), "contact height field mismatch")
    # A single foot can have several contact points. Count load once per foot
    # and tick, and only on points reporting a positive normal reaction.
    loaded = trace.loaded[k, i] & (data[:, 7] > 0.)
    error = abs(data[:, 4]-height)
    radial = np.linalg.norm(xy-trace.xy[k+1, i], axis=1)
    require(np.all(radial[loaded] <= RADIUS+.01), "contact not on measured foot")
    require(np.all(error[loaded & valid] <= .01), "loaded contact off collision surface")
    lo, hi = course.spec["core_window_m"]
    q = xy @ course.along
    active = trace.rows[k, 56:59].any(axis=1)
    in_core = loaded & valid & active & (q >= lo) & (q <= hi)
    hits = np.zeros_like(trace.loaded)
    hits[k[in_core], i[in_core]] = True
    # The policy samples one material per *foot* at the start of a 10 ms
    # step. A point can cross a boundary inside that step. Report this
    # separately instead of claiming substep spatial material resolution.
    mat = trace.case["gen2_surface"]
    side = xy @ mat["normal"] >= mat["offset_m"]
    different = loaded & (side != trace.side[k, i])
    return hits, dict(points=int(loaded.sum()),
                      outside=int((loaded & ~valid).sum()),
                      point_side_changes=int(different.sum()) if trace.boundary else 0,
                      peak_height_error_mm=float(1000*error[loaded & valid].max(initial=0.)))


def _knee(z, case, course, steps):
    fields = ("terrain_knee_world", "terrain_knee_ground")
    if (not any(k in z for k in fields) and "gen2_deadline" not in case
            and "train_block" not in case):
        # The public mix974 metrology pilot predates this additional probe.
        # Its film is only 25 Hz and cannot establish the full knee timeline.
        return dict(measured=False)
    require(all(k in z for k in fields), "missing terrain knee probe")
    world = _sample(z, "terrain_knee_world", (steps+1, 4, 3))
    ground = _sample(z, "terrain_knee_ground", (steps+1, 4))
    require(np.array_equal(world[:, :, 2], z["knee_z"]), "wrong recorded knee heights")
    xy = world[..., :2]
    require(course.contains(xy).all(), "knee outside terrain")
    _same(ground, course.interpolate(xy), "wrong ground under measured knee")
    if case.get("film", True):
        names = list(z["links"])
        ids = [names.index(leg+"_calf") for leg in ("FL", "FR", "RL", "RR")]
        require(np.array_equal(world[::4], z["pos"][:, ids]), "knee origins differ from film")
    clearance = world[:, :, 2]-ground
    # The independent meter report serializes the same minimum as Python
    # floats. Convert units in float64 on both paths, including float32 logs.
    return dict(measured=True, minimum_mm=(1000.*clearance.min(axis=0).astype(float)).tolist(),
                front_under_150mm_ticks=int((clearance[:, :2] < .15).any(axis=1).sum()))


def audit(z, case):
    t = checked(case)
    course = Course(t)
    material = exposure(z, case)
    trace = _trace(z, case)
    steps = len(trace.write)
    world = _sample(z, "terrain_world", (steps+1, 5, 3))
    ground = _sample(z, "terrain_ground", (steps+1, 5))
    probes = course.interpolate(course.probes)
    _same(np.asarray(z["terrain_grid"]), course.grid, "changed collision grid")
    _same(np.asarray(z["terrain_probes"]), np.stack((probes, probes)), "moving terrain")
    xy = world[..., :2]
    inside = course.contains(xy)
    height = course.interpolate(xy)
    _same(ground[inside], height[inside], "terrain solver height mismatch")
    relative = world.copy()
    relative[:, :, 2] -= height[:, :1]
    rows = trace.rows
    _same(rows[:, 1:4], relative[:, 0], "terrain body reference")
    _same(rows[:, 44:56].reshape(-1, 4, 3), relative[:, 1:], "terrain foot reference")
    neutral = _sample(z, "terrain_neutral", (4,))
    require(np.all(abs(neutral-RADIUS) <= .002), "wrong neutral foot height")
    delay = case.get("delay", 0)
    require(type(delay) is int and delay >= 0, "unregistered sensor delay")
    level = 0.
    estimates = []
    loaded = rows[:, 10:14] > 5.
    for k in range(steps+1):
        j = max(0, k-delay)
        on = loaded[j]
        if on.any():
            dz = float(np.median((world[j, 1:, 2]-neutral)[on]))
            level = 0. if abs(dz) <= .01 else dz
        estimates.append(level)
    _same(np.asarray(z["terrain_estimate"]), np.asarray(estimates), "wrong sensed ground")
    hits, manifold = _manifold(z, trace, course)
    knee = _knee(z, case, course, steps)
    clearance = abs(world[:, 1:, 2]-ground[:, 1:]-RADIUS)
    hits &= clearance[1:] <= .01
    counts = hits.sum(axis=0)
    along = xy @ course.along
    release = case["n"]
    flat = (along[:, 1:] >= t["exit_m"]+RADIUS).all(axis=1)
    errors = []
    if not inside.all() or manifold["outside"]:
        errors.append("terrain_boundary")
    if (not loaded[0].all() or not rows[0, 9] or along[0].max()+RADIUS > t["start_m"]
            or np.max(clearance[0]) > .01):
        errors.append("terrain_initial_contact")
    if not counts.all():
        errors.append("terrain_missing_contact")
    if not material["reached"]:
        errors.append("material_not_reached")
    pulses = []
    for event in case.get("gen2_impacts", {}).get("events", ()):
        a, b = event["start"], event["start"]+event["requested_ticks"]
        pulse_hits = int(hits[a:b].any(axis=1).sum())
        pulses.append(dict(start=a, ticks_on_core=pulse_hits))
        if not pulse_hits:
            errors.append("no_loaded_core_during_impulse")
    return dict(ok=True, errors=[], exposed=not errors, coverage_errors=errors,
                ticks=steps, complete=trace.complete, fault=trace.fault, kind=t["kind"], axis=t["axis"],
                hits=counts.tolist(), loaded_ticks=int(hits.any(axis=1).sum()), contacts=manifold, knee=knee,
                material_reached=material["reached"], impulses=pulses,
                release_m=float(along[release, 0]) if steps >= release else None,
                flat_after_release=bool(steps >= release and flat[release:].all()),
                peak_loaded_clearance_mm=float(1000*clearance[loaded & inside[:, 1:]].max(initial=0.)))


def impact(z, case):
    """Review the delivered pulse prefix without inferring missing substeps."""
    if __package__:
        from .go2_gen2_impact_readback import _verify_prefix
    else:
        from go2_gen2_impact_readback import _verify_prefix
    profile = case["gen2_impacts"]
    require(profile.get("trace_substeps") is True and profile.get("stage") == 4
            and not case.get("push") and not case.get("events"), "expected traced Gen2 impulse")
    mat = exposure(z, case)
    ticks = mat["ticks"]
    horizon = case["n"]+case["tail"]
    # The material validator checked faults and any registered training cut.
    # Keep the original horizon so partial waveforms are never renormalized.
    reports = _verify_prefix(profile, z, ticks, horizon)
    delivered = bool(reports and all(r["passed"] and r["complete_impulse"] for r in reports))
    return dict(ok=True, errors=[], complete=mat["complete"], fault=mat["fault"], ticks=ticks,
                exposed=delivered, recovery_observed=bool(delivered and all(
                    r["observed_recovery"] for r in reports)), reports=reports,
                coverage_errors=[] if delivered else ["incomplete_impulse"])
