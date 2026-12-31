"""Audit stage-three world-fixed foot friction from the raw 100 Hz logs.

Material k uses the measured world position at row k. Reaction k belongs to
the just-completed step and must explain row k+1. Center motion includes foot
rolling. Contact-point slip requires orientation data from the slip probe.
"""
from dataclasses import dataclass

import numpy as np

from .go2_compound_score import commanded
from .go2_robust_acceptance_registry import parse, require

FEET = ("FL", "FR", "RL", "RR")
DT = .01
LOAD_N = 5.


@dataclass(frozen=True)
class Trace:
    case: dict
    rows: np.ndarray
    write: np.ndarray
    material: np.ndarray
    reaction: np.ndarray
    xy: np.ndarray
    side: np.ndarray
    loaded: np.ndarray
    fault: str

    @property
    def boundary(self):
        spec = self.case["gen2_surface"]
        return spec["before"] != spec["after"]

    @property
    def complete(self):
        return not self.fault and len(self.write) == self.case["n"] + self.case["tail"]


def _string(z, key):
    value = np.asarray(z[key])
    require(value.shape == () and value.dtype.kind == "U", "invalid surface " + key)
    return value.item()


def _trace(z, case=None):
    required = {"case", "fault", "rows", "write", "gen2_material", "gen2_reaction", "mu"}
    require(required.issubset(z), "missing physical timeline")
    actual = parse(_string(z, "case"))
    require(isinstance(actual, dict) and isinstance(actual.get("gen2_surface"), dict)
            and all(type(actual.get(k)) is int and actual[k] > 0 for k in ("n", "tail")),
            "invalid surface plan")
    if case is not None:
        require(all(case.get(k) == actual[k] for k in ("gen2_surface", "n", "tail")),
                "surface plan mismatch")
    spec = actual["gen2_surface"]
    require(set(spec) == {"normal", "offset_m", "before", "after"}, "ambiguous material")
    require(isinstance(spec["normal"], list)
            and all(type(v) in (int, float) for v in (*spec["normal"], spec["before"],
                                                       spec["after"], spec["offset_m"])),
            "invalid surface numbers")
    normal = np.asarray(spec["normal"], dtype=float)
    mu = np.asarray([spec["before"], spec["after"]], dtype=float)
    offset = float(spec["offset_m"])
    fourth = actual.get("gen2_stage_four") is True
    if "gen2_stage_four" in actual:
        require(fourth and "gen2_stage_three" not in actual, "ambiguous material stage")
    if case is not None:
        require(("gen2_stage_four" in case) == fourth and (not fourth or case["gen2_stage_four"] is True),
                "material stage mismatch")
    low, high = (.50, 1.05) if fourth else (.65, .95)
    require(normal.shape == (2,) and abs(np.linalg.norm(normal)-1.) <= 1.e-9
            and np.isfinite(offset) and mu.shape == (2,) and np.all((mu >= low) & (mu <= high)),
            "invalid unit normal or friction range")
    initial = np.asarray(z["mu"])
    require(initial.shape == (4,) and initial.dtype.kind == "f"
            and np.allclose(initial, .8, atol=1.e-6, rtol=0),
            "different settling material")
    arrays = ("rows", "write", "gen2_material", "gen2_reaction")
    rows, write, material, reaction = (np.asarray(z[k]) for k in arrays)
    fault = _string(z, "fault")
    # The worker may trip the body guard on the initial state, before
    # appending its first write. A zero-length Python list saves as (0,).
    if fault and write.shape == (0,):
        write = write.reshape(0, 19)
    require(write.ndim == 2, "invalid motor timeline")
    n = len(write)
    horizon = actual["n"] + actual["tail"]
    limit = actual.get("training_limit", horizon)
    if "training_limit" in actual:
        require(actual.get("split") == "train" and "train_block" in actual
                and type(limit) is int and 0 < limit <= horizon, "invalid training limit")
    require(n <= limit and (n == limit or fault)
            and rows.shape == (n+1, 59) and write.shape == (n, 19)
            and np.array_equal(rows[:, 0], np.arange(n+1))
            and material.shape == (n, 4) and reaction.shape == (n, 4, 3)
            and all(a.dtype.kind == "f" and np.isfinite(a).all()
                    for a in (rows, write, material, reaction)),
            "incomplete physical timeline")
    xy = rows[:, 44:56].reshape(n+1, 4, 3)[:, :, :2]
    side = (xy[:-1] @ normal >= offset)
    expected = np.where(side, mu[1], mu[0])
    require(np.allclose(material, expected, rtol=1.e-6, atol=1.e-7), "wrong world material")
    # HomeGait.capture_loads sums abs(Fz) pointwise. On a terrain mesh a
    # foot can see opposing vertical contributions. Keep net signed force
    # for physical support and independently reconstruct the sensor.
    fz = reaction[:, :, 2]
    sensed = fz
    if "gen2_terrain" in actual and "terrain_contacts" in z:
        data = np.asarray(z["terrain_contacts"])
        require(data.ndim == 2 and data.shape[1] == 9 and data.dtype.kind == "f"
                and np.isfinite(data).all(), "invalid terrain contact evidence")
        k, leg = data[:, :2].astype(np.int64).T
        require(np.array_equal(data[:, :2], np.column_stack((k, leg)))
                and ((0 <= k) & (k < n) & (0 <= leg) & (leg < 4)).all()
                and (np.diff(k) >= 0).all(), "invalid terrain contact timeline")
        signed = np.zeros_like(reaction, dtype=float)
        sensed = np.zeros_like(fz, dtype=float)
        np.add.at(signed, (k, leg), data[:, 5:8])
        np.add.at(sensed, (k, leg), np.abs(data[:, 7]))
        require(np.allclose(signed, reaction, atol=1.e-4, rtol=1.e-5),
                "terrain manifold disagrees with signed reaction")
    require(np.all(fz >= 0.) and np.allclose(sensed, rows[1:, 10:14], atol=1.e-4, rtol=1.e-5),
            "normal reaction or post-step load mismatch")
    return Trace(actual, rows, write, material, reaction, xy, side, fz > LOAD_N, fault)


def _foot(trace, i):
    side, loaded = trace.side[:, i], trace.loaded[:, i]
    xy, f = trace.xy[:, i], trace.reaction[:, i]
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / DT
    tangent = np.linalg.norm(f[:, :2], axis=1)
    ratio = np.divide(tangent, f[:, 2], out=np.zeros_like(tangent), where=loaded)
    # The first loaded output anchors each stance. Do not charge swing or an
    # airborne change of material as loaded travel.
    stance = loaded & np.r_[False, loaded[:-1]]
    start = np.maximum.accumulate(np.where(loaded & ~stance, np.arange(len(f)), 0))
    excursion = np.linalg.norm(xy[1:] - xy[start+1], axis=1)

    def point(k):
        return dict(tick=int(k), time_s=float(k*DT), xy_m=xy[k].tolist(),
                    mu=float(trace.material[k, i]), loaded=bool(loaded[k]),
                    normal_n=float(f[k, 2]), tangent_n=float(tangent[k]),
                    traction=float(ratio[k]) if loaded[k] else None,
                    center_speed_m_s=float(speed[k]))

    def stats(mask):
        ids = np.flatnonzero(mask)
        return dict(loaded_ticks=len(ids),
                    first=point(ids[0]) if len(ids) else None,
                    last=point(ids[-1]) if len(ids) else None,
                    peak_traction=point(ids[np.argmax(ratio[ids])]) if len(ids) else None,
                    peak_center_speed_m_s=float(speed[mask & stance].max(initial=0.)),
                    loaded_center_travel_mm=float(1000*DT*speed[mask & stance].sum()))

    out = dict(total=stats(loaded), stance_excursion_mm=float(
        1000*excursion[loaded].max(initial=0.)), crossings=[], recrossings=0, loaded_both=False)
    if trace.boundary:
        changes = np.flatnonzero(side[1:] != side[:-1]) + 1
        out.update(before=stats(loaded & ~side), after=stats(loaded & side),
                   loaded_both=bool((loaded & side).any() and (loaded & ~side).any()),
                   recrossings=max(0, len(changes)-1),
                   crossings=[dict(point(k), to="after" if side[k] else "before",
                                   previous=point(k-1)) for k in changes])
    return out


def _split(trace):
    """Require opposite robot sides to load distinct world materials during a command."""
    spec = trace.case["gen2_surface"]
    if not (trace.boundary and trace.case.get("gen2_stage_four") is True
            and spec["normal"] == [0., 1.] and spec["offset_m"] == 0.):
        return None
    active = trace.rows[:-1, 56:59].any(axis=1)
    loaded = trace.loaded & active[:, None]
    mask = np.zeros(len(loaded), dtype=bool)
    counts = {}
    for i in (0, 2):
        for j in (1, 3):
            pair = loaded[:, i] & loaded[:, j] & (trace.side[:, i] != trace.side[:, j])
            counts[FEET[i]+"+"+FEET[j]] = int(pair.sum())
            mask |= pair
    return mask, dict(pair_ticks=counts, simultaneous_ticks=int(mask.sum()),
                      first_tick=int(np.argmax(mask)) if mask.any() else None,
                      reached=bool(mask.any() and loaded.any(axis=0).all()))


def _report(trace):
    feet = {key: _foot(trace, i) for i, key in enumerate(FEET)}
    both = [key for key, data in feet.items() if data["loaded_both"]]
    reached = bool(both) if trace.boundary else bool(trace.loaded.any())
    split = _split(trace)
    if split is not None:
        reached = split[1]["reached"]
    return dict(surface=trace.case["gen2_surface"], boundary=trace.boundary,
                ticks=len(trace.write), fault=trace.fault, complete=trace.complete,
                reached=reached, loaded_both=both, feet=feet, **({"split": split[1]} if split else {}),
                crossings=sum(len(data["crossings"]) for data in feet.values()),
                recrossings=sum(data["recrossings"] for data in feet.values()))


def analyze(z, case=None):
    """Report the entire probe including settling. Use exposure for commanded motion."""
    return _report(_trace(z, case))


def _coverage(trace, i, active):
    """Report stance segments on each material, using half-open step intervals."""
    side, material = trace.side[:, i], trace.material[:, i]
    loaded = trace.loaded[:, i]
    xy = trace.xy[:, i]
    ticks = np.flatnonzero(loaded & active)
    changes = np.flatnonzero(side[1:] != side[:-1]) + 1 if trace.boundary else np.array([], int)
    # The plane position is irrelevant on a uniform floor. On a boundary,
    # always split the recorded stance at the first tick on the new side.
    cuts = np.diff(ticks) != 1
    if trace.boundary:
        cuts |= np.diff(side[ticks])
    segments, transitions = [], []
    travel = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    groups = np.split(ticks, np.flatnonzero(cuts) + 1) if ticks.size else ()
    for group in groups:
        first, last = int(group[0]), int(group[-1])
        region = ("after" if side[first] else "before") if trace.boundary else "uniform"
        # The touchdown step includes flight. The next step is the first
        # with two loaded endpoints, unless this was a continuous crossing.
        start = first if first and loaded[first-1] and active[first-1] else first + 1
        if segments and segments[-1]["region"] != region:
            previous = segments[-1]["end_tick"] - 1
            # A foot may cross a boundary in swing and take load later.
            # A stop between observations cannot certify a walking crossing.
            if active[previous:first+1].all() and material[previous] != material[first]:
                transitions.append(dict(from_tick=previous, loaded_tick=first,
                                        response_tick=first+1, to=region,
                                        continuous=previous+1 == first))
        segments.append(dict(start_tick=first, end_tick=last+1, region=region,
                             mu=float(material[first]), xy_m=xy[first].tolist(),
                             loaded_center_travel_mm=float(1000*travel[start:last+1].sum())))
    return dict(loaded_ticks=int(loaded.sum()), active_loaded_ticks=len(ticks),
                active_before_ticks=int((~side[ticks]).sum()) if trace.boundary else None,
                active_after_ticks=int(side[ticks].sum()) if trace.boundary else None,
                crossing_ticks=changes.tolist(),
                loaded_crossing_ticks=changes[loaded[changes] & active[changes]].tolist(),
                transitions=transitions, segments=segments)


def exposure(z, case):
    """Check stage-three material delivery during the registered motion.

    All four feet must take load during commanded motion. A boundary also
    needs a transition by the same foot (or simultaneous bilateral load
    for a registered lateral split) between loaded samples in one
    uninterrupted motion interval. Report a later fault independently.
    """
    require(isinstance(case, dict) and isinstance(case.get("key"), str), "missing surface plan")
    trace = _trace(z, case)
    actual = trace.case
    # Paired evaluation provides the public scene. The role-specific runner
    # adds actor metadata and checks the full expanded plan separately.
    planned = dict(case)
    if "gen2_screen" in actual and "gen2_screen" not in case:
        planned["name"] = actual["gen2_screen"] + "-" + case["name"]
        for k in ("gen2_screen", "gen2_stage_two", "ablate", "robust"):
            if k in actual and k not in case:
                planned[k] = actual[k]
    if "boot" not in case and actual.get("boot") is True:
        planned["boot"] = True
    require(actual == planned and actual.get("path", "D2") == "D2"
            and not any(k in actual for k in ("mu", "physical", "events", "suite", "terrain", "push")),
            "surface plan mismatch or competing material")
    n = len(trace.write)
    require(np.array_equal(trace.rows[:, 56:59], commanded(case, n)), "different command timeline")
    active = trace.rows[:-1, 56:59].any(axis=1)
    feet = {key: _coverage(trace, i, active) for i, key in enumerate(FEET)}
    changed = [key for key, foot in feet.items() if foot["transitions"]]
    reached = all(foot["active_loaded_ticks"] for foot in feet.values())
    split = _split(trace)
    hit = split[1]["reached"] if split else (not trace.boundary or bool(changed))
    return dict(surface=actual["gen2_surface"], boundary=trace.boundary,
                ticks=n, active_ticks=int(active.sum()), complete=trace.complete, fault=trace.fault,
                reached=reached and hit, **({"split": split[1]} if split else {}),
                transitioned_feet=changed, feet=feet)


def _same_inputs(a, b):
    # The nominal .8 control has a shorter Stand observation window. Require
    # identical command samples and controller settings on the shared history.
    def inputs(t):
        return {k: v for k, v in t.case.items()
                if k not in {"name", "gen2_surface", "tail", "scene", "split"}}

    n = min(len(a.write), len(b.write))
    require(inputs(a) == inputs(b) and np.array_equal(a.rows[:n+1, 56:], b.rows[:n+1, 56:]),
            "different commands or controller")
    return n


def _rms(values):
    return float(np.sqrt(np.mean(np.sum(values**2, axis=-1)))) if len(values) else 0.


def compare(target, uniform, repeat):
    """Contrast a boundary or uniform target with two identical uniform controls.

    Preserve the deterministic repeat requirement on states, material and
    motor writes. The independent tangential response must exceed both the
    0.0001 N floor and three times the measured repeat RMS, following the
    existing compound boot friction probe, now using both horizontal axes.
    """
    require(len({id(target), id(uniform), id(repeat)}) == 3, "reused control")
    a, b, twin = map(_trace, (target, uniform, repeat))
    spec = b.case["gen2_surface"]
    require(not b.boundary and twin.case["gen2_surface"] == spec
            and (not a.boundary or a.case["gen2_surface"]["before"] == spec["before"]),
            "wrong uniform reference")
    _same_inputs(b, twin)
    require(b.case["tail"] == twin.case["tail"] and b.fault == twin.fault
            and all(np.array_equal(getattr(b, k), getattr(twin, k))
                    for k in ("rows", "write", "material", "loaded")), "nonrepeatable controls")
    n = _same_inputs(a, b)
    changed = a.material[:n] != b.material[:n]
    first = np.flatnonzero(changed.any(axis=1))
    k = int(first[0]) if len(first) else n
    # The controller has already written command k when the material is set.
    require(np.array_equal(a.rows[:k+1], b.rows[:k+1])
            and np.array_equal(a.write[:min(k+1, n)], b.write[:min(k+1, n)])
            and np.array_equal(a.reaction[:k], b.reaction[:k]), "premature physical difference")
    common = a.loaded[:n] & b.loaded[:n] & changed
    split = _split(a)
    if split is not None:
        common &= split[0][:n, None]
    repeat_error = _rms((twin.reaction-b.reaction)[b.loaded, :2])
    threshold = max(1.e-4, 3*repeat_error)
    delta = a.reaction[:n, :, :2]-b.reaction[:n, :, :2]
    effect = _rms(delta[common])
    center = np.linalg.norm(a.xy[1:n+1] - b.xy[1:n+1], axis=2)
    peak_mm = 1000*np.where(common, center, 0.).max(axis=0, initial=0.)
    ticks = np.flatnonzero(common.any(axis=1))
    report = _report(a)
    observed = report["reached"] and a.complete and b.complete and effect > threshold
    return dict(target=report, control_mu=spec["before"], shared_ticks=n,
                first_material_tick=k if len(first) else None,
                first_changed_load_tick=int(ticks[0]) if len(ticks) else None,
                changed_loaded_samples=int(common.sum()), repeat_rms_n=repeat_error,
                threshold_n=threshold, tangent_rms_delta_n=effect,
                center_delta_mm=dict(zip(FEET, peak_mm.tolist())),
                response_observed=bool(observed), analysis_only=True, promote=False)
