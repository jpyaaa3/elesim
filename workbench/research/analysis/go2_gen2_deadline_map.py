"""Public Go2 study diagnostics on the physical 100 Hz clock.

The public 64 prototype map is exposed data. Even a perfect map must not
substitute for a separately registered screen, paired controls, or a seal.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .go2_compound_audit import check_force
from .go2_compound_score import commanded, history, solver_audit, stance_excursion, velocity
from .go2_compound_transitions import response_ms
from .go2_gen2_disturbance import tracking_windows
from .go2_gen2_dynamics import NATIVE, STAND, STAND_FILE
from .go2_gen2_functional_stop import _dynamics, analyze
from .go2_gen2_surface import exposure
from .go2_robust_acceptance_trials import audit_targets
from ..support.go2_gen2_criteria import criteria


AXES = ("vx", "vy", "wz")
VERSION = "public-100hz-1"


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _pin(path):
    _require(path.is_file() and not path.is_symlink(), "missing or indirect "+path.name)
    return sha256(path.read_bytes()).hexdigest()


def _first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def _longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    return int((edges[:, 1]-edges[:, 0]).max(initial=0))


def _event(events, tick, gate, reason, **detail):
    if tick is not None:
        events.append(dict(tick=int(tick), gate=gate, reason=reason, **detail))


def _segments(case):
    n = case["n"]
    clock = [0, *(k for k, _ in case.get("switch", ())), n]
    _require(all(type(k) is int for k in clock) and np.all(np.diff(clock) > 0),
             "unordered command clock")
    return list(zip(clock[:-1], clock[1:]))


def _phase(case, k, spans):
    if k == 0:
        return "initial"
    if any(a < k < b for a, b in spans):
        return "impact_recovery"
    if k > case["n"]:
        return "braking" if k <= case["n"]+24 else "stand_return"
    u = commanded(case, case["n"])
    for a, b in _segments(case):
        if a < k <= b:
            if not u[a].any():
                return "restart_pause"
            if not a:
                return "start" if k <= 24 else "cruise"
            if not u[a-1].any():
                return "restart"
            if b-a < 50:
                return "pulse"
            return "reversal" if k <= a+30 else "tracking"
    return "unobserved"


def _window(v, u, a, b, rules, issues):
    _require(0 <= a < b <= len(u) and b-a >= 50 and (u[a:b] == u[a]).all() and u[a].any(),
             "tracking window straddles a command")
    record = dict(start=a, end=b, command=u[a].tolist(), measured=b <= len(v))
    if b > len(v):
        _event(issues, len(v), "command", "missing_tracking", scheduled_end=b)
        return record
    mean, active = v[a:b].mean(0), u[a] != 0.
    ratio = 100.*mean[active]/u[a, active]
    worst = float(abs(ratio-100.).max())
    leak = np.mean(abs(v[a:b]), axis=0)
    if worst > rules.tolerance + 1.e-8:
        _event(issues, b, "command", "tracking", excess_pp=worst-rules.tolerance,
               axis=AXES[np.flatnonzero(active)[np.argmax(abs(ratio-100.))]])
    if not active[2] and leak[2] > .08+1.e-10:
        _event(issues, b, "command", "yaw_leak", excess_radps=float(leak[2]-.08))
    record.update(means=mean.tolist(), error_pp=worst,
                  active_pct={AXES[i]: float(100.*mean[i]/u[a, i]) for i in np.flatnonzero(active)},
                  inactive_abs={AXES[i]: float(leak[i]) for i in np.flatnonzero(~active)})
    return record


def _edge(v, u, a, b, issues):
    """A 28-tick pulse has no 50-tick steady-state window."""
    active = np.flatnonzero(u[a-1] != u[a])
    _require(a >= 10 and len(active), "unsupported command change")
    short = b-a < 50
    out = dict(start=a, end=b, ticks=b-a, short=short, responses={})
    for axis in active:
        val = response_ms(v, a, b, axis, u[a, axis]-u[a-1, axis]) if len(v) >= a else None
        r = v[a:b, axis]/u[a, axis] if u[a, axis] else np.empty(0)
        spans = np.lib.stride_tricks.sliding_window_view(r > 0, 5) if len(r) >= 5 else None
        signed = None if spans is None else _first(spans.all(axis=1))
        out["responses"][AXES[axis]] = dict(response_ms=val, sign5_start_ms=(
            None if signed is None else 10*signed), pulse_ratio=float(r.mean()) if len(r) else None,
            last_100ms_ratio=float(r[-10:].mean()) if len(r) >= 10 else None)
        # This response measure is the existing five-sample, 10 percent
        # displacement criterion. Crossing zero is recorded independently.
        if short and (val is None or len(v) < b):
            _event(issues, min(b, len(v)), "command", "no_pulse_response", axis=AXES[axis])
    for i in np.flatnonzero((u[a] == u[a-1]) & (u[a] != 0.)):
        lo = a-10
        index = _first(v[lo:min(b, a+30), i]*u[a, i] <= 0.)
        if index is not None:
            _event(issues, lo+1+index, "command", "interruption", axis=AXES[i], switch=a)
    return out


def _pause(mask, a, b, rules):
    if len(mask) <= b:
        return dict(release=a, restart=b, ok=False, first_violation=len(mask)-1,
                    reason="incomplete_pause")
    info, bad = rules.restart(mask[a+1:b+1].tolist(), a)
    first = min(bad) if bad else (None, None)
    return dict(info, release=a, restart=b, ok=not bad, first_violation=first[0], reason=first[1])


def motion(case, rows, functional, spans, issues, *, dispatch=None):
    """Evaluate acceptance windows only where the external command is constant."""
    n = case["n"]
    rules = criteria(case)
    u, v = commanded(case, n), velocity(rows)
    segments = _segments(case)
    windows, edges, pauses = [], [], []
    if not rows[0, 9]:
        _event(issues, 0, "balance", "initial_stand")
    outside = np.flatnonzero(np.diff(np.r_[False, u[:min(n, len(v))].any(1), False]))
    for a, b in outside.reshape(-1, 2):
        ready = functional[a:b]
        mid = _first(ready & np.maximum.accumulate(~ready))
        if mid is not None:
            _event(issues, a+mid, "balance", "unrequested_stop")
    for a, b in segments:
        if not u[a].any():
            _require(case.get("gen2_restart") == "stand" and b-a == 220 and b % 2 == 0,
                     "unregistered pause")
            item = _pause(functional, a, b, rules)
            item["precision"] = _pause(rows[:, 9].astype(bool), a, b, rules)
            _event(issues, item["first_violation"], "stand", item["reason"])
            _require(dispatch is not None and dispatch.shape == (len(v), 6)
                     and np.isfinite(dispatch).all() and (dispatch[:, 0] == np.arange(len(v))).all()
                     and np.isin(dispatch[:, 2], [0, 1]).all() and not dispatch[1::2, 2].any(),
                     "unproven restart dispatch")
            hit = _first((dispatch[b:n, 1] == -1) & (dispatch[b:n, 2] == 1))
            item["first_fresh_cts"] = None if hit is None else b+hit
            if hit is None:
                _event(issues, min(len(v), n), "command", "restart_not_delivered", requested=b)
            pauses.append(item)
            continue
        if a and u[a-1].any():
            edges.append(_edge(v, u, a, b, issues))
        if b-a >= 50:
            windows.append((150, 350) if len(segments) == 1 else (b-50, b))
        else:
            _require(a and b-a == 28 and b < n and u[b].any(), "unsupported short pulse")
    _require(bool(windows), "missing tracking schedule")
    if spans:
        windows = tracking_windows(windows, u, spans)
    measures = [_window(v, u, a, b, rules, issues) for a, b in windows]
    for e in edges:
        if e["short"]:
            follow = next((x for x in measures if x["start"] >= e["end"]), None)
            _require(follow is not None, "missing sustained command after pulse")
            e["next_window_end"] = follow["end"]
            e["recovered"] = bool(follow["measured"] and follow["error_pp"] <= rules.tolerance+1.e-8)
    return dict(windows=measures, edges=edges, pauses=pauses,
                max_error_pp=max((x["error_pp"] for x in measures if x["measured"]), default=None),
                body_xy_m=(.01*v[:n, :2].sum(0)).tolist(),
                turn_deg=float(np.rad2deg(.01*v[:n, 2].sum())))


def _arm(case, z, ticks):
    from ..experiments.go2_gen2_deadline_training_worker import _verify_inertia
    _verify_inertia(case["gen2_carry"], z)
    spec = case["gen2_carry"]["expected"]
    warm = case.get("settle", 180)
    links = z["links"].tolist()
    mass = z["g2_mass"]
    _require(str(z["held_model"]) == spec["model_sha256"], "wrong payload model")
    q = np.asarray(case["gen2_probe"]["q"])
    offset = case.get("gen2_brake_sweep", {}).get("start", 0)
    target = q[np.clip(np.arange(ticks)-offset, 0, len(q)-1)]
    actual = z["arm_measured"]
    samples = z["held_samples"]
    _require(q.shape == (2*case["gen2_probe"]["half_ticks"]+1, 4)
             and np.array_equal(z["arm_target"], target) and actual.shape == (ticks, 12)
             and samples.shape == (warm+ticks+1, 14+7*len(links)) and np.isfinite(samples).all()
             and np.array_equal(z["held_ticks"], np.arange(len(samples))-warm)
             and np.array_equal(samples[warm+1:, :12], actual), "wrong encoder or arm target clock")
    expected = np.repeat(target, [1, 1, 5, 5], axis=1)
    ratio = float(np.max(abs(expected-actual)/np.array([.001]+[.015]*11)))
    _require(np.isclose(ratio, float(z["arm_max_ratio"])), "arm tracking ratio mismatch")
    tracking = ratio <= 1. and not z["domain_contacts"].size
    _require(tracking == bool(z["arm_tracking_ok"]), "arm tracking status mismatch")
    measured = np.column_stack((actual[:, :2], actual[:, 2:7].mean(1), actual[:, 7:].mean(1)))
    following = np.diff(measured, axis=0)*np.diff(target, axis=0) > 0.
    active = np.ptp(q, axis=0) > 1.e-8
    reached = bool(active.any() and tracking and ticks >= offset+len(q)
                   and following[:, active].any(axis=0).all())
    return dict(mode=spec["mode"], payload_kg=spec["payload"]["mass_kg"],
                payload_center_m=spec["payload"]["center_m"], engine_mass_kg=float(mass.sum()),
                tracking=tracking, worst_tracking_ratio=ratio, reached=reached,
                observed_axes=following.any(axis=0).tolist(), commanded_axes=active.tolist(),
                simultaneous_ticks=int(following.all(axis=1).sum()),
                braking_four_axes_ticks=int(following[case["n"]-1:].all(axis=1).sum()))


def _clearance(case, z):
    r, knee = z["rows"], z["knee_z"]
    _require(knee.shape == (len(r), 4) and np.isfinite(knee).all(), "missing knee height")
    front = knee[:, :2].min(1)
    bearing = r[:, 10:14] > 5.
    pairs = bearing[:, 0] & bearing[:, 3], bearing[:, 1] & bearing[:, 2]
    turns = np.where(pairs[0] == pairs[1], 0, np.where(pairs[0], 1, -1))
    turns = turns[:case["n"]]
    turns = turns[turns != 0]
    metrics = dict(min_knee_m=knee.min(0).tolist(), min_front_tick=int(front.argmin()),
                   first_front_below_150mm=_first(front < .15),
                   diagonal_transfers=int(np.count_nonzero(np.diff(turns))),
                   longest_rear_unloaded_ticks=_longest(~bearing[:, 2:].any(1)),
                   longest_front_unloaded_ticks=_longest(~bearing[:, :2].any(1)),
                   longest_airborne_ticks=_longest(r[:, 10:14].sum(1) < 1.))
    # These paths are compound turns. The straight-line drift and yaw limits
    # are not their acceptance limits. Measure every release from its own row.
    braking = []
    intervals = [(a, b) for a, b in _segments(case) if a and a < len(r) and not r[a, 56:].any()]
    for a, b in [*intervals, (case["n"], case["n"]+case["tail"])]:
        if a >= len(r):
            continue
        stop = r[a:b+1]
        drift = np.linalg.norm(stop[:, 1:3]-stop[0, 1:3], axis=1)
        angle = np.rad2deg(np.unwrap(np.deg2rad(stop[:, 6])))
        braking.append(dict(release=a, peak_mm=float(1000*drift.max()),
                            end_mm=float(1000*drift[-1]), peak_tick=int(a+drift.argmax()),
                            net_yaw_deg=float(angle[-1]-angle[0]),
                            stance_excursion_mm=float(stance_excursion(stop).max(initial=0.))))
    return dict(metrics, braking=braking, directional_precision_gate=False)


def score(case, z, stand=None):
    """Validated row-level diagnostics. Provenance hashes are bound at cohort entry."""
    rules = criteria(case)
    r, w = z["rows"], z["write"]
    ticks = len(w)
    fault = str(z["fault"])
    _require(case["path"] == "D2" and case["tail"] == rules.tail and ticks > 0
             and case["robust"]["mode"] == "gen2" and not case["robust"].get("sigma")
             and str(z["rl_checkpoint"]) == case["robust"]["sha256"],
             "unsupported motion, checkpoint or tail")
    history(z, case, r, w, z["ms"], fault)
    flags = solver_audit(z, case, w)
    _require(all(flags), "unverified, shared or solver-dependent leg writer")
    check_force(z, case, dict(audited=True, solo=True, ticks=ticks, fault=fault))
    motor = audit_targets(z, case, case.get("ablate", "dr"))
    sensor = z["rl_sensors"]
    _require(sensor.shape == (ticks, 26) and np.isfinite(sensor).all()
             and np.array_equal(sensor[:, 0], np.arange(ticks))
             and np.array_equal(sensor[:, 1], np.arange(ticks)), "wrong arm observation clock")
    stop = analyze(case, z, stand)
    functional, _ = _dynamics(r, case["n"], rules)
    spans, impulses = [], []
    if "gen2_impacts" in case:
        from .go2_gen2_impact_readback import verify_trace
        impulses = verify_trace(case["gen2_impacts"], z, ticks, planned_ticks=case["n"]+case["tail"])
        spans = [(item["start"], item["recovery_end"]) for item in impulses]
    events = []
    for label in ("recovery", "reposition", "low_body", "support_loss"):
        _event(events, stop[label]["first_tick"], "balance", label)
    excess = stop["first_excess_tick"]
    if excess is not None:
        limit = 20 if any(a < excess < b for a, b in spans) else rules.tilt
        _event(events, excess, "balance", "tilt", limit_deg=limit,
               excess_deg=float(max(abs(r[excess, 4:6]))-limit))
    if fault or not stop["complete"]:
        _event(events, ticks, "balance", fault or "incomplete")
    if not stop["functional"]["ok"]:
        first = stop["functional"]["first_violation"]
        _event(events, first if first is not None else ticks, "stand", "functional_stand")
    tracking = motion(case, r, functional, spans, events, dispatch=z.get("gen2_dispatch"))
    arm = _arm(case, z, ticks)
    surface = exposure(z, case)
    if not surface["reached"]:
        _event(events, min(ticks, case["n"]), "exposure", "floor_not_reached")
    if not arm["reached"]:
        _event(events, ticks, "exposure", "arm_not_reached")
    delivered = bool(len(impulses) == len(case.get("gen2_impacts", {}).get("events", []))
                     and all(item["passed"] and item["complete_impulse"] for item in impulses))
    if not delivered:
        _event(events, ticks, "exposure", "impulse_not_delivered")
    calibrated = dict(writer=True, motor=True, sensor_clock=True, commanded=True,
                      arm=arm["tracking"], arm_motion=arm["reached"], floor=surface["reached"],
                      force=delivered, complete=stop["complete"])
    for entry in events:
        k = entry["tick"]
        entry["phase"] = _phase(case, k, spans)
        entry["writer"] = "D2"
        entry["servo_phase"] = str(z["robust_phase"][max(0, min(k-1, ticks-1))])
    events.sort(key=lambda x: x["tick"])
    balance = not any(e["gate"] == "balance" for e in events)
    stand_ok = not any(e["gate"] == "stand" for e in events)
    command = not any(e["gate"] == "command" for e in events)
    first = events[0] if events else None
    label = case.get("gen2_screen", Path(case["robust"]["path"]).stem)
    return dict(key=case["key"], role=label, scene=case["scene"], ticks=ticks,
                checkpoint=str(z["rl_checkpoint"]), updates=int(z["rl_updates"]), fault=fault,
                writer=dict(owner="D2", writes=ticks, solver_calls=0, **motor),
                calibration=calibrated, observed=all(calibrated.values()), balance=balance,
                stand=stand_ok, precise_stand=stop["strict"]["ok"], command=command,
                passed=bool(not events and all(calibrated.values())),
                first_violation=first, violations=events, tracking=tracking, stop=stop,
                first_motion_violation=next((x for x in events if x["gate"] != "exposure"), None),
                material=dict(boundary=surface["boundary"], reached=surface["reached"],
                              transitioned_feet=surface["transitioned_feet"]),
                clearance=_clearance(case, z), arm=arm, impact=impulses,
                roll_deg=float(abs(r[:, 4]).max()), pitch_deg=float(abs(r[:, 5]).max()))


def _binding(trials, plan_hash, files, weights):
    manifest = trials.parent.parent/"manifest.json"
    m = json.loads(manifest.read_bytes())
    a, inputs = m["artifacts"], m["inputs"]
    _require(m["accepted"] is True and m["complete"] is True
             and inputs["cases"]["."]["sha256"] == plan_hash
             and inputs["sim_source"]["elesim_sim/robot/go2/home_gait/loaded_stand.npz"]["sha256"] == STAND
             and all(inputs[label]["."]["sha256"] == value for label, value in weights.items())
             and all(a["work/trials/"+name]["sha256"] == _pin(trials/name)
                     for name in ("receipt.json", "engine.json"))
             and all(a["work/trials/results/"+name]["sha256"] == value for name, value in files.items()),
             "different bench, manifest or result digest")
    return dict(manifest_sha256=_pin(manifest), gpu_uuid=m["executor"]["gpu_uuid"],
                image=m["executor"]["roles"]["sim"]["image_id"],
                source=m["source"]["code_sha256"], git_head=m["source"]["git_head"],
                config=inputs["sim_yaml"]["."]["sha256"], weights=weights,
                research=sha256(json.dumps(inputs["research"], sort_keys=True).encode()).hexdigest())


def cohort(trials, plan_path, stand_path=STAND_FILE, *, archive_root=None):
    from ..experiments import go2_gen2_deadline_public as public
    plan = json.loads(plan_path.read_bytes())
    checked = deepcopy(plan)
    if archive_root is not None:
        # The archived trace must match the original path byte for byte.
        # Relocate the checkpoint only in the independent file-read check.
        for c in checked:
            tag = c["gen2_screen"]
            _require(tag in public.WEIGHTS, "unknown public checkpoint")
            suffix = Path("jobs-brake780-"+tag)/"optimized/work/trials/results"/(tag+"-v10.npz")
            _require(Path(c["robust"]["path"]).parts[-len(suffix.parts):] == suffix.parts,
                     "unregistered archive path")
            c["robust"]["path"] = str(archive_root.absolute()/suffix)
    public.check_panel(checked)
    receipt = trials/"receipt.json"
    manifest = json.loads(receipt.read_bytes())
    files = manifest["files"]
    results = trials/"results"
    _require(manifest["accepted"] is True and set(files) == {r["name"]+".npz" for r in plan}
             == {p.name for p in results.glob("*.npz")} and len(files) == len(plan),
             "different acquisition inventory")
    _require(_pin(stand_path) == STAND, "changed Stand reference")
    engine = trials/"engine.json"
    native = engine.is_file() and NATIVE in json.loads(engine.read_bytes()).values()
    _require(native, "unverified real physics extension")
    plan_hash = _pin(plan_path)
    provenance = _binding(trials, plan_hash, files, public.WEIGHTS)
    with np.load(stand_path, allow_pickle=False) as ref:
        stand = dict(ref)
    records = {}
    for entry in plan:
        name = entry["name"]
        path = results/(name+".npz")
        _require(path.name == name+".npz" and _pin(path) == files[path.name], "different trace")
        case = dict(entry, boot=True)
        with np.load(path, allow_pickle=False) as z:
            _require(str(z["plan_hash"]) == plan_hash and json.loads(str(z["case"])) == case
                     and z["rl_updates"] == 10, "changed controller or plan")
            row = score(case, z, stand)
        records[name] = dict(row, sha256=files[path.name])
    summary = {}
    for label in public.WEIGHTS:
        rows = [r for r in records.values() if r["role"] == label]
        _require(len(rows) == 8 and {r["key"] for r in rows} == set(public.KEYS), "missing seed")
        summary[label] = {k: sum(bool(r[k]) for r in rows) for k in
                          ("observed", "balance", "stand", "precise_stand", "command", "passed")}
    return dict(version=VERSION, public_only=True, study_only=True, promote=False, training=False,
                deployed=False, sealed=False, eligible_for_screen=False, batch=plan[0]["deadline_public"],
                plan_sha256=plan_hash, receipt_sha256=_pin(receipt), stand_sha256=STAND,
                provenance=provenance, native_verified=native, engine_sha256=_pin(engine),
                summary=summary, records=records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--stand", type=Path, default=STAND_FILE)
    parser.add_argument("--archive-root", type=Path)
    args = parser.parse_args()
    result = cohort(args.trials, args.plan, args.stand, archive_root=args.archive_root)
    print(json.dumps(result, default=lambda x: x.tolist(), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
