"""Offline, full-trajectory diagnostics for the six force channels of Teacher96.

--base bound320 --inventory teacher96_inventory.csv --root replay_tree --out NEW
The replay_tree contains 005/{P,high,high-replay,low,low-replay}.npz etc.
An action-refinement run is a separate --root with receipt.json and
024/{P.npz,action.npz,action-replay.npz,search.jsonl}. Use --refine-mode
to inspect a still-running trial before its final receipt is written.
Missing ranks and malformed cases are retained. No training or promotion gate.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

from . import go2_gen2_deadline_map as gates
from . import go2_robust_foot_roll as pad
from .go2_gen2_deadline_motor_pair import first_output, validated_output
from .go2_gen2_deadline_transfer_pairs import contents, require
from .go2_teacher96_catalog import INVENTORY, PILOT, ROOT, digest, prefix_digest
from .go2_wrench_map_traces import pose
from ..experiments.go2_teacher96_action import LEG_ORDER, LIMITS, confirmed_support

TEACHER = ("teacher_request", "teacher_active", "teacher_action", "teacher_support")
MODES = ("high", "low", "action")
INVARIANTS = ("plan_hash", "boot", "rl_checkpoint", "rl_updates", "held_model", "stand",
              "links", "mu", "arm_joint_names", "g2_mass", "domain_mass", "freeze")
ERRORS = (KeyError, ValueError, TypeError, AssertionError, OSError, EOFError, BadZipFile, IndexError,
          OverflowError, AttributeError)


def _data(path, pin=None):
    raw = contents(path, pin)
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        return {k: f[k] for k in f.files if k not in ("pos", "quat")}, digest(raw)


def _first(mask):
    hit = np.flatnonzero(mask)
    return int(hit[0]) if hit.size else None


def _effective(z, b, e):
    """Verify the teacher overlay, keeping actor logs immutable.

    The original scorer accepts a single requested value held for two ticks.
    Here the teacher's additional log records only fresh even-tick proposals.
    Independently verify their causal window, permission, realized magnitude
    and provenance before exposing the combined, held stream to the scorer.
    """
    n = len(z["write"])
    targets, raw = z["robust_targets"], z["robust_policy_raw"]
    require(targets.shape == (n, 50) and raw.shape == (n, 12)
            and np.array_equal(targets[:, 2:14], raw)
            and np.array_equal(raw[1::2], raw[:n-1:2]), "inconsistent nominal requests")
    req, active, actions, support = (z[k] for k in TEACHER)
    require(req.shape == raw.shape and active.shape == (n,) and actions.shape == (n, 9)
            and support.shape == (n, 4) and np.isin(active, (0, 1)).all()
            and np.isin(support, (0, 1)).all() and np.isfinite(req).all()
            and np.isfinite(actions).all() and not actions[:, 6:].any()
            and (np.abs(actions) <= LIMITS+1.e-12).all(), "invalid force-only teacher record")
    active = active.astype(bool)
    ticks = np.arange(n)
    allowed = (ticks >= b) & (ticks < e) & (ticks % 2 == 0)
    require(not active[~allowed].any() and np.array_equal(req[~allowed], raw[~allowed])
            and not actions[~allowed].any(),
            "teacher outside window or on held tick")
    # Compare at each *actual* incoming residual. A decaying inherited change
    # after e is not permission to inject another correction.
    even = targets[::2, 14:26]
    prior = np.vstack((np.zeros((1, 12)), even[:-1]))
    baseline = np.clip(np.clip(raw[::2], -.04, .04), prior-.01, prior+.01)
    bounded = np.clip(np.clip(req[::2], -.04, .04), prior-.01, prior+.01)
    require(np.allclose(bounded, even, atol=1e-12, rtol=0)
            and np.array_equal(targets[1::2, 14:26], targets[:n-1:2, 14:26]),
            "incorrect projection or held delta")
    delta = bounded-baseline
    changed = (delta != 0).any(axis=1)
    require(np.array_equal(changed, active[::2]), "teacher activity mismatch")
    require(np.array_equal(req[~active], raw[~active]), "hidden inactive proposal")
    for k in np.flatnonzero(active):
        sensed = z["robust_feedback"]
        permitted = confirmed_support(sensed[k], sensed[k-1] if k else None, str(z["robust_phase"][k]))
        used = support[k].astype(bool)
        affected = np.any(delta[k//2, LEG_ORDER].reshape(4, 3) != 0, axis=1)
        require(used.sum() >= 2 and not np.any(used & ~permitted) and not np.any(affected & ~used)
                and actions[k, :6].any(), "unconfirmed or unrequested foot force")
    combined = np.repeat(req[::2], 2, axis=0)[:n]
    held = targets.copy()
    held[:, 2:14] = combined
    return dict(z, robust_targets=held, robust_policy_raw=combined), dict(
        active_updates=int(active.sum()), first_active=_first(active),
        peak_injected_rad=float(np.max(abs(delta), initial=0.)))


def _feet(z):
    """Integrate the 22 mm sphere rolling component at each physical sample."""
    _, _, get, prep = pose(z)
    rolls = []
    for j, leg in enumerate(pad.FEET):
        p, R = get(leg+"_foot")
        centres = p[prep:] + R[prep:].apply([-.002, 0., 0.])
        require(np.allclose(centres, z["rows"][:, 44+3*j:47+3*j], atol=2.e-6, rtol=0),
                "foot centre disagrees with recorded physical frame")
        rolls.append(pad.rolling(R[prep:]))
    return rolls


def _excursion(rows, rolls):
    feet = [pad.analyze(rows, j, roll) for j, roll in enumerate(rolls)]
    return dict(stance_center_mm=float(max(x["centre_mm"] for x in feet)),
                rolling_residual_mm=float(max(x["peak_residual_mm"] for x in feet)))


def _segment(rows, rolls, start, end):
    """State endpoints are inclusive, writes span [start, end)."""
    x = rows[start:end+1]
    if len(x) < 2:
        return None
    error = gates.velocity(x)-x[:-1, 56:59]
    return dict(start=start, end=start+len(x)-1, complete=start+len(x)-1 == end,
                max_tilt_deg=float(abs(x[:, 4:6]).max()),
                rms_error_vx_vy_wz=np.sqrt(np.mean(error**2, axis=0)).tolist(),
                rear_both_unloaded_ticks=int((x[:, 12:14] <= 5.).all(axis=1).sum()),
                **_excursion(x, [r[start:start+len(x)] for r in rolls]))


def _brake(rows, rolls, start, end):
    interval = _segment(rows, rolls, start, end)
    if interval is None:
        return None
    u = rows[start-1, 56:58]
    require(np.linalg.norm(u) > 0 and not rows[start, 56:].any(), "invalid release")
    theta = np.deg2rad(rows[start, 6]) + np.arctan2(u[1], u[0])
    side = np.array([-np.sin(theta), np.cos(theta)])
    x = rows[start:end+1]
    d = 1000.*(x[:, 1:3]-x[0, 1:3])
    lateral = d@side
    return dict(interval, stop_peak_mm=float(np.linalg.norm(d, axis=1).max()),
                end_mm=float(np.linalg.norm(d[-1])), lateral_peak_mm=float(abs(lateral).max()),
                lateral_end_mm=float(lateral[-1]),
                yaw_deg=float(np.rad2deg(np.unwrap(np.deg2rad(x[:, 6]))[-1])-x[0, 6]))


def _score(z, case):
    validated_output(z)
    score = gates.score(case, z)
    fields = ("ticks", "balance", "stand", "precise_stand", "command", "passed", "observed",
              "fault", "roll_deg", "pitch_deg", "first_violation", "violations", "tracking")
    stop = score["stop"]
    return dict({k: score[k] for k in fields}, functional=stop["functional"], strict=stop["strict"],
                recovery_ticks=stop["recovery"]["ticks"], reposition_ticks=stop["reposition"]["ticks"],
                rear_longest_unloaded_ticks=score["clearance"]["longest_rear_unloaded_ticks"])


def _metrics(z, case, score, b, e):
    rolls = _feet(z)
    rows = z["rows"]
    stops = [_brake(rows, rolls, a, t) for a, t in gates._segments(case)
             if a and a < len(rows) and not rows[a, 56:].any()]
    stops.append(_brake(rows, rolls, case["n"], case["n"]+case["tail"]))
    old = [v for v in score["violations"] if v["tick"] <= b]
    return dict(score, preexisting_violations=old, stops=stops, local=_segment(rows, rolls, b, e))


def _compare_motion(reference, actual):
    """Exact replay identity excluding wall times, compressed bytes and rendering."""
    ticks = len(reference["write"])
    fields = ["fault", "knee_z", "arm_tracking_ok", "domain_contacts", "arm_log"]
    for k in ("gen2_dispatch", "rl_anchor"):
        if k in reference or k in actual:
            fields.append(k)
    changed = [k for k in fields if k not in reference or k not in actual
               or not np.array_equal(reference[k], actual[k])]
    if len(actual["write"]) != ticks:
        changed.append("length")
    elif prefix_digest(reference, ticks) != prefix_digest(actual, ticks):
        changed.append("trajectory")
    return changed


def _input(reference, z, case):
    require(json.loads(str(z["case"])) == case, "different boot case")
    require(all(np.array_equal(z[k], reference[k]) for k in INVARIANTS), "different registered inputs")
    require(not z["g2_applied"].size and not z["domain_force"].size, "unregistered external force")
    require(np.array_equal(z["arm_target"], reference["arm_target"][:len(z["write"])]),
            "different arm target clock")


def _evaluate(reference, z, b, e, teacher):
    case = json.loads(str(reference["case"]))
    _input(reference, z, case)
    if teacher:
        view, audit = _effective(z, b, e)
    else:
        require(not any(k in z and z[k].any() for k in ("teacher_active", "teacher_action")),
                "unexpected parent intervention")
        view, audit = z, {}
    score = _score(view, case)
    result = _metrics(z, case, score, b, e)
    result["prefix_equal"] = (
        min(len(z["write"]), len(reference["write"])) >= b
        and prefix_digest(z, b) == prefix_digest(reference, b)
        and np.array_equal(z["arm_log"][:b], reference["arm_log"][:b])
        and np.array_equal(z["knee_z"][:b+1], reference["knee_z"][:b+1])
        and all(k in reference and k in z and np.array_equal(reference[k][:b], z[k][:b])
                for k in ("gen2_dispatch",) if k in reference or k in z))
    if not teacher:
        result["changed_from_original"] = _compare_motion(reference, z)
    elif result["prefix_equal"] and min(len(z["write"]), len(reference["write"])) > b:
        audit["motor"] = first_output(reference, z, b)
        k = audit["motor"]["first"]
        if k is not None:
            require(audit["first_active"] is not None and k >= audit["first_active"],
                    "motor differs before first effective correction")
    elif teacher:
        result["prefix_equal"] = False
    return dict(result, **audit)


def _decision_trace(path, mode, z, b, e):
    """Check actual query clock, expected budget and solver contribution."""
    data = contents(path)
    packets = json.loads(data)
    require(isinstance(packets, list) and all(type(p["k"]) is int for p in packets), "solver records")
    by_tick = {packet["k"]: packet for packet in packets}
    require(len(by_tick) == len(packets) and list(by_tick) == sorted(by_tick), "query order")
    obs, phase = z["robust_feedback"], z["robust_phase"]
    signature, due, planned, expected = None, b, False, []
    for k in range(b, min(e, len(obs))):
        support = confirmed_support(obs[k], obs[k-1] if k else None, str(phase[k]))
        require(np.array_equal(support, z["teacher_support"][k]), "incorrect support mask")
        state = (phase[k], *support, *(obs[k, 12:16] > 5), *obs[k, :3])
        if state != signature:
            signature, due, planned = state, k, False
        if k % 2 == 0 and support.sum() >= 2 and k >= due:
            expected.append(k)
            require(k in by_tick, f"missing query at tick {k}")
            packet = by_tick[k]
            require(packet["status"] in {"finite", "no_finite_trajectory", "speed_or_support",
                                         "bound_violation"}, "unknown solver outcome")
            planned, due = packet["status"] == "finite", k+8
            if planned:
                f, ramp, fractions = (np.asarray(packet[name]) for name in ("forces", "loads", "fraction"))
                require(f.shape == (12, 4, 3) and ramp.shape == (12, 4)
                        and fractions.shape == ((8,) if mode == "high" else (2,))
                        and np.isfinite(f).all() and np.isfinite(packet["cost"])
                        and ((0 <= ramp) & (ramp <= 1)).all()
                        and ((0 <= fractions) & (fractions <= 1)).all(), "wrong solver payload")
        require(not z["teacher_action"][k].any() or planned and k % 2 == 0,
                "fresh action without finite plan")
    require(expected == list(by_tick), "unexplained query")
    return dict(queries=len(packets), status=dict(Counter(p["status"] for p in packets)),
                sha256=digest(data))


def _delta(base, trial):
    result = {k: trial[k]-base[k] for k in ("roll_deg", "pitch_deg", "recovery_ticks",
                                            "rear_longest_unloaded_ticks")}
    a, b = base["tracking"]["max_error_pp"], trial["tracking"]["max_error_pp"]
    result["max_error_pp"] = None if a is None or b is None else b-a
    if base["local"] and trial["local"] and base["local"]["complete"] and trial["local"]["complete"]:
        result["local"] = {k: trial["local"][k]-base["local"][k] for k in
                           ("max_tilt_deg","stance_center_mm","rolling_residual_mm")}
    for stage, key in (("functional", "confirmed_tick"), ("strict", "confirmed_tick")):
        a, b = base[stage][key], trial[stage][key]
        result[stage+"_"+key] = None if a is None or b is None else b-a
    pairs = []
    for a, b in zip(base["stops"], trial["stops"]):
        if a and b and a["start"] == b["start"] and a["complete"] and b["complete"]:
            pairs.append(dict(start=a["start"], **{k:b[k]-a[k] for k in
                              ("stop_peak_mm", "end_mm", "lateral_peak_mm", "yaw_deg",
                               "stance_center_mm", "rolling_residual_mm")}))
    return dict(result, stops=pairs)


def _label(base, trial):
    # Compare the same-session P/T/R separately from P versus the archive.
    # The outer rank is always marked "drift" when archive identity is lost.
    if not trial["prefix_equal"] or not trial["replay_equal"]:
        return "unverified"
    if trial.get("prior_violation_mismatch"):
        return "unverified"
    if trial.get("before_motor_violations") or trial["preexisting_violations"]:
        return "failed_before_motor" if not trial["preexisting_violations"] else "failed_before_window"
    if not trial["active_updates"] or trial["motor"]["first"] is None:
        return "no_effect"
    if not trial["passed"]:
        if base["passed"]:
            return "lost"
        return "unresolved"
    return "retained" if base["passed"] else "recovered"


def _causal(baseline, trial, b):
    """A new write at k cannot repair a measured violation through row k."""
    first = (trial.get("motor") or {}).get("first")
    through = first if first is not None else b

    def prior(score):
        return [(v["tick"], v["gate"], v["reason"]) for v in score["violations"]
                if v["tick"] <= through]

    old, now = prior(baseline), prior(trial)
    return dict(first_possible_response=None if first is None else first+1,
                parent_preexisting=[v for v in old if v[0] <= b], before_motor_violations=old,
                prior_violation_mismatch=old != now)


def _branch(folder, mode, parent, baseline, b, e):
    path = folder/(mode+".npz")
    proof = folder/(mode+".json")
    replay = folder/(mode+"-replay.npz")
    if not path.exists():
        if proof.exists() or replay.exists():
            return dict(status="partial", error="missing "+path.name)
        return dict(status="missing")
    t, pin = _data(path)
    result = _evaluate(parent, t, b, e, True)
    result.update(_causal(baseline, result, b))
    result.update(sha256=pin, status="partial", replay_equal=False, delta=_delta(baseline, result))
    if mode in ("high", "low") and proof.exists():
        try:
            result["solver"] = _decision_trace(proof, mode, t, b, e)
        except ERRORS as exc:
            result["solver_error"] = _error(exc)["error"]
    if not replay.exists():
        if "solver_error" in result:
            result.update(status="invalid", local_result="unverified")
        result["error"] = "missing "+replay.name
        return result
    try:
        r, result["replay_sha256"] = _data(replay)
        _evaluate(parent, r, b, e, True)
        changed = _compare_motion(t, r)
        changed.extend(k for k in TEACHER if not np.array_equal(t[k], r[k]))
    except ERRORS as exc:
        # Retain the measured T outcome even when its independent re-run is broken.
        return dict(result, status="invalid", local_result="unverified", replay_error=_error(exc)["error"])
    result.update(replay_equal=not changed, replay_differences=changed)
    result["local_result"] = _label(baseline, result)
    if "solver_error" in result:
        result["status"] = "invalid"
        result["local_result"] = "unverified"
    elif result["local_result"] == "unverified":
        result["status"] = "unverified"
    elif mode == "action" or "solver" in result:
        result["status"] = "compared"
    else:
        result["error"] = "missing "+proof.name
        result["local_result"] = "unverified"
    return result


def _refine_module():
    """Import only for action trials. These helpers do not initialize the backend."""
    sys.path.insert(0, str(ROOT/"payload/runtime/docker/sim/app"))
    try:
        from ..experiments import go2_teacher96_refine
        return go2_teacher96_refine
    finally:
        sys.path.pop(0)


def _deployment(refine, z, knots):
    b = refine.BEGIN
    e = b+8
    expected = refine.commands(knots)[:8].copy()
    cancel = None
    obs = z["robust_feedback"]
    require(len(obs) >= e, "incomplete applied block")
    for k in range(b, e):
        state = refine.signature(obs[k], obs[k-1], z["robust_phase"][k])
        require(np.array_equal(state[1:5], z["teacher_support"][k]), "incorrect support mask")
        if k == b:
            start = state
        if state != start and cancel is None:
            cancel = k
        if cancel is not None or sum(state[1:5]) < 2:
            expected[k-b] = 0.
    require(np.allclose(z["teacher_action"][b:e], expected, atol=1.e-12, rtol=0),
            "deployment differs from winner or missed contact cancellation")
    return dict(cancel=cancel, applied=int(z["teacher_active"].sum()))


def _audit_search(refine, records, seed, parent_terms):
    """Replay optimization arithmetic from the ledger, never simulate the 99 trials."""
    def evaluate(generation, i, knots):
        rec = records[33*generation+i]
        require((rec["generation"], rec["i"]) == (generation, i)
                and np.shape(rec["knots"]) == (3, 6)
                and np.allclose(knots, rec["knots"], rtol=0, atol=1.e-8)
                and type(rec["active"]) is int and 0 <= rec["active"] <= 12
                and len(bytes.fromhex(rec["sha256"])) == 32, "inconsistent search record")
        terms = rec["terms"]
        if not knots.any():
            require(terms and terms.keys() == parent_terms.keys() and rec["active"] == 0
                    and all(np.isclose(terms[k], v, atol=1.e-12, rtol=1.e-12)
                            for k, v in parent_terms.items()), "zero action differs from P")
        if terms is None:
            return np.inf
        require(terms.keys() == parent_terms.keys()
                and all(np.isfinite(v) and v >= 0 for v in terms.values()), "wrong short cost")
        return sum(terms.values())

    require(len(records) == 99 and parent_terms, "incomplete search or unusable P")
    cost, knots, generation, i = refine.search(seed, evaluate)
    return dict(winner=[generation, i], knots=knots.tolist(), objective=cost)


def _refinement(folder, p, row, packet, mode, receipt, base=None):
    refine = _refine_module()
    path = folder/"search.jsonl"
    raw = contents(path) if path.exists() else b""
    lines = raw.split(b"\n")
    # An in-flight writer may still be appending the last line.
    records = [json.loads(line) for line in lines[:-1]]
    parent_terms = refine.score(p)
    require(parent_terms, "P failed short forecast")
    result = dict(mode=mode, samples=len(records), feasible=sum(r["terms"] is not None for r in records),
                  ledger_sha256=digest(raw), parent_objective=sum(parent_terms.values()),
                  prediction_end_exclusive=refine.BEGIN+refine.HORIZON, status="partial")
    require(len(records) <= 99, "extra samples")
    if receipt is None:
        return result
    receipt = json.loads(contents(receipt))
    require(receipt["accepted"] is True and receipt["training"] is False
            and receipt["promote"] is False and receipt["scope"] == "one action-space query"
            and not lines[-1], "unexpected refinement receipt or cut ledger")
    stats = receipt["refinement"]
    mode = mode or stats["mode"]
    result["mode"] = mode
    require(stats["mode"] == mode and mode in MODES and stats["begin"] == refine.BEGIN
            and stats["samples"] == 99 and stats["physical_replays"] is True
            and stats["matched"] is True, "wrong refinement or replay")
    if packet is None and mode in ("high", "low"):
        pilot = base/"v2-review1256/force-pilot"
        attempt = json.loads(contents(pilot/"result.json"))["attempt"]
        require(attempt.startswith("try-") and Path(attempt).name == attempt, "invalid attempt")
        packet = pilot/attempt/"work/trials/rank-024.npz"
    seed = refine.initial(packet, folder/"P.npz", mode, row)
    require(np.shape(stats["seed"]) == (3, 6) and np.allclose(seed, stats["seed"], atol=1.e-10, rtol=0),
            "wrong proposal seed")
    best = _audit_search(refine, records, np.asarray(stats["seed"]), parent_terms)
    require(stats["objective"] == best["objective"] and stats["winner"] == best["winner"]
            and np.shape(stats["knots"]) == (3, 6)
            and np.allclose(stats["knots"], best["knots"], atol=1.e-8, rtol=0), "wrong search winner")
    z, _ = _data(folder/"action.npz")
    actual = _deployment(refine, z, stats["knots"])
    require(all(stats[k] == v for k, v in actual.items()), "incorrect deployment receipt")
    measured = refine.score(z)
    return dict(result, **actual, status="audited", winner=best["winner"],
                search_objective=best["objective"],
                deployed_objective=sum(measured.values()) if measured else None)


def _error(exc):
    return dict(status="invalid", error=f"{type(exc).__name__} {str(exc)[:240]}")


def _rank(row, root, reference, score, refinement=None):
    rank = int(row["rank"])
    folder = root/f"{rank:03d}"
    b, e = int(row["local_begin"]), int(row["local_end_exclusive"])
    if refinement is not None:
        b = _refine_module().BEGIN
        e = b+8
    case = json.loads(str(reference["case"]))
    base = _metrics(reference, case, score, b, e)
    result = dict(rank=rank, source_sha256=row["sha256"], event=row["event"], tick=int(row["tick"]),
                  begin=b, end_exclusive=e, archive=base, status="missing")
    if not (folder/"P.npz").exists():
        if folder.exists() and any(folder.iterdir()):
            result.update(status="partial", error="missing P.npz")
        return result
    try:
        require(not folder.is_symlink(), "indirect trial directory")
        p, pin = _data(folder/"P.npz")
        parent = _evaluate(reference, p, b, e, False)
        result["P"] = dict(parent, sha256=pin)
    except ERRORS as error:
        return dict(result, **_error(error))
    modes = ("action",) if refinement is not None else ("high", "low")
    for mode in modes:
        try:
            result[mode] = _branch(folder, mode, p, parent, b, e)
        except ERRORS as error:
            result[mode] = _error(error)
    if refinement is not None:
        try:
            info = _refinement(folder, p, row, **refinement)
        except ERRORS as error:
            info = _error(error)
        result["refinement"] = info
        if info["status"] != "audited":
            action = result["action"]
            if action["status"] != "invalid":
                action["status"] = info["status"]
            action["local_result"] = "unverified"
    status = {result[k]["status"] for k in modes}
    result["status"] = ("invalid" if "invalid" in status else
                        "drift" if parent["changed_from_original"] else
                        "unverified" if "unverified" in status else
                        "compared" if status == {"compared"} else "partial")
    for mode in modes:
        branch = result[mode]
        branch["archive_result"] = (branch["local_result"] if branch["status"] == "compared"
                                    and not parent["changed_from_original"] else "unverified")
    return result


TRANSITIONS = (2,3,24,36)


def transition_window(commands):
    before, after = commands[:-1], commands[1:]
    starts = (~before.any(axis=1) & after.any(axis=1)) | (
        (before[:,0]*after[:,0]<0.) & (before[:,2]*after[:,2]<0.))
    require(starts.any(), "no transition")
    begin = int(np.flatnonzero(starts)[0])+1
    changed = (commands[begin:] != commands[begin]).any(axis=1)
    require(changed.any(), "incomplete parent command")
    return begin, begin+int(np.flatnonzero(changed)[0])


def compare(base, inventory, root, ranks=None, refine_mode=None, packet=None, *, transition=False):
    receipt = root/"receipt.json"
    refinement = None
    if (refine_mode is not None or (root/"024/search.jsonl").exists()
            or (root/"024/action.npz").exists()):
        require(ranks is None or list(ranks) == [24], "one refinement root covers rank 24 only")
        ranks = [24]
        refinement = dict(receipt=receipt if receipt.exists() else None,
                          mode=refine_mode, packet=packet, base=base)
    text = contents(inventory, INVENTORY).decode()
    if transition:
        require(refinement is None and ranks is None,"post-hoc run has its own fixed set")
        ranks = TRANSITIONS
    groups = defaultdict(list)
    for row in csv.DictReader(StringIO(text)):
        if ranks is None or int(row["rank"]) in ranks:
            groups[row["sha256"]].append(row)
    require(groups and (ranks is None or len(ranks) == sum(map(len, groups.values()))), "unknown rank")
    items = []
    for pin, rows in groups.items():
        try:
            reference, _ = _data(base/rows[0]["relative_to_bound320"], pin)
            score = _score(reference, json.loads(str(reference["case"])))
        except ERRORS as error:
            items.extend(dict(rank=int(r["rank"]), source_sha256=pin, **_error(error)) for r in rows)
            continue
        for row in rows:
            try:
                if transition:
                    require(not score["passed"], "parent is not a registered failure")
                    b,e = transition_window(reference["robust_feedback"][:,:3])
                    row=dict(row,local_begin=b,local_end_exclusive=e,event="transition_diagnostic")
                items.append(_rank(row, root, reference, score, refinement))
            except ERRORS as error:
                items.append(dict(rank=int(row["rank"]), source_sha256=pin, **_error(error)))
    items.sort(key=lambda item: item["rank"])
    scores = {r["source_sha256"]: r["archive"] for r in items if "archive" in r}
    summary = dict(ranks=len(items), original_count=len(groups), scored_original_count=len(scores),
                   originals_passed=sum(int(s["passed"]) for s in scores.values()),
                   windows_passed=sum(int(r["archive"]["passed"]) for r in items if "archive" in r),
                   failed_before_window=sum(bool(r["archive"]["preexisting_violations"])
                                            for r in items if "archive" in r),
                   status=dict(Counter(r["status"] for r in items)))
    return dict(summary=summary, records=items, train=False, promote=False, teacher_certified=False,
                inventory_sha256=INVENTORY, gates=gates.VERSION,
                study="transition_diagnostic" if transition else "refinement" if refinement else "live",
                scope="Open six-axis diagnostic. No teacher acceptance or 10% cost verdict.")


def _table(record):
    if "archive" not in record:
        yield dict(rank=record["rank"], rank_status=record["status"], error=record.get("error"))
        return
    for key in ("archive", "P", *MODES):
        if key not in record:
            continue
        s = record[key]
        info = record.get("refinement", {}) if key == "action" else {}
        row = dict(rank=record["rank"], rank_status=record["status"], branch=key,
                   branch_status=s.get("status", "scored"), result=s.get("local_result"),
                   archive_result=s.get("archive_result"),
                   error=(s.get("error") or s.get("solver_error") or s.get("replay_error")
                          or info.get("error") or record.get("error")),
                   first_possible_response=s.get("first_possible_response"),
                   prior_violation_mismatch=s.get("prior_violation_mismatch"),
                   prefix_equal=s.get("prefix_equal"), replay_equal=s.get("replay_equal"),
                   solver_queries=s.get("solver", {}).get("queries"), active_updates=s.get("active_updates"),
                   first_motor=s.get("motor", {}).get("first"))
        if info:
            row.update({k:info.get(k) for k in ("mode", "samples", "feasible", "cancel", "parent_objective",
                                               "search_objective", "deployed_objective")})
        if "passed" in s:
            last = s["stops"][-1] or {}
            row.update({k:s[k] for k in ("passed","balance","stand","precise_stand","command","ticks",
                      "roll_deg","pitch_deg","recovery_ticks","rear_longest_unloaded_ticks")})
            row.update({k:last.get(k) for k in ("stop_peak_mm","end_mm","lateral_peak_mm","yaw_deg",
                                             "stance_center_mm","rolling_residual_mm")})
            row.update(max_error_pp=s["tracking"]["max_error_pp"],
                       confirmed_tick=s["functional"]["confirmed_tick"],
                       first_violation=(s["first_violation"] or {}).get("reason"),
                       first_violation_tick=(s["first_violation"] or {}).get("tick"))
        yield row


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    for flag in ("base", "inventory", "root", "out"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--ranks", help="Comma-separated rank numbers, or pilot. Default all 96.")
    p.add_argument("--transition",action="store_true",help="Separate post-hoc study of four parent failures")
    p.add_argument("--refine-mode", choices=MODES, help="Inspect one rank-24 refinement root.")
    p.add_argument("--packet", type=Path, help="Override the pinned rank-024 force packet path.")
    args = p.parse_args(argv)
    ranks = None if not args.ranks else PILOT if args.ranks == "pilot" else list(map(int,args.ranks.split(",")))
    require(args.root.is_dir() and not args.out.exists(), "expected input root and new output folder")
    report = compare(args.base, args.inventory, args.root, ranks, args.refine_mode, args.packet,
                     transition=args.transition)
    args.out.mkdir(parents=True, exist_ok=False)
    table = [r for record in report["records"] for r in _table(record)]
    with (args.out/"comparison.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in table for k in row)))
        writer.writeheader()
        writer.writerows(table)
    with (args.out/"report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False, default=lambda x:x.item())
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
