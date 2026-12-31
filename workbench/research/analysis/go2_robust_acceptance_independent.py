"""Second-process audit of raw scores and separate body-frame arithmetic.

The child receives three hashes and a root. It does not ingest a report or
any of the parent process's per-trial verdicts, and never launches physics.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import go2_robust_acceptance_registry as reg
from .go2_robust_acceptance_registry import Evidence, require

RECORDS = "acceptance/records.json"
MODULE = "workbench.research.analysis.go2_robust_acceptance_independent"


def _stand(rows, ref):
    """Apply inverse yaw, pitch and roll explicitly to each world foot."""
    feet = rows[:, 44:56].reshape(-1, 4, 3)
    x, y, z = (feet-rows[:, None, 1:4]).transpose(2, 0, 1)
    r, p, a = np.radians(rows[:, 4:7]).T[:, :, None]
    front = np.cos(a)*x + np.sin(a)*y
    side = np.cos(a)*y - np.sin(a)*x
    dx = np.cos(p)*front - np.sin(p)*z - ref["feet"][:, 0]
    dy = np.cos(r)*side + np.sin(r)*(np.sin(p)*front + np.cos(p)*z) - ref["feet"][:, 1]
    return np.logical_and.reduce((
        rows[:, 10:14].min(axis=1) > 5.,
        np.ptp(feet[:, :, 2], axis=1) < .01,
        np.max(abs(rows[:, 4:6]), axis=1) <= np.degrees(.06),
        np.sum(rows[:, 14:17]**2, axis=1) < .02**2,
        np.sum(rows[:, 17:20]**2, axis=1) < .08**2,
        np.max(abs(rows[:, 20:32]-ref["joints"]), axis=1) <= np.pi/60,
        np.max(dx**2+dy**2, axis=1) <= .01**2,
        abs(rows[:, 3]-ref["body"][2]) <= .01,
        np.max(abs(rows[:, 4:6]-np.degrees(ref["rpy"][:2])), axis=1) <= 1.,
    ))


def _slip(rows):
    maximum = 0.
    for leg in range(4):
        loaded = rows[:, 10+leg] > 5.
        changes = np.flatnonzero(np.diff(np.r_[False, loaded, False]))
        xy = rows[:, 44+3*leg:46+3*leg]
        for start, end in changes.reshape(-1, 2):
            diff = xy[start:end]-xy[start]
            maximum = max(maximum, np.hypot(*diff.T).max())
    return 1000.*maximum


def _equal(a, b, name):
    require(np.shape(a) == np.shape(b) and np.allclose(a, b, atol=1.e-8, rtol=1.e-10),
            "independent "+name)


def _motion(z, condition, score, stand):
    """Cross-check original trajectories using complex planar displacements."""
    rows = z["rows"]
    n = condition.get("n", 350)
    k = len(rows)-1
    require((k, n) == (score["ticks"], score["release"]) and rows.shape == (k+1, 59)
            and np.array_equal(rows[:, 0], np.arange(k+1)), "independent horizon")
    ref = ({name: z["capture_"+name] for name in stand}
           if condition.get("pose") == "capture" else stand)
    ready = _stand(rows, ref)
    require(np.array_equal(ready, rows[:, 9]), "independent Stand flags")
    _equal(np.max(abs(rows[:, 4:6]), axis=0), [score["roll"], score["pitch"]], "tilt")
    xy = rows[:, 1]+1j*rows[:, 2]
    heading = np.exp(1j*np.radians(rows[:, 6]))
    turn = np.angle(heading[1:]*np.conj(heading[:-1]))
    delta = np.diff(xy)*np.conj(heading[:-1])*np.exp(-.5j*turn)
    v = 100.*np.column_stack((delta.real, delta.imag, turn))
    rules = None
    if score.get("criteria_version") == 2:
        from ..support.go2_gen2_criteria import criteria
        rules = criteria(condition)
        require(score["profile"] == rules.name, "independent profile")
    if "windows" in score:
        if "windows" in condition:
            windows = [(w["start"], w["end"]) for w in condition["windows"]
                       if w["kind"] in ("terrain", "track")]
        elif condition.get("switch"):
            windows = [(e-50, e) for e in [t for t, _ in condition["switch"]]+[n]]
        else:
            windows = [(150, 350)]
        if rules and (score.get("impact_window") or "gen2_impacts" in condition or "g2_impact_pose" in z):
            from .go2_gen2_disturbance import impact, intervals, tracking_windows
            pulse = impact(condition, z, k)
            require(intervals(score.get("impact_window")) == intervals(pulse), "independent pulse")
            if "gen2_impacts" in condition:
                from ..experiments.go2_gen2_impact import parse_plan
                events, plan = parse_plan(condition["gen2_impacts"], n+rules.tail)
                facts = dict(planned=len(events), reached=sum(e.start < k for e in events),
                             completed=sum(e.start+len(f) <= k for e, (f, _) in zip(events, plan)),
                             recovery_observed=sum(end <= k for _, end in plan))
                require(score.get("impact_delivery") == facts, "independent impact delivery")
                if score["status"] == "PASS":
                    require(facts["recovery_observed"] == len(events), "unreached impact")
            windows = tracking_windows(windows,rows[:n,56:],pulse)
        expected = [(a, b) for a, b in windows if b <= k]
        require(expected == [(w["start"], w["end"]) for w in score["windows"]],
                "missing independent tracking window")
        for (a, b), window in zip(expected, score["windows"], strict=True):
            mean = v[a:b].mean(axis=0)
            command = rows[a, 56:]
            used = command != 0.
            _equal(command, window["command"], "command")
            _equal(mean, window["mean"], "velocity")
            _equal(100*mean[used]/command[used], window["ratios"], "tracking")
            _equal(np.mean(abs(v[a:b, 2])), window["mean_abs_yaw"], "yaw")
        if k >= n:
            _equal([delta[:n].real.sum(), delta[:n].imag.sum()], score["distance_xy_m"], "travel")
            _equal(np.degrees(turn[:n].sum()), score["turn_deg"], "rotation")
    elif condition.get("suite") != "R" and condition.get("group") != "R":
        raise ValueError("missing tracking evidence")
    length = rules.tail if rules else 220
    if k != n+length:
        require(score["status"] == "FAIL" and bool(str(z["fault"])), "early success")
        return
    tail = ready[n+1:]
    hits = np.flatnonzero(tail)
    count = int(np.cumprod(tail[::-1]).sum())
    first = int(hits[0])+1 if len(hits) else None
    start = length+1-count if count else None
    require((count, first, start) == (score["final_hold"], score["first_stand"], score["stable_tick"]),
            "independent Stand timing")
    if rules:
        hits = np.flatnonzero(np.convolve(tail.astype(int), np.ones(5), "valid") == 5)
        confirmed = int(hits[0])+5 if hits.size else None
        require(confirmed == score["confirmed_tick"], "independent confirmation")
        if score["status"] == "PASS":
            require(count >= rules.hold and confirmed == start+4, "late or revoked Stand")
    elif score["status"] == "PASS":
        require(count >= 100 and first == start, "late or revoked Stand")
    _equal(1000.*abs(xy[n:]-xy[n]).max(), score["brake_peak_mm"], "brake drift")
    _equal(_slip(rows[n:]), score["brake_slip_mm"], "stance slip")
    rotation = max(abs(np.angle(heading[a+48]*np.conj(heading[a]))) for a in range(n, k-47, 48))
    _equal(np.degrees(rotation), score["brake_net_deg"], "braking rotation")


def _digest(ctx):
    require(ctx.scores and all(v["status"] in ("PASS", "FAIL") for v in ctx.scores.values()),
            "unverified original records")
    return reg.digest(dict(scores=[(i, r, v) for (i, r), v in sorted(ctx.scores.items())],
                           effects=[(i, r, v) for (i, r), v in sorted(ctx.effects.items())]))


def _rescore(root, plan, freeze, records):
    from . import go2_robust_acceptance as audit
    ctx, slots, _ = audit._load(root, plan, freeze)
    log = reg.read(reg.checked_path(root, RECORDS, records))
    index = audit.index_records(log, slots)
    require(audit._score_all(ctx, index)["status"] == "PASS", "unverified repeat scoring")
    counts = Counter()
    with np.load(root/ctx.freeze["stand"], allow_pickle=False) as z:
        stand = {name: z[name] for name in audit.REFERENCE}
    for item in ctx.plan["cases"]:
        # Manual and integration traces have separate layouts. They are
        # included in the full second process score digest above.
        if item["split"] == "G" or (item["split"] == "D" and item["group"].startswith("manual_")):
            continue
        for role in item["roles"]:
            slot = item["id"], role
            with np.load(ctx.paths[slot], allow_pickle=False) as z:
                _motion(z, item["condition"], ctx.scores[slot], stand)
            counts[item["split"]] += 1
    return dict(digest=_digest(ctx), records=records, count=len(ctx.scores), motions=dict(counts))


def independent_rescore(ctx):
    """Re-read every input in a clean interpreter. Do not pass parent results."""
    expected = _digest(ctx)
    records = reg.fingerprint(ctx.root/RECORDS)
    reg.checked_path(ctx.root, RECORDS, records)
    source, env = reg.verifier_environment()
    cmd = [sys.executable, "-B", "-m", MODULE, str(ctx.root.resolve()),
           ctx.plan_hash, ctx.freeze_hash, records]
    result = subprocess.run(cmd, cwd=source, env=env, capture_output=True, text=True, check=False)
    require(result.returncode == 0, "second scoring process failed "+result.stderr[-600:])
    proof = reg.parse(result.stdout)
    require(proof["records"] == records and proof["count"] == len(ctx.scores)
            and proof["motions"] and proof["digest"] == expected, "independent rescore mismatch")
    files = {RECORDS: records, "acceptance/plan.json": ctx.plan_hash,
             "acceptance/freeze.json": ctx.freeze_hash}
    return Evidence(True, files, proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for field in ("plan", "freeze", "records"):
        parser.add_argument(field)
    args = parser.parse_args()
    print(json.dumps(_rescore(args.root, args.plan, args.freeze, args.records), allow_nan=False))
