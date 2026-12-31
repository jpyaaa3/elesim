"""Supplement the public WQ gripper pulse diagnostic with measured recovery.

Inputs are the authenticated unforced, instrumented and ordinary recordings.
The caller verifies receipts and actor replay. A partial or unmatched pair
does not establish physical recovery, even if an early log contains the pulse.
"""
import json

import numpy as np

from .go2_compound_score import commanded, solver_audit
from .go2_gen2_functional_stop import analyze
from .go2_gen2_impact_limit import _delivery
from .go2_gen2_impact_readback import verify_pair
from .go2_gen2_impact_response import independent_stop, response
from .go2_gen2_impact_timing import timing, transfers
from .go2_robust_acceptance_registry import require
from .go2_robust_acceptance_trials import audit_targets, movement
from ..experiments import go2_gen2_phase_roles as phase
from ..experiments.go2_gen2_impact import parse_plan
from ..support.go2_gen2_criteria import RANDOM


def _bind(prior, trace, normal, profile):
    original = json.loads(str(prior["case"]))
    row = original.copy()
    actor = row.pop("gen2_screen")
    name = row["name"]
    policy = row.pop("robust")
    require(actor in phase.WEIGHTS and policy.get("mode") == "gen2"
            and policy.get("sha256") == phase.WEIGHTS[actor]
            and name.startswith(actor+"-") and row.pop("boot") is True
            and not str(prior["fault"]) and "g2_impact_pose" not in prior
            and not prior["g2_applied"].size and not prior["domain_force"].size,
            "missing unforced gripper reference")
    row["name"] = name[len(actor)+1:]
    require(phase._source(row) == (226101, "WQ") and profile["stage"] == 4
            and profile["trace_substeps"] is False, "different public WQ registration")
    event, = profile["events"]
    require(event["link"] == "base" and event["region"] == "body"
            and event["impulse_ns"] == .9 and event["requested_ticks"] == 10,
            "different body pulse")
    for z, suffix, hooked in ((normal, "-plain", False), (trace, "-trace", True)):
        expected = dict(original, name=name+suffix, gen2_replay=True,
                        gen2_impacts=dict(profile, trace_substeps=hooked))
        require(json.loads(str(z["case"])) == expected, "different pulse input")
    for z in (prior, trace, normal):
        require(str(z["rl_checkpoint"]) == phase.WEIGHTS[actor]
                and all(solver_audit(z, original, z["write"])), "different controller or motor owner")
    onset = event["start"]
    require(np.array_equal(normal["arm_target"], prior["arm_target"])
            and np.array_equal(normal["arm_measured"][:onset], prior["arm_measured"][:onset])
            and np.array_equal(normal["robust_targets"], trace["robust_targets"])
            and np.array_equal(normal["robust_targets"][:onset+1], prior["robust_targets"][:onset+1]),
            "different arm trajectory or leg commands")
    return original


def _balance(rows, onset, release, deadline):
    # State at release includes the final forced step. A transient dip below
    # 15 degrees followed by a rebound cannot close the recovery window.
    tilt = abs(rows[:, 4:6]).max(axis=1)
    over = np.flatnonzero(tilt[release:deadline+1] > RANDOM.tilt)
    delay = int(over[-1])+1 if over.size else 0
    later = np.flatnonzero(tilt[deadline+1:] > RANDOM.tilt)
    return dict(tilt_return_ms=10*delay if delay <= deadline-release else None,
                exceeded_15_deg=bool((tilt[onset+1:deadline+1] > RANDOM.tilt).any()),
                first_relapse_tick=deadline+1+int(later[0]) if later.size else None)


def _support(rows, onset, deadline):
    # Include all missing-load observations, even those shorter than the
    # ten-tick monitor in analyze(). Row k+1 reflects the write at tick k.
    gap = rows[onset+1:deadline+51, 10:14].sum(axis=1) < 1.
    spans = np.flatnonzero(np.diff(np.r_[False, gap, False])).reshape(-1, 2)
    return dict(first_sample=onset+1, last_sample=deadline+50,
                loss_ticks=(onset+1+np.flatnonzero(gap)).tolist(),
                longest_loss_ms=10*int((spans[:, 1]-spans[:, 0]).max(initial=0)))


def evaluate(prior, trace, normal, stand, *, profile):
    """Score the ordinary twin once. The trace witnesses the applied impulse.

    Pass the full three recordings and the registered plain profile. Use
    the separate partial-run diagnostics if either twin stopped early.
    """
    profile = json.loads(json.dumps(profile, allow_nan=False))
    original = _bind(prior, trace, normal, profile)
    n = original["n"]
    (event,), ((forces, deadline),) = parse_plan(profile, n+RANDOM.tail)
    require(0 < event.start < n and deadline+50 <= n, "missing post-recovery command")
    report, = verify_pair(trace, normal)
    delivery = _delivery(trace, event, forces, deadline, report)
    change = response(prior, normal, delivery)
    require(change["first_delta_mps"] > 0 and delivery["surface"]["collision"] == "base",
            "unverified body response")
    rows = normal["rows"]
    require(np.array_equal(rows[:, 56:], commanded(original, len(rows)-1)), "different motion command")
    change.update(_balance(rows, event.start, delivery["release"], deadline))
    arm_window, = timing(normal, n, [delivery])["windows"]
    arm = arm_window["arm"]
    expected = next((x for x in transfers(prior["rows"][:n, 10:14])
                     if event.start <= x["first"] and x["confirmed"] < delivery["release"]
                     and not x["unloaded_ticks"]), None)
    require(expected is not None, "missing registered unforced transfer")
    arm_window["unforced_transfer"] = expected
    transfer = any(not x["unloaded_ticks"] and x["confirmed"] < delivery["release"]
                   and x["departing"] == expected["departing"] and x["arriving"] == expected["arriving"]
                   for x in arm_window["transfers"])
    following = bool(arm and arm["tracking_ok"] and min(arm["following_ticks"]) == len(forces))
    applied = audit_targets(normal, original, "candidate")
    stop = analyze(json.loads(str(trace["case"])), trace, stand)
    precise = independent_stop(normal, stand)
    require(precise["final_hold"] == stop["strict"]["tail"]
            and bool(precise["violations"]) != stop["strict"]["ok"], "inconsistent final Stand")

    # Use the same exclusion clock on the unforced reference for comparison.
    paired = {}
    for label, record in (("unforced", prior), ("forced", normal)):
        data = record["rows"]
        motion, issues = movement(data, original, data[:, 9].astype(bool),
                                  rules=RANDOM, pulse=(event.start, deadline))
        post, = [w for w in motion["windows"] if (w["start"], w["end"]) == (deadline, deadline+50)]
        paired[label] = dict(motion, post=post, issues=issues,
                             support=_support(data, event.start, deadline))
    post_rows = rows[deadline:deadline+51]
    reference = prior["rows"][deadline:deadline+51]
    position = np.linalg.norm(post_rows[:, 1:3]-reference[:, 1:3], axis=1)
    angle = np.unwrap(np.deg2rad(post_rows[:, 6])) - np.unwrap(np.deg2rad(reference[:, 6]))
    angle -= 2*np.pi*np.rint(angle[0]/(2*np.pi))
    change.update(followup_peak_offset_mm=float(position.max()*1000),
                  followup_peak_velocity_delta_mps=float(
                      np.linalg.norm(post_rows[:, 14:17]-reference[:, 14:17], axis=1).max()),
                  followup_peak_yaw_delta_deg=float(np.degrees(abs(angle).max())))
    issues = [reason for failed, reason in (
        (not transfer, "missing_load_transfer"), (not following, "missing_arm_motion"),
        (change["tilt_violation"] is not None, "tilt"), (stop["support_loss"]["ticks"], "support_loss"),
        (stop["low_body"]["ticks"], "low_body"), (not stop["functional"]["ok"], "functional_stop"),
        (not stop["strict"]["ok"], "strict_stop"), (paired["forced"]["issues"], "motion")) if failed]
    return dict(delivery=delivery, response=change, actuator=applied, stop=stop,
                issued_during_transfer=transfer, four_axes_followed=following,
                window=arm_window, tracking=paired, issues=issues, analysis_only=True,
                training=False, promote=False)
