"""Stage-five single-impact diagnostics. No training, selection or promotion."""
import json

import numpy as np

from ..experiments.go2_gen2_impact import parse_plan
from ..support.go2_gen2_criteria import RANDOM, criteria
from .go2_compound_score import commanded
from .go2_gen2_impact_readback import verify_pair
from .go2_gen2_impact_response import independent_stop, response
from .go2_gen2_impact_timing import anchors, dry_overlap, timing
from .go2_robust_acceptance_trials import movement


def _reference(reference):
    case = json.loads(str(reference["case"]))
    actor = case.get("robust") or {}
    if (case.get("path") != "D2" or case.get("split") == "train"
            or any(k.startswith(("train_", "credit_")) for k in case)
            or "training_limit" in case or actor.get("sigma") or "noise" in actor
            or case.get("push") or case.get("events") or "gen2_impacts" in case
            or case.get("gen2_probe", {}).get("pulse_tick") is not None
            or any(np.size(reference[k]) for k in ("domain_force", "g2_applied") if k in reference)
            or "g2_impact_pose" in reference or str(reference["fault"])
            or len(reference["write"]) != case["n"] + case["tail"]):
        raise ValueError("expected unforced evaluation reference")
    return case


def plan(reference, event, *, center=200):
    """Use a provisional Impact to pick poses before sampling the contact point."""
    n = _reference(reference)["n"]
    forces = event.forces(5)
    width = len(forces)
    at = anchors(reference, n, center=center, width=width, stage=5)
    overlap = dry_overlap(reference, n, at, width=width, stage=5)
    return dict(requested_ticks=event.requested_ticks, effective_ticks=width,
                target_peak_n=float(np.linalg.norm(forces, axis=1).max()),
                onsets=at, overlap=overlap, promote=False, training=False)


def _delivery(trace, event, forces, deadline, report):
    """Check instantaneous limits too. Opposite substep errors can integrate to zero."""
    width = len(forces)
    release = event.start + width
    if (report["start"] != event.start or report["release"] != release
            or report["recovery_end"] != deadline or deadline != release + 50):
        raise ValueError("wrong effective impact or recovery interval")
    # Read 0 records injection, reads 1..4 are the four physical substeps.
    # Only the latter contribute to the time integral.
    reads = np.asarray(trace["g2_applied"], dtype=float)[:, :, :3]
    target_peak = float(np.linalg.norm(forces, axis=1).max())
    injection_peak = float(np.linalg.norm(reads[:, 0], axis=1).max())
    measured_peak = float(np.linalg.norm(reads[:, 1:], axis=2).max())
    if max(target_peak, injection_peak, measured_peak) > 40.:
        raise ValueError("impact peak exceeds 40 N")
    applied = reads[:, 1:].sum(axis=(0, 1)) * .0025
    target = forces.sum(axis=0) * .01
    if (not np.isclose(np.linalg.norm(target), event.impulse_ns, atol=1e-10, rtol=0.)
            or np.linalg.norm(applied - target) > .01 * event.impulse_ns
            or not np.allclose(applied, report["applied"][:3], atol=1e-10, rtol=0.)):
        raise ValueError("wrong integrated impulse")
    return dict(report, requested_ticks=event.requested_ticks, effective_ticks=width,
                target_peak_n=target_peak, injection_peak_n=injection_peak,
                measured_peak_n=measured_peak, target_impulse_ns=event.impulse_ns,
                measured_impulse_ns=float(np.linalg.norm(applied)))


def evaluate(reference, trace, normal, stand, *, profile):
    """Bind the preregistered plain profile and both replays to a single recovery clock."""
    base = _reference(reference)
    case = json.loads(str(normal["case"]))
    n = base["n"]
    # The registered dataclass may use tuples while trial JSON stores arrays.
    if (not isinstance(profile, dict) or profile.get("stage") != 5
            or case.get("gen2_impacts") != json.loads(json.dumps(profile, allow_nan=False))
            or profile.get("trace_substeps") is not False or criteria(case) != RANDOM
            or base["tail"] != RANDOM.tail):
        raise ValueError("expected registered stage-five evaluation")
    (event,), ((forces, deadline),) = parse_plan(profile, n + RANDOM.tail)
    report, = verify_pair(trace, normal)
    delivery = _delivery(trace, event, forces, deadline, report)
    change = response(reference, normal, delivery)
    stop = independent_stop(normal, stand)
    overlap = timing(normal, n, [delivery])
    rows = normal["rows"]
    if not np.array_equal(rows[:, 56:], commanded(case, len(rows)-1)):
        raise ValueError("changed evaluation command")
    # Row 'release' already contains the result of the last forced step.
    # A brief crossing below the limit before a rebound is not a recovery.
    release = delivery["release"]
    tilt = np.abs(rows[release:deadline+1, 4:6]).max(axis=1)
    outside = np.flatnonzero(tilt > RANDOM.tilt)
    delay = int(outside[-1])+1 if len(outside) else 0
    change["tilt_return_ms"] = delay*10 if delay <= deadline-release else None
    change["tilt_relapse_after_deadline"] = bool((np.abs(rows[deadline+1:, 4:6]) > RANDOM.tilt).any())
    windows = None
    if "windows" in case:
        windows = [(w["start"], w["end"]) for w in case["windows"]
                   if w["kind"] in ("terrain", "track")]
    tracking, issues = movement(rows, case, rows[:, 9].astype(bool), windows,
                                rules=RANDOM, pulse=(event.start, deadline))
    return dict(delivery=delivery, response=change, stop=stop, timing=overlap,
                tracking=tracking, tracking_issues=issues, promote=False, training=False)
