"""Two-actor phase790 practice diagnostics, never a stage or policy verdict.

The two draw seeds identify physical inputs. Both actors must see each one.
Run the eight overlap inputs first. Only their complete physical evidence
can justify collecting the eight different, non-overlap inputs.
"""
from pathlib import Path

import numpy as np

from . import go2_gen2_phase_motion as arm
from .go2_gen2_brake_comparison import _protection
from .go2_gen2_brake_screen import verdict
from .go2_gen2_functional_stop import STAND, STAND_FILE, analyze
from .go2_robust_acceptance_registry import SHA256, digest, fingerprint, require
from .go2_robust_acceptance_trials import check_condition, rescore
from ..experiments.go2_gen2_phase_roles import BATCHES, ROWS, WEIGHTS, check_role
from ..experiments.go2_gen2_surface_roles import _digest
from ..support.go2_gen2_criteria import RANDOM


def _exposure(motion):
    """Count signed four-axis motion on measured post-step clocks."""
    exposure = motion["exposure"]
    crossing = exposure["measured_crossing"]
    clock, ramp = motion["brake_clock"], motion["active_ramp"]
    dispatch = clock and clock["dispatch"]
    observed = bool(crossing["before_ticks"] and crossing["after_ticks"]
                    and dispatch is not None and ramp and ramp["all_following"])
    together = bool(exposure["outward"]["all_following"] and exposure["returning"]["all_following"])
    reached = all(motion["axes"][str(i)]["reached"] for i in range(4))
    require(motion["simultaneous"] is together and motion["reached"] is reached
            and motion["braking_overlap"] is bool(ramp and ramp["all_following"])
            and crossing["continuous"] is bool(crossing["before_ticks"] and crossing["after_ticks"]),
            "inconsistent phase790 motion")
    return dict(four_axis=together and reached, during_brake=observed,
                crossing_after_ticks=crossing["after_ticks"], dispatch=dispatch,
                ramp_ticks=ramp["all_following"] if ramp else 0)


def _hold_loss(z, stop):
    """Require a contiguous, loaded position hold until the final pre-write sample."""
    if stop["fault"] != "unloaded_stand":
        return False
    end = stop["ticks"]
    hold = np.flatnonzero(z["stages"][:-1] == "hold")
    force = z["rows"][hold, 10:14]
    return bool(len(hold) >= 2 and hold[0] >= stop["release"]+24 and z["stages"][-1] == "zero"
                and np.array_equal(hold, np.arange(hold[0], end))
                and (z["write"][hold, 1] == 1).all() and (z["source"][hold, 0] == 2).all()
                and (force[:-1] > 5.).all() and force[-1].min() <= 5. and (force >= 0.).all()
                and np.array_equal(z["robust_feedback"][hold, 12:16], force)
                and np.array_equal(z["robust_targets"][-1, 26:38], z["stand"].reshape(12))
                and np.allclose(z["robust_targets"][-1, 38:], z["write"][-1, 7:], atol=2.e-8, rtol=0))


def measure(case, z, *, registered, sha256, stand=None, raw=None):
    """Use an authenticated trial and the original unexpanded phase790 input.

    The optional walking audit must be the v2 candidate rescore of this file.
    Without it the measurement is diagnostic only and cannot release controls.
    """
    actor = case.get("gen2_screen")
    require(isinstance(sha256, str) and SHA256.fullmatch(sha256) and check_role(case, actor) == registered,
            "different phase790 source")
    return _measured(case, z, registered, sha256, stand, raw, WEIGHTS[actor])


def _measured(case, z, registered, sha256, stand, raw, weight):
    """Apply identical motion and stopping checks after the caller binds the actor."""
    actor = case["gen2_screen"]
    motion = arm.analyze(case, z, registered=registered)
    stop = analyze(case, z, stand)
    require(motion["observed_ticks"] == stop["ticks"] and motion["complete"] == stop["complete"]
            and motion["fault"] == stop["fault"] and motion["release"] == stop["release"]
            and stop["profile"] == RANDOM.name, "different phase790 clocks")
    row = dict(actor=actor, weight=weight, seed=case["seed"], name=case["name"],
               public_sha256=_digest(registered), sha256=sha256, motion=motion, stop=stop,
               walking=None, hold_loss=_hold_loss(z, stop), analysis_only=True, promote=False, training=False)
    if raw is not None:
        require((raw["command_hash"], raw["environment_hash"]) ==
                check_condition(registered, case, tail=RANDOM.tail)
                and SHA256.fullmatch(raw["initial_hash"]), "unpaired walking audit")
        result = verdict(raw, stop, True)
        row["walking"] = dict(result, initial=raw["initial_hash"], violations=raw["violations"],
                              windows=raw["windows"], command_hash=raw["command_hash"],
                              environment_hash=raw["environment_hash"],
                              tracking_error=raw["tracking_error"])
    row["evidence_sha256"] = digest(row)
    return row


def measure_file(case, path, *, registered, sha256, stand=None):
    """Verify the raw file before and after the independent score passes."""
    path = Path(path)
    require(not path.is_symlink() and path.name == case["name"]+".npz"
            and fingerprint(path) == sha256, "changed phase790 result")
    if stand is None:
        require(fingerprint(STAND_FILE) == STAND, "changed Stand")
        with np.load(STAND_FILE, allow_pickle=False) as z:
            stand = dict(z)
    raw = rescore(path, registered, stand, "candidate", v2=True)
    with np.load(path, allow_pickle=False) as z:
        row = measure(case, z, registered=registered, sha256=sha256, stand=stand, raw=raw)
    require(fingerprint(path) == sha256, "phase790 file changed during analysis")
    return row


def _classify(row, overlap):
    motion, stop, walk = row["motion"], row["stop"], row["walking"]
    evidence = _exposure(motion)
    writer = stop["final_writer"]
    if stop["ticks"] and (not writer or writer["owner"] != 2 or writer["non_single"]["ticks"]
                          or writer["tick"] != stop["ticks"]-1):
        state = "unverified_writer"
    elif not stop["complete"]:
        protected = _protection(stop, {}) or row["hold_loss"]
        state = "protected" if protected else "unverified_interruption"
    elif not walk:
        state = "unverified_walking"
    elif (not motion["motion_verified"] or not evidence["four_axis"]
          or evidence["during_brake"] != overlap):
        state = "unverified_exposure"
    else:
        state = "delivered"
    return dict(evidence, state=state, fault=stop["fault"], tilt=stop["tilt"],
                exposure_verified=state == "delivered",
                stable=bool(walk and walk["stable"]), functional=stop["functional"]["ok"],
                precise=stop["strict"]["ok"], success=bool(state == "delivered" and walk["success"]))


def screen(records):
    """Summarize {expanded name: measure_file(...)} for the first or both panels.

    Missing rows are held. Corrupt, duplicate or unpaired reports are rejected.
    A measured protection before arm motion still counts as a failed trial.
    """
    pairs, proofs, held, protected = {}, set(), {}, {}
    actors = {a: dict(overlap={}, control={}) for a in WEIGHTS}
    for name, row in records.items():
        require(row["evidence_sha256"] == digest({k: v for k, v in row.items() if k != "evidence_sha256"})
                and row["name"] == name and SHA256.fullmatch(row["sha256"])
                and row["sha256"] not in proofs, "changed or duplicate phase790 evidence")
        proofs.add(row["sha256"])
        actor, seed, key = row["actor"], row["seed"], row["motion"]["key"]
        source = seed, key
        overlap = source in BATCHES["overlap"]
        batch = "overlap" if overlap else "control"
        require(actor in WEIGHTS and row["weight"] == WEIGHTS[actor]
                and name == f"{actor}-train3-carry-G-{seed}-0-{key}"
                and source in ROWS and row["public_sha256"] == ROWS[source]
                and row["motion"]["overlap_planned"] is overlap
                and key not in actors[actor][batch], "substituted phase790 scene or actor")
        if row["walking"]:
            identity = (row["motion"]["scene"], *(row["walking"][k] for k in
                        ("initial", "command_hash", "environment_hash")))
            require(pairs.setdefault(source, identity) == identity, "unpaired phase790 actors")
        detail = _classify(row, overlap)
        actors[actor][batch][key] = detail
        if detail["state"] == "protected":
            protected[name] = detail["fault"]
        elif detail["state"] != "delivered":
            held[name] = detail["state"]
    controls = any(a["control"] for a in actors.values())
    batches = ("overlap", "control") if controls else ("overlap",)
    rejected = bool(protected)
    missing = []
    for actor, summary in actors.items():
        for batch in batches:
            missing.extend([actor, batch, k] for _, k in BATCHES[batch] if k not in summary[batch])
        rows = [r for batch in batches for r in summary[batch].values()]
        fields = ("stable", "functional", "precise", "success", "four_axis", "during_brake", "exposure_verified")
        summary["counts"] = {field: sum(r[field] for r in rows) for field in fields}
        delivered = [r for r in rows if r["state"] == "delivered"]
        rejected |= (any(not r["stable"] or not r["functional"] for r in delivered)
                     or sum(not r["success"] for r in delivered) > 1)
    status = "HOLD" if missing or held else "FAIL" if rejected else "OBSERVED" if controls else "PENDING"
    return dict(status=status, actors=actors, collect_controls=status == "PENDING",
                missing=missing, protected=protected, held=held, checked=len(records),
                analysis_only=True, promote=False, training=False)
