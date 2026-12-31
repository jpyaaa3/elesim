"""Validate a public D2 turn reversal while the gripper follows its original path."""
from pathlib import Path

import numpy as np

from . import go2_gen2_phase_review as audit
from . import go2_gen2_turn_ramp as ramp
from .go2_compound_score import velocity
from .go2_gen2_brake_comparison import compare
from .go2_gen2_brake_screen import screen, verdict
from .go2_gen2_functional_stop import analyze as measure_stop
from .go2_robust_acceptance_independent import _motion
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, parse, require
from .go2_robust_acceptance_trials import rescore
from ..experiments import go2_gen2_turn_roles as roles
from ..experiments.go2_gen2_surface_phase_path import commanded_path
from ..support.go2_gen2_criteria import RANDOM


def _response(rows, case, raw):
    """Report signed pose changes, with the first post-command sample at +10ms.

    A single yaw sample may be part of the gait oscillation. Also report when
    five consecutive samples confirm the sign. Neither delay adds a v2 gate.
    """
    (at, after), = case["switch"]
    v = velocity(rows)
    end = min(len(v), case["n"])
    yaw = v[at:end, 2] * np.sign(after[2])
    new = np.flatnonzero(yaw > 0.)
    confirmed = (np.flatnonzero((np.lib.stride_tricks.sliding_window_view(yaw, 5) > 0.).all(1))
                 if len(yaw) >= 5 else [])
    # Same held translation component and physical interval as the v2 scorer.
    axis, = np.flatnonzero(after[:2])
    lo = at-10
    along = v[lo:at+30, axis] * np.sign(after[axis])
    stopped = np.flatnonzero(along <= 0.)
    first = int(lo+stopped[0]+1) if len(stopped) else None
    require([t for t, reason in raw["violations"] if reason == "interruption"]
            == ([] if first is None else [first]), "different translation interruption")
    return dict(switch_tick=at, observed_after_ticks=len(yaw),
                first_new_sign_ms=10*(int(new[0])+1) if len(new) else None,
                confirmed_new_sign_ms=10*(int(confirmed[0])+5) if len(confirmed) else None,
                held_axis="xy"[axis], translation_ticks=len(along),
                minimum_along_mps=float(along.min()) if len(along) else None,
                first_interruption_tick=first, interrupted_ticks=len(stopped))


def _trial(path, pin, plan_hash, case, source, stand, profile, registry):
    actor = case["gen2_screen"]
    weight = registry.WEIGHTS[registry.ACTORS[actor]]
    require(registry.turn_row(case, actor) == source, "different reversal request")
    original = registry.check_role(case, actor)
    require(original == roles.source(source), "different registered gripper path")
    path_q = commanded_path(original)
    raw = rescore(path, source, stand, "off" if actor.startswith("off") else "candidate", v2=True)
    identity = [raw[k] for k in ("initial_hash", "command_hash", "environment_hash", "release")]
    with np.load(path, allow_pickle=False) as z:
        require(str(z["plan_hash"]) == plan_hash and str(z["rl_checkpoint"]) == weight
                and digest(parse(str(z["case"]))) == digest(dict(case, boot=True)),
                "different turn plan or actor")
        _motion(z, source, raw, stand)
        turn = _response(z["rows"], source, raw)
        load = audit.phase.arm._measure(case, z, source, path_q)
        exposure = audit.phase._exposure(load)
        stop = measure_stop(case, z, stand)
        tracking = audit.transport.tracking(z, source)
        audit.transport.replay(z, Path(case["robust"]["path"]), stand["feet"])
        dispatch = ramp.check(z, case, stand, profile=profile)
        overlap = "gen2_brake_sweep" in source
        require(load["observed_ticks"] == stop["ticks"] == dispatch["physical_ticks"]
                and load["release"] == stop["release"] == dispatch["release"]
                and load["fault"] == stop["fault"] == dispatch["fault"]
                and load["complete"] == stop["complete"] == dispatch["complete"]
                and dispatch["switch_tick"] == turn["switch_tick"]
                and load["overlap_planned"] is overlap and stop["profile"] == RANDOM.name,
                "different turn, arm or braking clocks")
        bounded = bool(load["motion_verified"] and exposure["four_axis"]
                       and exposure["during_brake"] == overlap
                       and dispatch["dispatch_tick"] == turn["switch_tick"])
        if stop["fault"] == "unloaded_stand":
            evidence = dict(hold_loss=audit.phase._hold_loss(z, stop), stop=stop, sha256=pin)
            brake, damping = audit._hold_prefix(z, evidence, stand, profile)
            brake.update(status="FAIL", fault=stop["fault"], complete=False,
                         physical_ticks=stop["ticks"], promote=False)
        else:
            damping = audit.transport.replay_trace(z, stand)
            brake = audit.landing.audit_file(path, pin, stand, profile=profile)
    require(fingerprint(path) == pin, "changed turn recording")
    motion = dict(identity=identity, sha256=pin, motion=raw["status"], reason=raw["reason"],
                  bounded=bounded, passed=bounded and raw["status"] == "PASS")
    row = dict(**verdict(raw, stop, bounded), public_sha256=digest(source), identity=identity,
               sha256=pin, stop=stop, replay=brake, violations=raw["violations"],
               tracking=tracking, windows=raw["windows"], damping=damping, load=load,
               exposure=exposure, dispatch=dispatch, turn=turn, actor=actor, weight=weight)
    row["evidence_sha256"] = digest(row)
    return row, motion


def review(top, name, auth, profile, *, batch, controls=False):
    """Check a complete captured panel, including all motor writes and readbacks."""
    registry = roles.controls if controls else roles
    plan, plan_hash, sources, results, files = audit._inputs(Path(top), name, auth, batch, registry=registry)
    with np.load(audit.transport.STAND_FILE, allow_pickle=False) as z:
        stand = dict(z)
    records, motions = {}, {}
    for case in plan:
        key = case["name"]
        pin = files[key+".npz"]
        path = checked_path(results, key+".npz", pin)
        source = sources[key.split("-", 1)[1]]
        records[key], motions[key] = _trial(path, pin, plan_hash, case, source, stand, profile, registry)
    return dict(name=name, batch=batch, plan_hash=plan_hash, public=auth["public"],
                profile=dict(profile), screen_bundle=auth["screen_bundle"], gpu_uuid=auth["gpu_uuid"],
                records=records, motions=motions, analysis_only=True, training=False, promote=False)


def assess(public, first, second=None, *, references=None):
    """Evaluate the overlap half, both halves, or both with matched controls."""
    require(tuple(map(roles._source, public)) == tuple(roles.ROWS), "different turn panel")
    parts = [first] if second is None else [first, second]
    groups = [(parts, roles)]
    if references is not None:
        require(second is not None and len(references) == 2, "incomplete turn comparison")
        groups.append((references, roles.controls))
    records, motions = {}, {}
    names = {(c["seed"], c["key"]): c["name"] for c in public}
    for pair, registry in groups:
        for batch, part in zip(("overlap", "control"), pair):
            expected = {actor+"-"+names[k] for k in roles.BATCHES[batch] for actor in registry.ACTORS}
            require(part["batch"] == batch and expected == part["records"].keys() == part["motions"].keys()
                    and part["screen_bundle"] == pair[0]["screen_bundle"]
                    and all(first[k] == part[k] for k in ("public", "profile", "gpu_uuid")),
                    "different turn group or controller")
            for key, row in part["records"].items():
                actor = key.split("-", 1)[0]
                require(row["actor"] == actor and row["weight"] == registry.WEIGHTS[registry.ACTORS[actor]]
                        and row["evidence_sha256"] == digest({k: v for k, v in row.items()
                                                            if k != "evidence_sha256"}),
                        "changed turn evidence")
            records.update(part["records"])
            motions.update(part["motions"])
    gate = screen(public, records, halves=len(parts), controls=references is not None)
    result = compare(public, motions, records, halves=len(parts), controls=references is not None)
    require(result["original_gate_sha256"] == digest(gate), "different turn verdict")
    if result["held"]:
        for seed in gate["seeds"].values():
            seed.pop("recovered")
            seed.pop("lost")
    return dict(result, seeds=gate["seeds"], analysis_only=True, training=False, promote=False)
