"""Verify matched gripper controls and retain per-seed practical losses."""
from pathlib import Path

import numpy as np

from . import go2_gen2_phase_review as audit
from . import go2_gen2_phase_screen as phase
from .go2_gen2_brake_screen import screen, COMMANDS
from .go2_robust_acceptance_registry import checked_path, digest, require
from ..experiments import go2_gen2_phase_controls as controls


def review(top, name, auth, profile, *, batch):
    """Recompute the registered control batch, including actual leg writes."""
    plan, pin, sources, results, files = audit._inputs(
        Path(top), name, auth, batch, registry=controls)
    with np.load(audit.transport.STAND_FILE, allow_pickle=False) as stand:
        ref = dict(stand)
    records, replay = {}, {}
    for case in plan:
        key = case["name"]
        source = sources[key.split("-", 1)[1]]
        proof = files[key+".npz"]
        path = checked_path(results, key+".npz", proof)
        records[key], replay[key] = audit._trial(
            path, proof, pin, case, source, ref, profile, comparison=True)
    return dict(name=name, batch=batch, plan_hash=pin, public=auth["public"],
                profile=dict(profile), screen_bundle=auth["screen_bundle"], gpu_uuid=audit.GPU,
                records=records, replay=replay, analysis_only=True, training=False, promote=False)


def compare(public, candidates, references):
    """Consume two independently verified panels per group, with a shared physical plant.

    The same input seed supplies four overlapping and four non-overlapping
    commands. Match by full registered input before aggregating either set.
    """
    actors = {**controls.phase.WEIGHTS,
              **{k: controls.WEIGHTS[v] for k, v in controls.ACTORS.items()}}
    require(tuple(map(controls.phase._source, public)) == tuple(controls.ROWS)
            and set(candidates).isdisjoint(references)
            and phase.screen(candidates)["status"] == "OBSERVED",
            "unverified or overlapping gripper panels")
    rows, held, protected = {}, {}, {}
    sources = {c["name"]: c for c in public}
    for name, r in {**candidates, **references}.items():
        label, _, key = name.partition("-")
        require(key in sources and label in actors and (name in candidates) == (label in phase.WEIGHTS)
                and r["evidence_sha256"] == digest({k: v for k, v in r.items() if k != "evidence_sha256"})
                and r["actor"] == label and r["weight"] == actors[label]
                and r["name"] == name and r["walking"], "changed control identity or evidence")
        c = sources[key]
        planned = (c["seed"], c["key"]) in controls.BATCHES["overlap"]
        # The worker pins sorted JSON with spaces. The shared brake screen
        # independently hashes compact JSON. Verify the former before conversion.
        require(r["public_sha256"] == controls.ROWS[c["seed"], c["key"]] and r["seed"] == c["seed"]
                and r["motion"]["scene"] == c["scene"] and r["motion"]["key"] == c["key"]
                and r["motion"]["overlap_planned"] is planned
                and r["stop"]["release"] == c["n"], "different control recipe")
        evidence = phase._classify(r, planned)
        if evidence["state"] == "protected":
            protected[name] = evidence["fault"]
        elif evidence["state"] != "delivered":
            held[name] = evidence["state"]
        walk = r["walking"]
        identity = [walk[k] for k in ("initial", "command_hash", "environment_hash")]
        rows[name] = dict(sha256=r["sha256"], public_sha256=digest(c), identity=identity+[c["n"]],
                          stable=evidence["stable"], stopped=evidence["functional"],
                          success=evidence["success"], precise=evidence["precise"])
    ordered = [sources[key] for overlap in (True, False) for command in COMMANDS
               for key, c in sources.items() if c["key"] == command and ("gen2_brake_sweep" in c) == overlap]
    gate = screen(ordered, rows, halves=2, controls=True)
    if held:
        gate.update(practical_pass=False, next_step="verify_exposure")
        for seed in gate["seeds"].values():
            seed.pop("recovered")
            seed.pop("lost")
    return dict(gate=gate, held=held, protected=protected, analysis_only=True,
                training=False, promote=False)
