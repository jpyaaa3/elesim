"""Reconstruct public 1 kg carriage trials from actual simulator output."""
from pathlib import Path

import numpy as np

from . import go2_gen2_phase_review as audit
from .go2_gen2_brake_comparison import compare
from .go2_gen2_brake_screen import screen, verdict
from .go2_gen2_carry import analyze as measure_load
from .go2_gen2_functional_stop import analyze as measure_stop
from .go2_gen2_surface import exposure
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, parse, require
from .go2_robust_acceptance_trials import rescore
from ..experiments import go2_gen2_wrap_roles as roles


def _trial(path, pin, plan_hash, case, source, stand, profile, calibration, registry):
    actor = case["gen2_screen"]
    require(registry.check_role(case, actor) == source, "different wrapped load input")
    tag = actor if registry is roles else registry.ACTORS[actor]
    raw = rescore(path, source, stand, "off" if actor.startswith("off") else "candidate", v2=True)
    identity = [raw[k] for k in ("initial_hash", "command_hash", "environment_hash", "release")]
    with np.load(path, allow_pickle=False) as z:
        require(str(z["plan_hash"]) == plan_hash and str(z["rl_checkpoint"]) == registry.WEIGHTS[tag]
                and digest(parse(str(z["case"]))) == digest(dict(case, boot=True)),
                "different wrapped load trial")
        ground = exposure(z, case)
        load = measure_load(z, source, calibration)
        bounded = bool(load["bounded"] and ground["reached"] and ground["complete"])
        stop = measure_stop(case, z, stand)
        tracking = audit.transport.tracking(z, source)
        audit.transport.replay(z, Path(case["robust"]["path"]), stand["feet"])
        if stop["fault"] == "unloaded_stand":
            evidence = dict(hold_loss=audit.phase._hold_loss(z, stop), stop=stop, sha256=pin)
            brake, damping = audit._hold_prefix(z, evidence, stand, profile)
            brake.update(status="FAIL", fault=stop["fault"], complete=False,
                         physical_ticks=stop["ticks"], promote=False)
        else:
            damping = audit.transport.replay_trace(z, stand)
            brake = audit.landing.audit_file(path, pin, stand, profile=profile)
    require(fingerprint(path) == pin, "changed wrapped load file")
    motion = dict(identity=identity, sha256=pin, motion=raw["status"], reason=raw["reason"],
                  bounded=bounded, passed=bounded and raw["status"] == "PASS")
    row = dict(**verdict(raw, stop, bounded), public_sha256=digest(source), identity=identity,
               sha256=pin, stop=stop, replay=brake, violations=raw["violations"],
               tracking=tracking, damping=damping, load=load, ground=ground)
    return row, motion


def review(top, name, auth, profile, *, batch, controls=False):
    top = Path(top)
    registry = roles
    if controls:
        from ..experiments import go2_gen2_wrap_controls as registry
    plan, plan_hash, sources, results, files = audit._inputs(top, name, auth, batch, registry=registry)
    calibration = audit.transport._reference(top, True)
    with np.load(audit.transport.STAND_FILE, allow_pickle=False) as z:
        stand = dict(z)
    records, motions = {}, {}
    for case in plan:
        key = case["name"]
        pin = files[key+".npz"]
        path = checked_path(results, key+".npz", pin)
        source = sources[key.split("-", 1)[1]]
        records[key], motions[key] = _trial(path, pin, plan_hash, case, source, stand, profile,
                                           calibration, registry)
    return dict(name=name, batch=batch, plan_hash=plan_hash, public=auth["public"],
                profile=dict(profile), screen_bundle=auth["screen_bundle"], gpu_uuid=auth["gpu_uuid"],
                records=records, motions=motions, analysis_only=True, training=False, promote=False)


def assess(public, first, second=None, *, references=None):
    """Keep uncertain exposures on hold even if the movement itself looks successful."""
    require(tuple(map(roles._source, public)) == tuple(roles.ROWS), "different wrap panel")
    parts = [first] if second is None else [first, second]
    groups = [(parts, roles.WEIGHTS)]
    if references is not None:
        from ..experiments.go2_gen2_wrap_controls import ACTORS
        require(second is not None and len(references) == 2, "incomplete wrapped load comparison")
        groups.append((references, ACTORS))
    records, motions = {}, {}
    for pair, actors in groups:
        # The reference worker also mounts v9. Verify each bundle across
        # halves and match the physical identities across all six roles.
        for batch, part in zip(("base", "novel"), pair):
            expected = {actor+"-"+name for name in roles.BATCHES[batch] for actor in actors}
            require(part["batch"] == batch and expected == part["records"].keys() == part["motions"].keys()
                    and part["screen_bundle"] == pair[0]["screen_bundle"]
                    and all(first[k] == part[k] for k in ("public", "profile", "gpu_uuid")),
                    "different wrap half or controller")
            records.update(part["records"])
            motions.update(part["motions"])
    gate = screen(public, records, halves=len(parts), controls=references is not None)
    result = compare(public, motions, records, halves=len(parts), controls=references is not None)
    require(result["original_gate_sha256"] == digest(gate), "different wrap verdict")
    if result["held"]:
        for seed in gate["seeds"].values():
            seed.pop("recovered")
            seed.pop("lost")
    return dict(result, seeds=gate["seeds"], analysis_only=True, training=False, promote=False)
