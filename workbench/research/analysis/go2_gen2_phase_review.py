"""Independently replay one collected phase790 panel, without dispatch or promotion.

Use the analysis tree with its original gait classes. The acquisition worker
selected a brake by source, so only the landing audit receives its profile.
"""
from pathlib import Path

import numpy as np

from . import go2_gen2_landing_replay as landing
from . import go2_gen2_phase_screen as phase
from . import go2_gen2_stage_two_transport as transport
from .go2_gen2_pair import GPU
from .go2_robust_acceptance_registry import ID, checked_path, digest, fingerprint, parse, read, require
from ..experiments import go2_gen2_phase_roles as roles


def _inputs(top, name, auth, batch, *, registry=roles):
    # Only full eight-direction panels use this path. In particular the
    # single WQ impact probe must not qualify as a movement panel.
    require(isinstance(batch, str) and len(registry.BATCHES.get(batch, ())) == 8
            and ID.fullmatch(name) and auth["trial"] == name
            and auth["weights"] == registry.WEIGHTS and auth["gpu_uuid"] == GPU,
            "different registered movement panel")
    public = read(checked_path(top, f"{name}/plans/public.json", auth["public"]))
    expected = registry.expand(public, auth["parents"], batch=batch)
    job = top / ("jobs-"+name) / "optimized"
    meta = transport.verify(job)
    pin = meta["inputs"]["cases"]["."]["sha256"]
    plan = read(checked_path(top, f"{name}/plans/d2.json", pin))
    require(digest(plan) == digest(expected), "different phase790 actor panel")
    stand = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    trials = job / "work/trials"
    require(transport._batch_inputs(meta, auth, pin) == auth["screen_bundle"]
            and meta["executor"]["roles"]["sim"]["image_id"] == auth["image"]
            and meta["inputs"]["sim_source"][stand]["sha256"] == transport.STAND
            and fingerprint(transport.STAND_FILE) == transport.STAND
            and transport.NATIVE in read(trials/"engine.json").values(), "different phase790 plant")
    receipt = read(trials/"receipt.json")
    results, files = trials/"results", receipt["files"]
    require(receipt["accepted"] is True and len(set(files.values())) == len(plan)
            and set(files) == {r["name"]+".npz" for r in plan} == {p.name for p in results.glob("*.npz")},
            "missing, extra or duplicate phase790 records")
    return plan, pin, {c["name"]: c for c in public}, results, files


def _hold_prefix(z, row, ref, profile):
    # On the faulting write the actor still adjusts Stand, but neither trim
    # nor terminal damping runs. The physical trial and actor replay stay whole.
    require(row["hold_loss"], "unverified phase790 hold protection")
    data = landing.inputs(z, profile=profile)
    end = row["stop"]["ticks"]
    held = data["stages"][:-1] == "hold"
    pos = np.flatnonzero(data["write"][:, 1] == 1)
    require(np.array_equal(z["robust_phase"] == "hold", held)
            and len(pos) and pos[0] >= row["stop"]["release"]+24
            and np.array_equal(pos, np.arange(pos[0], end)), "invalid protected landing history")
    for field in ("write", "robust_targets", "rows", "trace", "stages"):
        data[field] = data[field][:-1]
    trim = landing.check(data, ref, bound308=True)
    proof = dict(trim, ticks=len(data["terminal_trace"]), sha256=row["sha256"],
                 hold_loss=dict(hold_tick=int(held.argmax()), trigger_tick=end-1,
                                loads_n=data["rows"][-1, 10:14].tolist()))
    return proof, transport.replay_trace(data, ref)


def _trial(path, pin, plan_hash, case, original, ref, profile, *, comparison=False):
    actor = case["gen2_screen"]
    if comparison:
        from ..experiments import go2_gen2_phase_controls as controls
        require(controls.check_role(case, actor) == original, "different phase790 control input")
        weight = controls.WEIGHTS[controls.ACTORS[actor]]
    else:
        weight = roles.WEIGHTS[actor]
    with np.load(path, allow_pickle=False) as z:
        require(str(z["plan_hash"]) == plan_hash and str(z["rl_checkpoint"]) == weight
                and digest(parse(str(z["case"]))) == digest(dict(case, boot=True)),
                "different phase790 trial or checkpoint")
        if comparison:
            role = "off" if actor.startswith("off") else "candidate"
            raw = phase.rescore(path, original, ref, role, v2=True)
            row = phase._measured(case, z, original, pin, ref, raw, weight)
        else:
            row = phase.measure_file(case, path, registered=original, sha256=pin, stand=ref)
        stop = row["stop"]
        tracking = transport.tracking(z, original)
        transport.replay(z, Path(case["robust"]["path"]), ref["feet"])
        if stop["fault"] == "unloaded_stand":
            brake, damping = _hold_prefix(z, row, ref, profile)
        else:
            damping = transport.replay_trace(z, ref)
            brake = landing.audit_file(path, pin, ref, profile=profile)
    require(fingerprint(path) == pin, "phase790 file changed during replay")
    return row, dict(sha256=pin, actor=actor, tracking=tracking, damping=damping, landing=brake,
                     complete=stop["complete"], fault=stop["fault"], physical_ticks=stop["ticks"])


def review(top, name, auth, profile, *, batch):
    """Bind a trusted capture and brake profile to the two actors' raw histories.

    Pass the untouched records to phase_screen.screen. Combine the two batches
    there only after the overlap panel has authorized collecting controls.
    """
    plan, plan_hash, public, results, files = _inputs(Path(top), name, auth, batch)
    with np.load(transport.STAND_FILE, allow_pickle=False) as stand:
        ref = dict(stand)
    records, replay = {}, {}
    for case in plan:
        key = case["name"]
        original = public[key.split("-", 1)[1]]
        pin = files[key+".npz"]
        path = checked_path(results, key+".npz", pin)
        records[key], replay[key] = _trial(path, pin, plan_hash, case, original, ref, profile)
    # A control panel in isolation is intentionally incomplete. Pair checking
    # and classification still apply without presenting a partial verdict.
    protected = phase.screen(records)["protected"]
    for key, proof in replay.items():
        proof["protected"] = key in protected
    return dict(name=name, batch=batch, plan_hash=plan_hash, public=auth["public"],
                profile=dict(profile), screen_bundle=auth["screen_bundle"], gpu_uuid=GPU,
                records=records, replay=replay, analysis_only=True, training=False, promote=False)
