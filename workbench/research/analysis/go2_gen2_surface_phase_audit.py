"""Independent motor, exposure and matched-state tests for public v9 masks."""
from pathlib import Path

import numpy as np

from .go2_gen2_screen import NATIVE, STAND_FILE, STAND, verify, rescore
from .go2_gen2_stage_two_admission import _batch_inputs
from .go2_gen2_stage_two_transport import _measure, _reference
from .go2_gen2_surface import exposure
from .go2_gen2_surface_divergence import describe, isolate
from .go2_gen2_surface_role_audit import _receipt, _delivery
from .go2_gen2_surface_transport import registered
from .go2_robust_acceptance_independent import _motion
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, parse, read, require
from ..experiments.go2_gen2_surface_phase_roles import TARGETS, MASKS
from ..support.go2_gen2_surface_phase_study import REVIEW, prior, parent, proof


def _against_original(z, original, actual, stage, condition, score, ref, paths, calibration):
    label, mask = stage["gen2_screen"], stage["ablate"]
    require(parse(str(z["case"])) == dict(stage, boot=True)
            and str(z["rl_checkpoint"]) == stage["robust"]["sha256"]
            and score["criteria_version"] == 2 and score["profile"] == "random"
            and score["solver_free"] is score["independent"] is True
            and all(score[k] == actual[k] for k in ("initial_hash", "command_hash", "environment_hash"))
            and not actual["passed"], "unmatched ablation inputs")
    _motion(z, condition, score, ref)
    ground = exposure(z, stage)
    transport = _delivery(_measure(z, condition, label, ref, paths, calibration), ground)
    score.update(reached=transport["bounded"], passed=score["status"] == "PASS" and transport["bounded"])
    motion = describe(z, score, ref)
    experiment = isolate(original, z, mask)
    return dict(score=score, transport=transport, motion=motion, comparison=experiment,
                original=actual["sha256"], corrected=score["passed"])


def audit(source, index, trial, paths, device):
    require(isinstance(trial, str) and trial.isalnum() and not (source/trial).is_symlink(),
            "unsafe phase worker name")
    work = source/trial
    experiment = Path(__file__).resolve().parents[1]/"experiments"
    require(proof(source, work, index, experiment, paths) == device, "different activation")
    cases, plan, previous = prior(source, index, paths)
    registered(cases, index)
    require(read(work/"plans/public.json") == cases and read(work/"plans/d2.json") == plan,
            "different phase plans")
    pin = fingerprint(work/"plans/d2.json")
    job = source/("jobs-"+trial)
    run = job/"optimized"
    manifest = verify(run)
    _receipt(run, plan, manifest)
    state = read(job/"state.json")
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(state["verified"]["manifest"] == fingerprint(run/"manifest.json")
            and state["verified"]["result"] == fingerprint(run/"work/trials/receipt.json")
            and state["parent_review"] == REVIEW and state["training"] is state["promote"] is False
            and _batch_inputs(manifest, device, pin) == device["screen_bundle"]
            and manifest["inputs"]["sim_source"][pose]["sha256"] == fingerprint(STAND_FILE) == STAND
            and NATIVE in read(run/"work/trials/engine.json").values(), "unverified phase job")
    key, labels = TARGETS[index]
    case, = (c for c in cases if c["key"] == key)
    with np.load(STAND_FILE, allow_pickle=False) as data:
        ref = dict(data)
    calibration = _reference(source, True)
    folder = source/("jobs-"+parent(index))/"optimized/work/trials/results"
    files = read(run/"work/trials/receipt.json")["files"]
    require(len(set(files.values())) == len(labels)*len(MASKS), "repeated phase record")
    results = {label: {} for label in labels}
    for entry in plan:
        label, mask = entry["gen2_screen"], entry["ablate"]
        actual = previous["records"]["friction_load_arm"][label][case["name"]]
        base = checked_path(folder, label+"-"+case["name"]+".npz", actual["sha256"])
        name = entry["name"]+".npz"
        raw = checked_path(run, "work/trials/results/"+name, files[name])
        score = rescore(raw, case, ref, mask, v2=True)
        with np.load(raw, allow_pickle=False) as z, np.load(base, allow_pickle=False) as unmasked:
            require(str(z["plan_hash"]) == pin and str(unmasked["plan_hash"]) == previous["plan"],
                    "changed parent or ablation plan")
            result = _against_original(z, unmasked, actual, entry, case, score, ref, paths, calibration)
        results[label][mask] = dict(result, sha256=files[name])
    require(all(list(v) == list(MASKS) for v in results.values()), "missing or unordered masks")
    return dict(parent_review=REVIEW, index=index, trial=trial, plan=pin, device=device, measured=results,
                public_only=True, analysis_only=True, training=False, promote=False)
