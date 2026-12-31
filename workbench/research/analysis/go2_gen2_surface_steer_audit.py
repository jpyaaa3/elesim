"""Independently rescore one public steering arm in its own replay process."""
from pathlib import Path

import numpy as np

from .go2_gen2_screen import NATIVE, STAND, STAND_FILE, _recorded_outputs, verify, rescore
from .go2_gen2_stage_two_admission import _batch_inputs
from .go2_gen2_stage_two_transport import _measure, _reference
from .go2_gen2_surface import exposure
from .go2_gen2_surface_divergence import describe
from .go2_gen2_surface_role_audit import _receipt, _delivery
from .go2_gen2_surface_servo import verify_servo
from .go2_gen2_surface_steer_trace import isolate
from .go2_gen2_surface_transport import registered
from .go2_robust_acceptance_independent import _motion
from .go2_robust_acceptance_registry import ID, checked_path, fingerprint, parse, read, require
from ..experiments.go2_gen2_surface_steer_roles import TARGETS
from ..support.go2_gen2_surface_phase_study import REVIEW
from ..support.go2_gen2_surface_steer_study import ACTOR, GPU, panel, proof


def _run(root, trial):
    require(ID.fullmatch(trial) and not (root/trial).is_symlink(), "wrong steering trial")
    return root/("jobs-"+trial)/"optimized"


def audit(root, index, trial, paths, device, *, limited):
    run = _run(root, trial)
    work = root/trial
    experiments = Path(__file__).resolve().parents[1]/"experiments"
    require(proof(root, work, index, experiments, paths, limited=limited) == device
            and fingerprint(experiments/ACTOR) == fingerprint(work/"workbench/research/experiments"/ACTOR),
            "wrong physical or replay actor")
    cases, rows, parent = panel(root, index, paths)
    registered(cases, index)
    pin = fingerprint(work/"plans/d2.json")
    require(read(work/"plans/public.json") == cases and read(work/"plans/d2.json") == rows,
            "different steering plan")
    state = read(run.parent/"state.json")
    manifest = verify(run)
    _receipt(run, rows, manifest)
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(state["verified"]["manifest"] == fingerprint(run/"manifest.json")
            and state["verified"]["result"] == fingerprint(run/"work/trials/receipt.json")
            and state["parent_review"] == REVIEW and state["training"] is state["promote"] is False
            and state["limited"] is limited and state["analysis_only"] is True
            and state["gpu"] == device["gpu_uuid"] == GPU
            and _batch_inputs(manifest, device, pin) == device["screen_bundle"]
            and manifest["inputs"]["sim_source"][pose]["sha256"] == fingerprint(STAND_FILE) == STAND
            and NATIVE in read(run/"work/trials/engine.json").values(), "unverified steering job")
    key, labels = TARGETS[index]
    case, = (c for c in cases if c["key"] == key)
    with np.load(STAND_FILE, allow_pickle=False) as data:
        ref = dict(data)
    calibration = _reference(root, True)
    files = read(run/"work/trials/receipt.json")["files"]
    require(len(set(files.values())) == len(labels), "repeated steering record")
    results = {}
    for label, row in zip(labels, rows, strict=True):
        name = row["name"]+".npz"
        raw = checked_path(run, "work/trials/results/"+name, files[name])
        score = rescore(raw, case, ref, "candidate", v2=True)
        prior = parent["records"]["friction_load_arm"][label][case["name"]]
        require(not prior["passed"] and score["criteria_version"] == 2 and score["profile"] == "random"
                and score["solver_free"] is score["independent"] is True
                and all(score[k] == prior[k] for k in ("command_hash", "environment_hash", "initial_hash")),
                "unmatched public exposure")
        with np.load(raw, allow_pickle=False) as z:
            require(parse(str(z["case"])) == dict(row, boot=True) and str(z["plan_hash"]) == pin
                    and str(z["rl_checkpoint"]) == row["robust"]["sha256"]
                    and ("steer_window" in z) is limited, "invalid steering trace")
            _motion(z, case, score, ref)
            mechanics = _measure(z, case, label, ref, paths, calibration)
            mechanics["servo"] = verify_servo(z, pitch_feedback=False)
            transport = _delivery(mechanics, exposure(z, row))
            score.update(reached=transport["bounded"], passed=score["status"] == "PASS" and transport["bounded"])
            motion = describe(z, score, ref)
            if limited:
                replay = _recorded_outputs(z, Path(paths[label]), ref["feet"])
                np.testing.assert_allclose(replay["steer_window"], z["steer_window"], atol=1e-10, rtol=1e-10)
        results[label] = dict(score=score, transport=transport, motion=motion, name=name,
                              prior=prior["sha256"], sha256=files[name])
    return dict(parent_review=REVIEW, index=index, trial=trial, plan=pin, device=device, limited=limited,
                measured=results, public_only=True, analysis_only=True, training=False, promote=False)


def compare(root, index, control, treatment):
    """Do not call an original success on GPU1 a recovery from a GPU2 loss."""
    _, labels = TARGETS[index]
    require(control["trial"] != treatment["trial"] and control["plan"] == treatment["plan"]
            and control["device"]["screen_bundle"] != treatment["device"]["screen_bundle"],
            "different plans or identical workers")
    paired = {}
    for limited, item in enumerate((control, treatment)):
        require(item["index"] == index and item["limited"] is bool(limited)
                and item["parent_review"] == REVIEW and item["device"]["gpu_uuid"] == GPU
                and item["analysis_only"] is item["public_only"] is True
                and item["promote"] is item["training"] is False
                and set(item["measured"]) == set(labels), "unpaired steering results")
    for label in labels:
        a, b = control["measured"][label], treatment["measured"][label]
        require(a["name"] == b["name"] and a["prior"] == b["prior"]
                and all(a["score"][k] == b["score"][k] for k in
                        ("initial_hash", "command_hash", "environment_hash")), "different steering inputs")
        left, right = [checked_path(_run(root, arm["trial"]), "work/trials/results/"+row["name"], row["sha256"])
                       for arm, row in ((control, a), (treatment, b))]
        with np.load(left, allow_pickle=False) as z, np.load(right, allow_pickle=False) as y:
            evidence = isolate(z, y)
        before, after = a["score"]["passed"], b["score"]["passed"]
        paired[label] = dict(comparison=evidence, control=before, limited=after,
                             recovered=not before and after and not evidence["noop"], lost=before and not after)
    return dict(index=index, paired=paired, training=False, promote=False, public_only=True)
