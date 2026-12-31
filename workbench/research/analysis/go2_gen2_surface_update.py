"""Independently bind a stage-three update to delivered motion and real motor credit."""
from pathlib import Path

import numpy as np

from .go2_gen2_carry import analyze as carry
from .go2_gen2_partial_training import partial_load, prefix_clock
from .go2_gen2_screen import STAND, STAND_FILE, replay, rescore
from .go2_gen2_stage_two_transport import _reference, tracking
from .go2_gen2_stand_trim import check
from .go2_gen2_surface import exposure
from .go2_gen2_terminal import replay_trace
from .go2_gen2_train import inspect
from .go2_gen2_training_motion import calibration
from .go2_gen2_walk_support import intervention
from .go2_robust_acceptance_registry import checked_path, fingerprint, parse, read, require
from ..experiments.go2_gen2_credit_clock import contract
from ..support.go2_gen2_exploration import allocation_proof
from ..support.go2_gen2_stage_two_dispatch import GPUS, IMAGE, PATHS, verify
from ..support.go2_gen2_surface_schedule import INITIAL, UPDATES, digest, signed


def verify_clock(case, score):
    rules = contract(case)
    require(score.get("training_only") is True and score.get("criteria_version") == 2
            and score["ticks"] == case["n"]+300 and score["release"] == case["n"]
            and score["scored_tail"] == rules.tail and score["profile"] == rules.name
            and score["guard_ticks"] == 300-rules.tail and not score["fault"],
            "wrong surface training horizon")


def _verify_inputs(meta, device, source, plan):
    """Use the same sorted JSON encoding as the surface preflight and plan files."""
    gpu = device["uuid"]
    inputs = meta["inputs"]
    executor = meta["executor"]
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(meta["accepted"] is True and meta["complete"] is True
            and gpu in GPUS and GPUS[gpu] == device["device"] and executor["gpu_uuid"] == gpu
            and executor["roles"]["sim"]["image_id"] == IMAGE
            and set(inputs) == set(PATHS) | {"cases", "parent"}
            and inputs["sim_source"][pose]["sha256"] == STAND,
            "unexpected surface training inputs")
    fixed = {k: inputs[k] for k in PATHS}
    require(digest([fixed, gpu, IMAGE]) == device["digest"]
            and inputs["parent"]["."]["sha256"] == plan[0]["train_parent"]["sha256"]
            and inputs["cases"]["."]["sha256"] == fingerprint(source) == digest(plan)
            and read(source) == plan, "changed implementation or plan")


def _episode(path, case, parent, stand, reference, *, pitch_feedback=None):
    with np.load(path, allow_pickle=False) as z:
        actual = parse(str(z["case"]))
        rules = contract(actual)
        steps = len(z["write"])
        require(rules == contract(case) and actual["scene"] == case["scene"],
                "changed practice profile")
        timing = z["timing"]
        require(timing.shape == (steps, 4) and np.isfinite(timing).all()
                and not timing[:, 1].any() and parse(str(z["solver_meta"])) == {},
                "unexpected solver invocation")
        interrupted = bool(str(z["fault"])) or steps < case["n"]+case["tail"]
        if interrupted:
            result = prefix_clock(z, actual)
        else:
            result = rescore(path, case, stand, "candidate", v2=True, training_clock=True)
            verify_clock(actual, result)
            require(result["solver_free"] and result["independent"], "solver-dependent training")
        if result["fault"] == "unloaded_stand":
            # The faulting write bypasses terminal damping but still reaches the actor.
            from .go2_gen2_partial_training import replay_unloaded_trace
            result["damping"] = replay_unloaded_trace(z, stand)
        else:
            result["damping"] = replay_trace(z, stand)
        replay(z, parent, stand["feet"])
        result["trim"] = check(z, stand)
        result["tracking"] = tracking(z, actual)
        if pitch_feedback is None:
            require("pressure_pair" not in z, "missing surface feedback registration")
        else:
            from .go2_gen2_surface_servo import verify_servo
            require(type(pitch_feedback) is bool and "robust_targets" in z
                    and "pressure_pair" in z, "missing paired motor references")
            result["servo"] = verify_servo(z, pitch_feedback=pitch_feedback)
        if "gen2_surface" in actual:
            result["ground"] = exposure(z, actual)
        else:
            require("gen2_material" not in z and "gen2_reaction" not in z
                    and np.allclose(z["mu"], .8, atol=1e-6, rtol=0), "unexpected material")
        if actual.get("gen2_grip_sweep") is True:
            from .go2_gen2_arm_exposure import analyze
            from ..experiments.go2_gen2_carry import commanded_path
            require(case.get("gen2_grip_sweep") is True and
                    np.array_equal(commanded_path(case), commanded_path(actual)),
                    "different four-axis training path")
            arm = analyze(actual, z)
            require(interrupted or arm["delivered"], "missing four-axis motion")
        elif "gen2_carry" in actual:
            require("gen2_grip_sweep" not in case, "missing four-axis training assembly")
            measure = partial_load if interrupted else carry
            arm = measure(z, actual, reference)
            require(arm["prefix_verified"] if interrupted else arm["bounded"],
                    "unverified held load")
        else:
            arm = intervention(z, actual, reference)
            require(arm["readback_confirmed"], "unverified static arm")
        result.update(arm=arm, training_only=True, promote=False, interrupted=interrupted,
                      delivered=not interrupted and result.get("ground", {}).get("reached", True))
        return result


def ledger(plan, actual, files, update):
    """Account for protected stops, short reserves and distinct physical inputs."""
    step = UPDATES[update]
    require(len(plan) == 2*(step.pairs+4)
            and all(c["train_parent"]["updates"] == INITIAL+update and contract(c) for c in plan),
            "wrong registered update")
    proof = allocation_proof(plan, actual, files, 2*step.pairs, step.budget)
    names = {r["name"]+suffix for r in actual for suffix in (".npz", ".credit.npz")}
    names.add(f"{plan[0]['branch']}-v{INITIAL+update+1}.npz")
    require(set(files) == names, "wrong training receipt membership")
    proof.update(physical_scenes=len({c["scene"] for c in plan[:2*step.pairs]}),
                 primary_pairs=step.pairs)
    return proof


def audit_pair(root, seed, update, cases, parents, tasks, device, *, pitch_feedback=None):
    """Verify both branches even when only one requires extra reserve ticks."""
    root = Path(root)
    plans = signed(cases, seed, update, parents)
    require(set(tasks) == set(plans) and len(set(tasks.values())) == 2
            and all(t and t != ".." and Path(t).name == t for t in tasks.values()), "wrong update tasks")
    gpu = device["uuid"]
    require(fingerprint(STAND_FILE) == STAND, "changed Stand")
    with np.load(STAND_FILE, allow_pickle=False) as z:
        stand = dict(z)
    records = {}
    for branch, plan in plans.items():
        trial = tasks[branch]
        job = root/("jobs-"+trial)/"optimized"
        source = root/trial/"plans/d2.json"
        meta = verify(job)
        _verify_inputs(meta, device, source, plan)
        gradient, = inspect(job, source, expected_gpu=gpu)
        work = job/"work/trials"
        receipt = read(work/"receipt.json")
        require(receipt["accepted"] is True, "rejected surface training receipt")
        files = receipt["files"]
        entry, = read(work/"results"/(branch+".json"))
        executed = entry["trajectories"]
        account = ledger(plan, executed, files, update)
        version = INITIAL+update+1
        out = files[f"{branch}-v{version}.npz"]
        require(gradient["steps"] == account["executed_ticks"] and gradient["sha256"] == out
                and gradient["effective"] > 0, "missing motor effect or checkpoint")
        ref = _reference(root, True) if "gen2_carry" in plan[0] else calibration(root, False)
        episodes = {}
        for c, row in zip(plan, executed):
            name = row["name"]
            raw = checked_path(work/"results", name+".npz", row["sha256"])
            score = _episode(raw, c, parents[branch], stand, ref, pitch_feedback=pitch_feedback)
            require(score["ticks"] == row["steps"] and score["fault"] == row["fault"]
                    and (score["status"] == "TRUNCATED") == row["budget_cut"], "wrong termination")
            episodes[name] = score
        records[branch] = dict(account=account, gradient=gradient, episodes=episodes,
                               parent=fingerprint(parents[branch]), output=out, plan=fingerprint(source))
    return dict(training_only=True, promote=False, update=update, seed=seed, branches=records)
