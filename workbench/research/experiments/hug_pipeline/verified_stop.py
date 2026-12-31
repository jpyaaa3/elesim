"""Optional checkpoint gate. It does not replace the final replay stages."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .contracts import canonical, save, sha


class VerifiedStop(Exception):
    """Exit only the current optimizer loop with an exact, tested checkpoint."""

    def __init__(self, checkpoint, policy):
        self.checkpoint = Path(checkpoint)
        self.policy = Path(policy)
        super().__init__(str(self.checkpoint))


def eligible(schedule):
    """Only a complete nominal Home window at the final frontier can qualify."""
    window = schedule.options["window"]
    outcomes = schedule.nominal_outcomes
    return (schedule.nominal_enabled and schedule.nominal_ready and len(outcomes) == window
            and float(np.mean(outcomes)) >= schedule.options["advance_at"])


def run_trial(root, directory, plan, kind, source):
    """A failed physical trial continues PPO. Missing evidence interrupts it."""
    output = directory / kind
    jobfile = directory / f"{kind}-job.json"
    result = directory / f"{kind}-result.json"
    key = "policy" if kind == "policy" else "trajectory"
    job = dict(root=str(root), kind=kind, case=plan["case"], output=str(output),
               result=str(result), **{key: str(source)})
    save(jobfile, job)
    with (directory / f"{kind}.log").open("w") as log:
        process = subprocess.run(
            [sys.executable, "-u", "-m", "workbench.research.experiments.hug_pipeline.worker", str(jobfile)],
            stdout=log, stderr=subprocess.STDOUT)
    if not result.is_file():
        raise RuntimeError(f"Missing {kind} checkpoint result")
    report = json.loads(result.read_text())
    if (process.returncode not in (0, 1) or report.get("accepted") is not (process.returncode == 0)
            or report.get("nominal_home") is not True or report.get("repetitions") != 3
            or len(report.get("results", ())) != 3
            or report.get("case_sha256") != canonical(plan["case"])):
        raise RuntimeError(f"Incomplete {kind} checkpoint evidence in {result}")
    if not report["accepted"]:
        return False
    required = round(plan["settings"]["hold_duration_s"] / plan["settings"]["dt"])
    for i, row in enumerate(report["results"], 1):
        if (row["case_id"] != plan["case"]["case_id"] or row["scripted_prefix"] is not False
                or row["policy_execution"] is not (kind == "policy") or row["accepted"] is not True
                or row["fault"] or row["wrong_face"] or row["linear"]["budget_exceeded"]
                or not row["linear"]["at_target"] or row["final_hold_ticks"] < required
                or row["hold_contact_fraction"] < plan["settings"]["hold_contact_fraction"]
                or row["maximum_hold_slip_m"] > plan["settings"]["hold_slip_m"]
                or not (output / f"rollout-{i}.npz").is_file()):
            raise RuntimeError(f"Inconsistent {kind} checkpoint evidence in {result}")
    return True


def verify_checkpoint(learner, env, plan, checkpoint, root, output):
    """Never mutate curriculum, optimizer, or policy through a physical probe."""
    from .policy import export_policy
    if not eligible(env.schedule):
        return
    directory = output / f"verify-{env.schedule.steps}"
    if directory.exists():
        return  # rsl_rl may save the same iteration at an interval and at exit.
    directory.mkdir()
    policy = directory / "policy.npz"
    checkpoint_sha = sha(checkpoint)
    export_policy(learner.alg.get_policy(), policy, dict(
        env.metadata(), shared_context=plan["shared_context"],
        case_sha256=canonical(plan["case"]), checkpoint_sha256=checkpoint_sha))
    policy_sha = sha(policy)
    success = run_trial(root, directory, plan, "policy", policy)
    if success:
        success = run_trial(root, directory, plan, "replay", directory / "policy/rollout-1.npz")
    if sha(policy) != policy_sha or sha(checkpoint) != checkpoint_sha:
        raise RuntimeError("Checkpoint changed during independent verification")
    save(directory / "verification.json", dict(
        accepted=success, policy_sha256=policy_sha, checkpoint_sha256=checkpoint_sha,
        curriculum_steps=env.schedule.steps, training_updates_during_check=0))
    if success:
        raise VerifiedStop(checkpoint, policy)
