"""Re-verify an existing successful generation-zero GA lane as a new teacher.

Run `python3 -m workbench.research.experiments.hug_diameter.reselect
/out/plans/tight150 0 67 /out/reselectA`. The original admitted state and
generation remain immutable. Three fresh full-population admissions and
reverse replays must pass before learning.prepare exports the selected path.
The PPO environment still has to rebuild and validate its physical reset bank.
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from ..hug_c.control import action_rates, command_bounds
from ..hug_pipeline import learning
from ..hug_pipeline.contracts import canonical, files_hashes, load_study, save, sha, verify_files
from ..hug_reverse_ga import physics, search
from ..hug_reverse_ga.prepare import digest as ga_digest
from ..hug_reverse_rl.data import require_verified


GENERATION = "run/generation-0000"


def _read(path):
    return json.loads(path.read_text())


def population(ga):
    """Repeat the original RNG calls in hug_reverse_ga.experiment.search."""
    s = ga["settings"]
    lo, hi = command_bounds(s)
    start = np.asarray(ga["cases"][0]["goal_command"])
    home = np.asarray(ga["home"])
    rng = np.random.default_rng(ga["seed"])
    genomes = search.seed_population(ga["population"], ga["knots"], start, home, lo, hi, rng)
    if ga.get("guided_ga"):
        search.seed_release_schedules(genomes, start, home, lo, hi, rng)
    commands = search.decode(genomes, start, home, lo, hi, action_rates(s)/s["action_ticks"],
                             round(20/s["dt"]))
    return genomes, commands


def _stage(manifest, key, kind):
    stage = manifest["stages"][key + "/" + kind]
    directory = Path(stage["output"])
    if stage["status"] != "complete" or stage["result"]["accepted"] is not True:
        raise ValueError("Unverified source stage " + kind)
    if "reused_from" in stage and sha(Path(stage["reused_from"])/"plan.json") != stage["origin_plan_sha256"]:
        raise ValueError("Changed source study")
    verify_files(directory, stage["artifacts"])
    return directory/"plan"


def _prefix(commands, lane, recorded):
    if len(recorded) < 2 or not np.array_equal(commands[lane, :len(recorded)], recorded):
        raise ValueError(f"Re-decoded commands differ from recorded lane {lane}")


def source(root, slot, candidate):
    study = load_study(root)
    manifest = _read(root/"manifest.json")
    if manifest["plan_sha256"] != sha(root/"plan.json") or not study["d100_physics"]:
        raise ValueError("Unexpected study")
    if slot not in range(3):
        raise ValueError("Expected a training vertex")
    case = _read(root/"selection.json")["cases"][slot]
    key = case["case_id"]
    original = _stage(manifest, key, "reverse")
    ppo = _stage(manifest, key, "ppo-plan")
    old, path = learning.load(ppo)
    ga = _read(original/"plan.json")
    if (case["split"] != "train" or old["case"] != case or old["shared_context"] != study["shared_context"]
            or old["reverse_plan"] != ga or ga["source_sha256"] != ga_digest()
            or ga["cases"] != [dict(case, start_command=case["goal_command"])]
            or ga["simulation_context"] != dict(study["shared_context"], code_sha256=ga_digest(),
                                                direction="grasp-to-home")
            or ga["population"] != study["budgets"]["population"] or ga["seed"] != study["seed"]):
        raise ValueError("Changed reverse teacher or case")
    verify_files(original, old["source_files"])
    curr = _read(original/"run/curriculum.json")
    reports = _read(original/GENERATION/"report.json")["candidates"]
    winner = curr["candidate"]
    if (curr["generation"] != 0 or curr["lane"] != winner or len(reports) != ga["population"]
            or type(candidate) is not int or not 0 <= candidate < len(reports)
            or any(row["candidate"] != i for i, row in enumerate(reports))):
        raise ValueError("Expected a generation-zero candidate")
    require_verified(_read(original/"run/completion.json"), curr, reports[winner],
                     [_read(original/f"run/verification-{i}/report.json")["candidates"] for i in (1, 2, 3)])
    target = reports[candidate]
    if target["success"] is not True or target["rejected"] is not False or target["reasons"]:
        raise ValueError("Selected lane did not pass the original reverse search")
    genomes, commands = population(ga)
    with np.load(original/GENERATION/"candidates.npz", allow_pickle=False) as raw:
        if not np.array_equal(raw["genomes"], genomes):
            raise ValueError("Generation-zero population changed")
    _prefix(commands, winner, path["command"])
    n = round(target["duration_s"]/ga["settings"]["dt"])+1
    with np.load(original/GENERATION/"states.npz", allow_pickle=False) as raw:
        _prefix(commands, candidate, raw["command"][:n, candidate])
    origin = dict(source_plan=str(original), study_sha256=canonical(study), case_sha256=canonical(case),
                  previous_candidate=winner, previous_path_sha256=old["reference_path_sha256"],
                  generation=0, candidate=candidate, peak_xy_m=target["peak_xy_m"],
                  population=ga["population"], seed=ga["seed"], generation_redecoded=True)
    return study, case, original, ga, commands[candidate], origin


def _verify(env, command, run):
    repeated = np.repeat(command[None], env.num_envs, axis=0)
    checks = []
    for i in (1, 2, 3):
        directory = run/f"verification-{i}"
        if not physics.admit(env, directory/"admission"):
            raise RuntimeError(f"Fresh admission {i} failed")
        state = env.scene.scene.get_state()
        reports = physics.evaluate(env, repeated, directory, state, physics.sample(env))
        passed = len(reports) == env.num_envs and all(
            r["success"] and not r["rejected"] and not r["reasons"] for r in reports)
        checks.append(passed)
        print("Reverse verification", i, passed, flush=True)
    return checks


def run(root, slot, candidate, output):
    from ..hug_c.experiment import check_versions
    from ..hug_c.environment import HugEnv
    check_versions()
    study, case, original, ga, command, origin = source(root, slot, candidate)
    output.mkdir(parents=True, exist_ok=False)
    save(output/"source.json", origin)
    target = output/"plan"
    folder = target/"run"
    folder.mkdir(parents=True)
    for name in ("plan.json", "mapper-kernel.js", "run/provenance.json"):
        shutil.copy2(original/name, target/name)
    for name in ("run/admission", GENERATION):
        shutil.copytree(original/name, target/name)
    env = HugEnv(ga, ga["cases"][0], output/"assets", n_envs=ga["population"],
                 backend=study["backend"], auto_reset=False)
    checks = _verify(env, command, folder)
    status = "reverse_path_verified" if all(checks) else "verification_failed"
    result = dict(status=status, replays=checks, generation_reused=True, candidate=candidate)
    save(folder/"completion.json", result)
    if not all(checks):
        raise RuntimeError("Re-selected reverse path failed independent replay")
    save(folder/"curriculum.json", dict(result, generation=0, lane=candidate,
         states="generation-0000/states.npz", reset="Full admitted Genesis reverse snapshots",
         forward_success=False, lift_success=False, reset_pool_validated=False))
    plan = learning.prepare(study, case, target, output/"ppo")
    save(output/"reselection.json", dict(origin, **result, artifacts=files_hashes(output),
                                         reference_path_sha256=plan["reference_path_sha256"]))
    load(output, study, case)
    print(json.dumps(dict(origin, reference_path_sha256=plan["reference_path_sha256"])), flush=True)


def load(output, study, case):
    """Read a verified alternative through the ordinary PPO teacher contract."""
    output = Path(output)
    report = _read(output/"reselection.json")
    if (report["study_sha256"] != canonical(study) or report["case_sha256"] != canonical(case)
            or report["status"] != "reverse_path_verified" or report["replays"] != [True]*3):
        raise ValueError("Wrong or unverified alternative teacher")
    verify_files(output, report["artifacts"])
    plan, path = learning.load(output/"ppo")
    verify_files(output/"plan", plan["source_files"])
    curr = _read(output/"plan/run/curriculum.json")
    if (plan["case"] != case or plan["shared_context"] != study["shared_context"]
            or plan["reference_path_sha256"] != report["reference_path_sha256"]
            or curr["candidate"] != report["candidate"] or curr["replays"] != [True]*3
            or len(plan["pool_ticks"]) != 32):
        raise ValueError("Alternative path differs from verified evidence")
    return plan, path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("slot", type=int, choices=(0, 1, 2))
    parser.add_argument("candidate", type=int)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
