"""Phase ablations on the public WQ friction boundary and matched control."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_registry import PHASES, checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_phase_intervention import verify_effect
from .go2_robust_training_audit import replay
from .go2_robust_training_sensors import _actor, _schedule
from .go2_robust_acceptance_arm import _CLAWS, _HINGES
from .go2_robust_domain import domain_checks


PLAN = "935aaedb9f91c60d777764a480293ce3be833327cc5481a69a19ec5fb4b88e0e"
REPORT = "8a445a670262759cd8cdbeac66042f672efe959c82c91c4e7be5a2b91876c348"
CONDITIONS = ("domain-6-WQ-control", "domain-6-WQ-active")
ACTORS = {"dr": "xc01.npz", "nominal": "xc02.npz"}


def actors(job):
    if job == "xp17":
        return {"dr": "xb01.npz", "nominal": "xb02.npz"}
    return ACTORS


def registration(job):
    if job == "xp17":
        return ("xv02", "c77b48d7373888e4ef0070b3a366ecca643a6ac33e6aa6e89e965f0db9d1975b",
                "d6e14382843b829e249f61d38db12b7702241dec6f9c90b57a670156bbc209be",
                ("domain-2-SE-control", "domain-2-SE-active"))
    if job == "xp02":
        return "xe02", PLAN, REPORT, CONDITIONS
    if job == "xp03":
        return ("xf03", "ca1dbf6c4a06f223a98d83e0c1a7b7ad293a6444908258e4b23fdc629c8fc380",
                "6c94103ffc6f8985fb1f800a77430cb9b2172574506ed36728610846716fc649", ("domain-3-WE-active",))
    raise ValueError("unregistered development intervention")


def plan(root, job="xp02"):
    batch, plan_hash, _, conditions = registration(job)
    source = root/batch
    parents = {p["name"]: p for p in read(checked_path(source, f"plans/{batch}.json", plan_hash))}
    cases = []
    for i, condition in enumerate(conditions):
        for j in range(len(PHASES)):
            labels = list(actors(job))
            if (i+j) % 2:
                labels.reverse()
            for label in labels:
                name = condition+"--"+label
                parent = parents[name]
                spec = parent["robust"]
                require(parent["split"] == "development" and "ablate" not in parent
                        and spec["path"] == "/trial/plans/"+actors(job)[label]
                        and spec["mode"] == "context", "wrong public parent")
                checked_path(source, "plans/"+actors(job)[label], spec["sha256"])
                phase = PHASES[(i+j+int(label == "nominal")) % len(PHASES)]
                cases.append(dict(parent, name=name+"--"+phase, ablate=phase))
    return cases


def sensors(raw, parent):
    """Verify shared inference inputs. Replay and rescore check the external mask."""
    _schedule(parent)
    physical, issues = domain_checks(raw, parent)
    rows = raw["rows"]
    k = len(rows)-1
    names = raw["arm_joint_names"].tolist()
    columns = [i for i, name in enumerate(names) if "claw" not in name]
    require(len(names) == 14 and tuple(names[i] for i in columns) == _HINGES
            and set(names)-set(_HINGES) == _CLAWS and raw["arm0"].shape == (14,)
            and raw["arm_log"].shape == (k, 3, 14) and np.isfinite(raw["arm_log"]).all(),
            "incorrect arm history")
    actor = _actor(raw, parent, rows, columns)
    force = np.where(rows[:k, 56:59].any(axis=1), "walk", "decel")
    phases = np.where(raw["write"][:, 1], raw["stages"][:k], force)
    require(np.array_equal(phases, raw["robust_phase"]), "wrong actuator phase")
    if str(raw["fault"]):
        issues.append((k, str(raw["fault"])))
    return dict(physical=physical, issues=issues, actor_samples=actor["actor_samples"])


def audit(folder):
    root = folder.parent
    batch, plan_hash, report_hash, _ = registration(folder.name)
    source = root/batch
    expected = plan(root, folder.name)
    path = folder/"plans"/(folder.name+".json")
    require(read(path) == expected, "incorrect boundary ablation roster")
    plan_sha = fingerprint(path)
    report = read(checked_path(source, "checks/domains.json", report_hash))
    require(report["plan"] == plan_hash, "different reference plan")
    scores = {r["condition"]: r["scores"] for r in report["rows"]}
    parents = {p["name"]: p for p in read(source/f"plans/{batch}.json")}
    ref = "src/home_gait/loaded_stand.npz"
    with np.load(checked_path(folder, ref, fingerprint(source/ref)), allow_pickle=False) as z:
        stand = dict(z)
    results = []
    for case in expected:
        name = case["name"]
        condition, label, phase = name.split("--")
        parent = parents[condition+"--"+label]
        original = scores[condition][label]
        base = checked_path(source, "results/"+parent["name"]+".npz", original["sha256"])
        actor = checked_path(folder, "plans/"+actors(folder.name)[label], case["robust"]["sha256"])
        variant = folder/"results"/(name+".npz")
        with np.load(variant, allow_pickle=False) as z, np.load(base, allow_pickle=False) as old:
            raw = dict(z)
            require(json.loads(str(raw["case"])) == dict(case, boot=True)
                    and str(raw["plan_hash"]) == plan_sha, "unregistered ablation")
            info = sensors(raw, parent)
            error = replay(raw, case, actor, stand["feet"])
            effect = verify_effect(dict(old), raw, phase, case["n"])
        score = rescore(variant, parent, stand, phase)
        require(score["independent"] and score["solver_free"], "solver dependence")
        for field in ("command_hash", "environment_hash", "initial_hash"):
            require(score[field] == original["motion"][field], "unmatched "+field)
        results.append(dict(name=name, sha256=fingerprint(variant), role=report["roles"][label],
                            phase=phase, effect=effect, score=score, sensors=info, replay=error,
                            passed=score["status"] == "PASS" and not info["issues"],
                            original=original["motion"]["status"], original_passed=original["passed"],
                            original_hold=original["motion"].get("final_hold")))
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows = audit(folder)
    (folder/"checks/phase.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    for r in rows:
        print(r["name"], r["effect"]["first_write"], r["original_hold"],
              r["score"].get("final_hold"), r["passed"], r["score"]["reason"], r["sensors"]["issues"])
