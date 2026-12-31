"""Development replay of 18 known command sequences with matched actors."""
from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_compare import matched_pair
from .go2_robust_motor import validate_output
from .go2_robust_training_audit import replay

REFERENCE = "e6f8590c5a15a1a663ebd052ce4ed3b39cc607a5b25714820cdaeb6ce9e5ac8f"


def registration(folder, *, stage=False):
    root = folder.parent
    controls = read(checked_path(root/"cr01", "plans/cr01.json", REFERENCE))
    reports = [read(root/j/"checks/training.json") for j in ("xc01", "xc02")]
    require(matched_pair(*reports) == 1216201, "wrong seed")
    actors = {}
    for label, job, report in zip(("dr", "nominal"), ("xc01", "xc02"), reports, strict=True):
        sha = report["stats"]["actor"]
        name = report["role"]+"-v2.npz"
        source = checked_path(root/job, "results/"+name, sha)
        require(report["files"][f"{job}/results/{name}"] == sha, "unverified update")
        target = folder/"plans"/(job+".npz")
        if stage and not target.exists():
            copyfile(source, target)
        require(fingerprint(target) == sha, "different actor")
        actors[label] = dict(mode="context", path="/trial/plans/"+target.name, sha256=sha)
    orders = list(permutations(("off", "dr", "nominal")))
    rows = []
    for i, c in enumerate(controls):
        require(c["command_history"] and c["mirror_slow"] and c["robust"] == {"mode":"zero"}
                and c["joint_response"]["reverse_pivot"] == "history", "unexpected control")
        for label in orders[i % 6]:
            actor = actors["dr" if label == "off" else label]
            row = dict(c, name="cr02-"+c["parent"]+"--"+label, robust=actor,
                       guarded_landing=True, impact_decay=True, split="development")
            if label == "off":
                row["ablate"] = "off"
            rows.append(row)
    return controls, rows


def sensors(raw, case):
    validate_output(raw, case)
    samples = raw["rl_sensors"]
    np.testing.assert_array_equal(samples[:, 1], np.arange(len(raw["write"])))
    np.testing.assert_array_equal(samples[:, 2:], raw["rl_arm_source"])
    np.testing.assert_array_equal(raw["rl_clock"], np.repeat(samples[:, 1:2], 4, axis=1))
    obs, rows = raw["robust_feedback"], raw["rows"][:-1]
    np.testing.assert_allclose(obs[:, 3:6], np.deg2rad(rows[:, 4:7]), atol=1.e-11)
    np.testing.assert_array_equal(obs[:, 6:], rows[:, np.r_[14:20, 10:14, 20:56]])
    if case.get("ablate") == "off":
        require(not raw["robust_targets"][:, 2:26].any(), "masked output leaked")


def audit(folder):
    controls, rows = registration(folder)
    path = folder/"plans/cr02.json"
    require(read(path) == rows, "changed plan")
    plan = fingerprint(path)
    with np.load(folder/"src/home_gait/loaded_stand.npz", allow_pickle=False) as z:
        stand = dict(z)
    output = []
    for i, parent in enumerate(controls):
        runs, scores = {}, {}
        for c in rows[i*3:i*3+3]:
            label = c["name"].split("--")[-1]
            actor = folder/"plans"/Path(c["robust"]["path"]).name
            trial = folder/"results"/(c["name"]+".npz")
            with np.load(trial, allow_pickle=False) as z:
                raw = dict(z)
            require(str(raw["plan_hash"]) == plan and json.loads(str(raw["case"])) == c
                    and str(raw["rl_checkpoint"]) == fingerprint(actor), "unmatched run")
            sensors(raw, c)
            error = replay(raw, c, actor, stand["feet"])
            motion = rescore(trial, parent, stand, label)
            require(motion["independent"] and motion["solver_free"], "solver dependence")
            runs[label] = raw
            scores[label] = dict(motion=motion, replay=error, passed=motion["status"]=="PASS",
                                 sha256=fingerprint(trial))
        for label in ("dr", "nominal"):
            scores[label]["effect"] = contrast(runs[label], runs["off"], role="off",
                                                shared_weights=label=="dr")
        output.append(dict(condition=parent["parent"], group=parent["group"], scores=scores))
    return dict(plan=plan, rows=output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = audit(args.folder)
    (args.folder/"checks/switch.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for row in result["rows"]:
        print(row["condition"], {k:v["passed"] for k,v in row["scores"].items()})
