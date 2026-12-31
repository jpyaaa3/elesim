"""Compare trained actors under the 14 exposed xd physics inputs, never a sealed draw."""
from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_trials import rescore
from .go2_robust_compare import matched_pair
from .go2_robust_training_audit import replay
from .go2_robust_training_sensors import _check
from ..experiments.go2_robust_domain import model_key
from ..experiments.go2_robust_routes import fixed_support


PUBLIC = {
    "xd01": "72a01664a1537327b5b97541a5108b204f58eef6f5b4ea55dc3351b2da765179",
    "xd02": "357a1fbdae25701921a380b07054f920d83bc86c6c78edcc9111c6a128320a25",
    "xd03": "1107a6f371ceba034599655ed0e071d24ad32f11bfb134bd8b13a1332b57b1ad",
}


def inputs(root, batch):
    path = checked_path(root/batch, f"plans/{batch}.json", PUBLIC[batch])
    controls = read(path)
    require(len({model_key(c) for c in controls}) == 1 and all(
        c["split"] == "development" and c["suite"] == "E2" and c["robust"] == {"mode": "zero"}
        and not {"evidence", "ablate", "train_block"} & c.keys() for c in controls),
        "unexpected physical controls")
    return controls


def expand(controls, actors, *, training_support=False):
    orders = list(permutations(("off", "dr", "nominal")))
    rows = []
    for i, c in enumerate(controls):
        if training_support:
            c = fixed_support(c)
        for label in orders[i % len(orders)]:
            spec = actors["dr" if label == "off" else label]
            row = dict(c, name=c["name"]+"--"+label, command_history=True,
                       guarded_landing=True, robust=spec)
            if label == "off":
                row["ablate"] = "off"
            rows.append(row)
    return rows


def registration(folder, batch, dr, nominal, *, stage=False, training_support=False):
    root = folder.parent
    controls = inputs(root, batch)
    reports = [read(root/j/"checks/training.json") for j in (dr, nominal)]
    matched_pair(*reports)
    actors, roles = {}, {"off": "off"}
    for label, job, report in zip(("dr", "nominal"), (dr, nominal), reports, strict=True):
        roles[label] = report["role"]
        stats = report["stats"]
        name = f'{report["role"]}-v{stats["updates"]}.npz'
        sha = stats["actor"]
        path = checked_path(root/job, "results/"+name, sha)
        require(report["files"][f"{job}/results/{name}"] == sha, "unverified actor")
        target = folder/"plans"/(job+".npz")
        if stage and not target.exists():
            copyfile(path, target)
        require(fingerprint(target) == sha, "different checkpoint")
        actors[label] = dict(mode="context", path="/trial/plans/"+target.name, sha256=sha)
    return controls, expand(controls, actors, training_support=training_support), roles


def audit(folder, batch, dr, nominal, *, training_support=False):
    controls, plan, roles = registration(folder, batch, dr, nominal, training_support=training_support)
    path = folder/"plans"/(folder.name+".json")
    require(read(path) == plan, "changed physical registration")
    plan_sha = fingerprint(path)
    with np.load(folder/"src/home_gait/loaded_stand.npz", allow_pickle=False) as z:
        stand = dict(z)
    output = []
    for i, parent in enumerate(controls):
        runs, scores = {}, {}
        for case in plan[3*i:3*i+3]:
            label = case["name"].split("--")[-1]
            actor = folder/"plans"/Path(case["robust"]["path"]).name
            trial = folder/"results"/(case["name"]+".npz")
            with np.load(trial, allow_pickle=False) as z:
                raw = dict(z)
            require(str(raw["plan_hash"]) == plan_sha, "unexpected plan")
            runs[label] = raw
            info = _check(raw, dict(case, boot=True), learned=True, off=label=="off")
            error = replay(raw, case, actor, stand["feet"])
            motion = rescore(trial, parent, stand, roles[label])
            require(motion["independent"] and motion["solver_free"], "solver dependence")
            scores[label] = dict(motion=motion, sensors=info, replay=error, sha256=fingerprint(trial),
                                 passed=motion["status"] == "PASS" and not info["issues"])
        for label in ("dr", "nominal"):
            scores[label]["effect"] = contrast(runs[label], runs["off"], role="off",
                                                shared_weights=label=="dr")
        output.append(dict(condition=parent["name"], scores=scores))
    return dict(plan=plan_sha, roles=roles, rows=output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("batch", choices=PUBLIC)
    parser.add_argument("dr")
    parser.add_argument("nominal")
    parser.add_argument("--training-support", action="store_true")
    args = parser.parse_args()
    result = audit(**vars(args))
    (args.folder/"checks/domains.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    for row in result["rows"]:
        print(row["condition"], {k: v["passed"] for k,v in row["scores"].items()})
