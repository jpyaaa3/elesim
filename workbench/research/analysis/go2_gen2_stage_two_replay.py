"""Replay the exposed stage-zero and stage-one motions on a frozen candidate.

Run ROOT TRIAL APPROVAL APPROVAL_SHA256 RETENTION RETENTION_SHA256. Each run
checks the preceding prefix, writes jobs-TRIAL/transport.json, and prints the
combined decision. Exit 3 on a lost success, 2 on missing or invalid evidence.
The old A/B labels identify prior inputs only. No replay is a fresh exposure.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

from .go2_gen2_credit import compare, stats
from .go2_gen2_public_record import frozen
from .go2_gen2_screen import NATIVE, STAND, STAND_FILE, replay, rescore, verify
from .go2_gen2_stage_two_admission import LABELS, _batch_inputs, _registration, _screen
from .go2_gen2_stage_two_retention import plan
from .go2_gen2_stage_two_transport import tracking
from .go2_gen2_stand_trim import check
from .go2_gen2_terminal import replay_trace
from .go2_gen2_training_motion import calibration
from .go2_gen2_walk_support import intervention
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from ..support.go2_gen2_criteria import FLAT, criteria
from ..support.go2_gen2_stage_two import SEEDS, checkpoints, expand
from ..support.go2_gen2_stage_two_development import scene_id


TRIALS = tuple(f"keep2-{n:02d}" for n in range(10))
SIZE = 78
CALIBRATION = "c04473752f5cf789a01d657cb1404407477b55ecf0104c198dacb5f0dda30ef6"


@dataclass(frozen=True)
class Replay:
    root: Path
    approval: dict
    approval_sha256: str
    recipe: dict
    parents: dict

    def cases(self, trial):
        start = TRIALS.index(trial)*8
        return self.recipe["cases"][start:start+8]

    def identity(self):
        return dict(approval_sha256=self.approval_sha256,
                    retention_sha256=self.approval["retention_sha256"],
                    bundle=self.approval["screen_bundle"], weights=self.approval["weights"],
                    gpu_uuid=self.approval["gpu_uuid"], calibration_sha256=CALIBRATION,
                    stage=2, criteria_version=2, split="retention", public_only=True,
                    analysis_only=True, promote=False)


def _context(root, approval_path, approval_sha256, retention_path, retention_sha256):
    approval = read(checked_path(approval_path.parent, approval_path.name, approval_sha256))
    recipe = read(checked_path(retention_path.parent, retention_path.name, retention_sha256))
    require(approval["retention_sha256"] == retention_sha256
            and digest(recipe) == digest(plan(retention_path.parent/"prior")),
            "wrong retention recipe")
    panels = _registration(root, approval)
    reserved = {c["scene"] for cases in panels.values() for c in cases}
    _screen(root, approval, reserved)
    parents = checkpoints(root)
    weights = {k: fingerprint(Path(v)) for k, v in parents.items()}
    require(weights == approval["weights"] and recipe["parents"] == {
        "prev"+str(s): weights["prev"+str(s)] for s in SEEDS}, "different actors")
    cases = recipe["cases"]
    require(len(cases) == len({c["name"] for c in cases}) == SIZE
            and all(criteria(c) == FLAT and c["tail"] == FLAT.tail and c["gen2_ideal"]
                    and c["gen2_walk_support"] == "gravity" and c["gen2_terminal"] == "angular135"
                    and scene_id(c) not in reserved for c in cases), "invalid replay panel")
    require(fingerprint(STAND_FILE) == STAND, "different Stand reference")
    checked_path(root/"jobs-supportempty03/optimized/work/trials",
                 "results/supportempty.npz", CALIBRATION)
    return Replay(root, approval, approval_sha256, recipe, parents)


def _bind(run, trial):
    cases = run.cases(trial)
    plans = run.root/trial/"plans"
    source = plans/"d2.json"
    require(read(plans/"public.json") == cases and read(source) == expand(cases, run.parents),
            "different slice or expanded plan")
    job = run.root/("jobs-"+trial)/"optimized"
    pin = fingerprint(source)
    meta = verify(job)
    require(_batch_inputs(meta, run.approval, pin) == run.approval["screen_bundle"],
            "screened bundle changed")
    pose = "elesim_sim/robot/go2/home_gait/loaded_stand.npz"
    require(meta["inputs"]["sim_source"][pose]["sha256"] == STAND
            and NATIVE in read(job/"work/trials/engine.json").values(), "different plant")
    return job, pin


def _measure(z, case, tag, ref, parents, empty):
    # This is the unloaded arm. The payload and moving-arm scorers do not
    # cover static gravity readback or the initial quiet-stance correction.
    support = intervention(z, case, empty)
    require(support["readback_confirmed"], "missing gravity support")
    require(("rl_arm_source" in z) == (tag != "base"), "arm feedback ownership")
    result = dict(bounded=True, support=support, tracking=tracking(z, case), trim=check(z, ref))
    if not str(z["fault"]):
        result["damping"] = replay_trace(z, ref)
    if tag != "base":
        actor = "dr"+tag[3:] if tag.startswith("off") else tag
        replay(z, Path(parents[actor]), ref["feet"])
    return result


def _rows(cases, records):
    strata = {}
    for c in cases:
        strata.setdefault(c.get("stratum", c["name"].split("-")[0]), set()).add(c["name"])
    require(set(strata) == set(records), "different replay strata")
    for group, keys in strata.items():
        roles = records[group]
        require(set(roles) == LABELS and all(set(rows) == keys for rows in roles.values()),
                "incomplete replay roles")
    for case in cases:
        name = case["name"]
        index = records[case.get("stratum", name.split("-")[0])]
        scores = {tag: index[tag][name] for tag in sorted(LABELS)}
        for field in ("command_hash", "environment_hash", "initial_hash"):
            require(len({x[field] for x in scores.values()}) == 1, "unpaired "+field)
        for row in scores.values():
            trace = row["transport"]
            require(row["criteria_version"] == 2 and row["profile"] == FLAT.name
                    and row["release"] == case["n"] and row["independent"] and row["solver_free"]
                    and row["reached"] is trace["bounded"] is True
                    and trace["support"]["readback_confirmed"] is True
                    and trace["tracking"]["maximum_error"] <= 2.e-7
                    and trace["tracking"]["ticks"] == min(case["n"], row["ticks"])
                    and "trim" in trace and (row["fault"] or "damping" in trace),
                    "incomplete static evidence")
            valid = (row["execution"] == "finished" and not row["fault"]
                     and row["ticks"] == case["n"]+FLAT.tail and not row["violations"]
                     and max(row["roll"], row["pitch"]) <= FLAT.tilt
                     and (row.get("final_hold") or 0) >= FLAT.hold)
            require(row["passed"] is valid and valid == (row["status"] == "PASS"),
                    "inconsistent replay score")
        yield name, scores


def _summary(groups):
    seeds = {}
    for seed in map(str, SEEDS):
        dr = {key: group["dr"+seed] for key, group in groups.items()}
        lost = {name: dict(reason=x["reason"], tick=x["first_violation"])
                for name, x in dr.items() if not x["passed"]}
        unsafe = [k for k in lost if dr[k]["fault"] or (dr[k].get("final_hold") or 0) < FLAT.hold
                  or any(r not in ("tracking", "yaw_leak") for _, r in dr[k]["violations"])]
        roles = ("base", "prev"+seed, "off"+seed, "nom"+seed)
        comparisons = {tag: stats(dr, {k: g[tag] for k, g in groups.items()}) for tag in roles}
        # All 78 saved motions passed for both v3 actors. A new failure also
        # counts if the previous actor regresses with the new brake.
        seeds[seed] = dict(passed=len(dr)-len(lost), lost=lost, unsafe=unsafe,
                           comparisons=comparisons, reject=bool(lost))
    return dict(executed=len(groups), missing=SIZE-len(groups), seeds=seeds,
                stop=any(s["reject"] for s in seeds.values()))


def _review(run, trials):
    require(tuple(trials) == TRIALS[:len(trials)], "out-of-order replay")
    groups, inputs, unique = {}, {}, set()
    with np.load(STAND_FILE, allow_pickle=False) as data:
        ref = dict(data)
    for trial in trials:
        job, pin = _bind(run, trial)
        work = job/"work/trials"
        path = job.parent/"transport.json"
        report = read(path)
        require(all(report[k] == v for k, v in run.identity().items())
                and report["trial"] == trial and report["plan"] == pin
                and report["prior_inputs"] == inputs, "unbound replay report")
        files = read(work/"receipt.json")["files"]
        cases = run.cases(trial)
        require(len(files) == len(cases)*len(LABELS), "receipt coverage")
        index = {c["name"]: c for c in cases}
        for name, scores in _rows(cases, report["records"]):
            for tag, row in scores.items():
                filename = tag+"-"+name+".npz"
                raw = checked_path(work, "results/"+filename, row["sha256"])
                require(files[filename] == row["sha256"] and row["sha256"] not in unique,
                        "changed or reused replay")
                unique.add(row["sha256"])
                role = "D2" if tag == "base" else "off" if tag.startswith("off") else "candidate"
                fresh = rescore(raw, index[name], ref, role, v2=True)
                require(digest(fresh) == digest({k: row[k] for k in fresh}), "different v2 verdict")
            groups[name] = scores
        inputs[trial] = fingerprint(path)
        require(trial == trials[-1] or all(g["dr"+str(s)]["passed"]
                                           for g in groups.values() for s in SEEDS),
                "continued after retention failure")
    verdict = _summary(groups)
    todo = TRIALS[len(trials):]
    return dict(run.identity(), **verdict, inputs=inputs, unexecuted=list(todo),
                next_trial=todo[0] if todo and not verdict["stop"] else None,
                retained=not todo and not verdict["stop"])


def decision(root, approval_path, approval_sha256, retention_path, retention_sha256, trials):
    """Independently regrade an ordered prefix. Only a full 78/78 pair retains."""
    run = _context(root, approval_path, approval_sha256, retention_path, retention_sha256)
    return _review(run, tuple(trials))


def audit(root, trial, approval_path, approval_sha256, retention_path, retention_sha256):
    run = _context(root, approval_path, approval_sha256, retention_path, retention_sha256)
    prior = _review(run, TRIALS[:TRIALS.index(trial)])
    require(prior["next_trial"] == trial, "prior retention failure")
    job, pin = _bind(run, trial)
    empty = calibration(root, False)

    def transport(z, case, tag, ref):
        return _measure(z, case, tag, ref, run.parents, empty)

    result = compare(root, trial, run.approval["weights"], transport, previous=True)
    require(result["plan"] == pin and result["weights"] == run.approval["weights"]
            and result["trial"] == trial and result["analysis_only"] is True, "wrong replay result")
    groups = dict(_rows(run.cases(trial), result["records"]))
    for key, roles in result["records"].items():
        result["records"][key] = dict(sorted(roles.items()))
    result.update(run.identity(), prior_inputs=prior["inputs"],
                  stop=any(not g["dr"+str(s)]["passed"] for g in groups.values() for s in SEEDS))
    frozen(job.parent/"transport.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial", choices=TRIALS)
    parser.add_argument("approval", type=Path)
    parser.add_argument("approval_sha256")
    parser.add_argument("retention", type=Path)
    parser.add_argument("retention_sha256")
    args = parser.parse_args()
    pins = args.approval, args.approval_sha256, args.retention, args.retention_sha256
    try:
        audit(args.root, args.trial, *pins)
        report = decision(args.root, *pins, TRIALS[:TRIALS.index(args.trial)+1])
        print(json.dumps(report, allow_nan=False))
        return 3 if report["stop"] else 0
    except (KeyError, ValueError, OSError, TypeError, IndexError, AssertionError, BadZipFile) as exc:
        print(f"Incomplete retention evidence: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
