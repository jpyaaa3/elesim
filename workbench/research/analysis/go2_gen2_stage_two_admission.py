"""Audit one frozen stage-two A/B prefix, never the public screen as fresh evidence.

Run with ROOT APPROVAL APPROVAL_SHA256 [TRIAL ...]. APPROVAL binds the ROOT
registration.json, GPU, six actors and preceding 16-scene screen. Supply all
completed trials, in the registered order. Exit 3 stops on observed failure,
2 on absent/inconsistent evidence. A partial 0 authorizes only the next batch.
Separate retention and promotion evidence must accompany the completed pair.
"""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import sys

import numpy as np

from .go2_gen2_credit import realized, stats
from .go2_gen2_panels import COMMANDS, STRATA, Measurement, Panel, motion, paired_motion
from .go2_gen2_public_record import ROLES
from .go2_gen2_screen import GPU, NATIVE, STAND, STAND_FILE, rescore, verify
from .go2_gen2_second_gate import inspect
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import (
    ID, SHA256, checked_path, digest, fingerprint, parse, read, require,
)
from ..support.go2_gen2_criteria import RANDOM, criteria
from ..support.go2_gen2_stage_two import SEEDS
from ..support.go2_gen2_stage_two_development import batches as development_batches, scene_id

GPU_IDS = {GPU, "GPU-a40782b2-881c-e285-2a8e-66cae9162a01"}
LABELS = ROLES | {"prev" + str(s) for s in SEEDS}
ACTORS = LABELS - {"base", *("off" + str(s) for s in SEEDS)}
SIZE = 96


@dataclass(frozen=True)
class Observation:
    case: dict
    scores: dict
    stand: dict


def _screen(root, approval, reserved):
    name = approval["screen"]
    require(ID.fullmatch(name), "screen identifier")
    screen = read(checked_path(root, name + "-decision.json", approval["screen_sha256"]))
    require(screen["weights"] == approval["weights"] and screen["promote"] is False,
            "unrelated screen")
    if "screen_bundle" in approval:
        require(approval["eligible"] is True and approval["promote"] is False
                and name.endswith("arm") and SHA256.fullmatch(approval["screen_bundle"])
                and set(screen["inputs"]) == {name[:-3]+s for s in ("tip", "hug", "arm")},
                "not a complete physical screen")
        for suffix in ("lowh", "rail", "arm"):
            trial = name[:-3]+suffix
            decision = read(checked_path(root, trial+"-decision.json", approval["decisions"][trial]))
            field = {"lowh":"ready_for_original", "rail":"ready_for_screen", "arm":"eligible_for_A"}[suffix]
            require(decision["weights"] == approval["weights"] and decision[field] is True
                    and decision["stop"] is False, "regression no longer qualifies")
    history = read(checked_path(root, "registration.json",
                                approval["registration_sha256"]))["history"]["screen"]
    groups = {}
    for trial, pin in screen["inputs"].items():
        require(ID.fullmatch(trial), "screen trial")
        data = read(checked_path(root, f"jobs-{trial}/transport.json", pin))
        plans = root / trial / "plans"
        require(data["public_only"] is True and data["promote"] is False
                and data["trial"] == trial and data["weights"] == approval["weights"]
                and data["plan"] == fingerprint(plans / "d2.json"), "screen provenance")
        if "screen_bundle" in approval:
            meta = read(root / ("jobs-"+trial) / "optimized/manifest.json")
            require(_batch_inputs(meta, approval, data["plan"]) == approval["screen_bundle"],
                    "different screened physical inputs")
        public = plans / "public.json"
        cases = read(public)
        require(history.get(fingerprint(public)) == sorted({scene_id(c) for c in cases}),
                "screen omitted from registered history")
        for c in cases:
            key = c["name"]
            require(key not in groups and scene_id(c) not in reserved, "duplicate screening scene")
            groups[key] = c["key"], {r: rows[key] for r, rows in data["records"][c["stratum"]].items()}
    result = inspect(groups)
    require(result["eligible_for_A"] and all(screen[k] == v for k, v in result.items()),
            "not eligible for stage two A")


def _registration(root, approval):
    require(approval["criteria_version"] == 2 and approval["stage"] == 2
            and approval["gpu_uuid"] in GPU_IDS, "stage or physical GPU")
    if "retention_sha256" in approval:
        require(SHA256.fullmatch(approval["retention_sha256"]), "retention registration")
    actors = approval["weights"]
    require(set(actors) == ACTORS and all(SHA256.fullmatch(x) for x in actors.values())
            and len(set(actors.values())) == len(ACTORS), "missing or reused actors")
    meta = read(checked_path(root, "registration.json", approval["registration_sha256"]))
    require(meta["stage"] == meta["criteria_version"] == 2
            and set(meta["splits"]) == {"A", "B"}
            and set(meta["history"]) == {"train", "screen", "regression"},
            "missing exposure ledger")
    history = set()
    for sources in meta["history"].values():
        require(sources, "empty history category")
        for source, scenes in sources.items():
            require(SHA256.fullmatch(source) and scenes and all(SHA256.fullmatch(h) for h in scenes),
                    "invalid exposed source")
            history.update(scenes)
    require(sorted(history) == meta["exposed"], "incomplete exposure ledger")
    seen = set(meta["exposed"])
    batches = {}
    for split in "AB":
        count = Counter()
        names = set()
        groups = [b for b in development_batches(meta["attempt"]) if b.split == split]
        require([b.name for b in groups] == list(meta["splits"][split])
                and meta["seeds"][split] == groups[0].seed, "batch or seed assignment")
        merged = []
        for batch in groups:
            name = batch.name
            pin = meta["splits"][split][name]
            cases = read(checked_path(root, f"{name}/plans/public.json", pin))
            require(tuple(c["key"] for c in cases) == COMMANDS, "incomplete directional coverage")
            for case in cases:
                key, scene = case["name"], case["scene"]
                require(ID.fullmatch(key) and key not in names and scene not in seen
                        and scene == scene_id(case), "exposed or changed scene")
                require(case["split"] == split and case["stratum"] == batch.stratum
                        and criteria(case) == RANDOM and case["tail"] == RANDOM.tail
                        and not {"train_block", "gen2_screen", "ablate", "robust"} & case.keys()
                        and bool(case.get("gen2_carry")) == (batch.stratum != "arm_switch")
                        and bool(case.get("dynamic")) == (batch.stratum != "load")
                        and bool(case.get("switch")) == (batch.stratum == "arm_switch"),
                        "wrong split or profile")
                names.add(key)
                seen.add(scene)
                count[case["stratum"], case["key"]] += 1
            batches[name] = cases
            merged.extend(cases)
        require(merged == read(checked_path(root, split+".json", meta["panel_sha256"][split])),
                "inconsistent panel index")
        require(count == Counter({(s, d): 4 for s in STRATA[2] for d in COMMANDS}),
                "stage-two allocation")
    return batches


def _batch_inputs(meta, approval, plan):
    require(meta["accepted"] is True and meta["complete"] is True, "unfinished batch")
    executor, inputs = meta["executor"], meta["inputs"]
    require(executor["gpu_uuid"] == approval["gpu_uuid"], "GPU changed")
    for name, pin in dict(approval["weights"], cases=plan).items():
        require(inputs[name]["."]["sha256"] == pin, "input changed " + name)
    # Only scene schedules vary across batches. Controller and simulation code,
    # image, model, config, actors and accelerator must be byte-identical.
    physical = {k: v for k, v in inputs.items() if k != "cases"}
    require({"research", "model", "sim_source", "sim_yaml", "engine"} <= physical.keys(),
            "missing physical source pins")
    return digest([physical, executor["gpu_uuid"], executor["roles"]["sim"]["image_id"]])


def _delivery(case, row):
    evidence = row["transport"]
    require(type(evidence["bounded"]) is bool and row["reached"] is evidence["bounded"],
            "different exposure verdict")
    if not row["reached"]:
        return
    if case["stratum"] == "arm_switch":
        require(evidence["delivery"]["reached"] and evidence["torque"]["readback"]
                and evidence["rates"]["complete"], "missing arm delivery")
        if "gen2_restart" in case:
            require(evidence["restart"]["restarted_on_time"], "missing restart")
    else:
        expected = case["gen2_carry"]["expected"]
        require(evidence["mode"] == expected["mode"] and evidence["mode"] in ("G", "H")
                and abs(evidence["load_kg"] - expected["payload"]["mass_kg"]) < 1.e-7
                and evidence["plant_sha256"] == expected["model_sha256"]
                and evidence["geometry"]["bounded"] and evidence["arm"]["readback_confirmed"],
                "missing payload delivery")
        if case["stratum"] == "load_arm":
            aim = case["gen2_carry"]["certificate"]["rail"]["span_mm"]
            require(evidence["rates"]["complete"] and 0 <= evidence["rail_error_mm"] <= 1
                    and abs(evidence["span_mm"] - aim) <= 2, "unverified rail travel")


def _evidence(path, case, plan, pin, role, row, ref):
    label = "D2" if role == "base" else "off" if role.startswith("off") else "candidate"
    fresh = rescore(path, case, ref, label, v2=True)
    require(digest(fresh) == digest({k: row[k] for k in fresh}), "inconsistent motion score")
    require(row["profile"] == RANDOM.name and row["criteria_version"] == 2
            and row["independent"] and row["solver_free"], "incorrect controller or criteria")
    _delivery(case, row)
    require(row["passed"] is (row["status"] == "PASS" and row["reached"]), "pass mismatch")
    with np.load(path, allow_pickle=False) as raw:
        require(str(raw["plan_hash"]) == pin and parse(str(raw["case"])) == dict(plan, boot=True),
                "unregistered trajectory")
        rows = raw["rows"]
        require(row["unloaded_ms"] == int((rows[1:, 10:14].sum(axis=1) < 1.).sum()) * 10,
                "load-loss mismatch")
        if role != "base":
            require(str(raw["rl_checkpoint"]) == plan["robust"]["sha256"], "checkpoint")
            if row["execution"] == "finished":
                dispatch = raw["gen2_dispatch"] if case.get("gen2_restart") else None
                authority = realized(rows, raw["robust_targets"], case["n"], dispatch=dispatch)
                require(authority == row["authority"], "motor authority mismatch")
                if label == "off":
                    require(not any(x["active"] for x in authority.values()), "active OFF")
        return tuple(rows[case["n"]+1:, 9].astype(bool).tolist())


def _load(root, name, cases, approval, ref):
    trial = root / ("jobs-" + name)
    job = trial / "optimized"
    work = job / "work/trials"
    plan = root / name / "plans/d2.json"
    pin = fingerprint(plan)
    bundle = _batch_inputs(verify(job), approval, pin)
    require(NATIVE in read(work / "engine.json").values(), "unexpected native physics")
    report = read(trial / "transport.json")
    split = cases[0]["split"]
    require(report["trial"] == name and report["split"] == split and report["plan"] == pin
            and report["weights"] == approval["weights"] and report["analysis_only"] is True
            and report["public_only"] is False and report["promote"] is False,
            "public or unregistered transport")
    files = read(work / "receipt.json")["files"]
    records = report["records"]
    require(set(records) == {c["stratum"] for c in cases}, "stratum mismatch")
    for label, groups in records.items():
        names = {c["name"] for c in cases if c["stratum"] == label}
        require(set(groups) == LABELS and all(set(g) == names for g in groups.values()),
                "unpaired roles")
    entries = read(plan)
    index = {p["name"]: p for p in entries}
    expected = {tag + "-" + c["name"] for tag in LABELS for c in cases}
    require(len(entries) == len(index) and set(index) == expected
            and set(files) == {n+".npz" for n in expected}, "plan or receipt coverage")
    observations = []
    for case in cases:
        key = case["name"]
        group = {r: data[key] for r, data in records[case["stratum"]].items()}
        stand, paths = {}, {}
        for tag, row in group.items():
            ident = tag+"-"+key
            spec = index[ident]
            original = dict(case, name=ident, gen2_screen=tag, gen2_stage_two=True)
            if tag != "base":
                parent = "dr"+tag[3:] if tag.startswith("off") else tag
                original["robust"] = dict(mode="gen2", path=spec["robust"]["path"],
                                          sha256=approval["weights"][parent])
                if tag.startswith("off"):
                    original["ablate"] = "off"
            require(spec == original and files[ident+".npz"] == row["sha256"], "different plan")
            path = paths[tag] = checked_path(work, "results/"+ident+".npz", row["sha256"])
            stand[tag] = _evidence(path, case, spec, pin, tag, row, ref)
        for attr in ("initial_hash", "environment_hash", "command_hash"):
            require(len({x[attr] for x in group.values()}) == 1, "unpaired " + attr)
        for seed in map(str, SEEDS):
            tag = "dr"+seed
            with np.load(paths[tag]) as a, np.load(paths["off"+seed]) as b, np.load(paths["base"]) as d:
                require(contrast(a, b, role="off") == group[tag]["effect"], "unverified motor effect")
                require(all(np.array_equal(b[k], d[k]) for k in ("rows", "write")), "OFF/base drift")
        observations.append(Observation(case, group, stand))
    return bundle, observations


def summarize(split, observations, bundle):
    """Decide at any batch boundary, without treating an unrun case as a success."""
    n = len(observations)
    require(split in ("A", "B") and n <= SIZE, "wrong development split")
    allocation = Counter((o.case["stratum"], o.case["key"]) for o in observations)
    require(len({o.case["scene"] for o in observations}) == n
            and all(o.case["split"] == split and set(o.scores) == LABELS for o in observations)
            and all(s in STRATA[2] and d in COMMANDS and k <= 4 for (s, d), k in allocation.items()),
            "incomplete pairs or repeated scenes")
    panels = []
    results = {}
    for seed in SEEDS:
        tag = "dr" + str(seed)
        roles = ["base", "off"+str(seed), "prev"+str(seed), "nom"+str(seed)]
        measurements = []
        unsafe, lost, failed = [], [], []
        by_direction, by_stratum = Counter(), Counter()
        responded = 0
        groups = {r: {} for r in [tag, *roles]}
        for o in observations:
            c, x = o.case, o.scores[tag]
            key = c["scene"]
            for role in groups:
                groups[role][key] = o.scores[role]
            valid = (x["execution"] == "finished" and not x["fault"]
                     and x["ticks"] == c["n"] + RANDOM.tail)
            peak = max(x["roll"], x["pitch"])
            exposure = x["independent"] and x["solver_free"] and x["reached"]
            safe = (valid and exposure and RANDOM.safe(o.stand[tag], peak)
                    and all(reason in ("tracking", "yaw_leak") for _, reason in x["violations"]))
            if not safe:
                unsafe.append(c["name"])
            prior = any(o.scores[r]["passed"] for r in roles[:3])
            if not x["passed"]:
                failed.append(dict(name=c["name"], tick=x["first_violation"],
                                   reason=x["reason"] or "missing exposure"))
                by_direction[c["key"]] += 1
                by_stratum[c["stratum"]] += 1
                if prior:
                    lost.append(c["name"])
            effect = x["effect"]
            responded += int(effect["applied"] and effect["next_tick"])
            measurements.append(Measurement(key, c["key"], c["stratum"], x["sha256"],
                                            valid, exposure, peak, 0, int(not safe), o.stand[tag],
                                            x["passed"], prior, RANDOM.name))
        # During a partial panel, a low success fraction is inconclusive until
        # even passing every remaining scene cannot reach the threshold.
        if unsafe or lost:
            action = "rollback"
        elif max(by_direction.values(), default=0) > 1 or 10*(SIZE-len(failed)) < 9*SIZE:
            action = "half_step"
        elif len(failed) > 3 or max(by_stratum.values(), default=0) > 1 or (n == SIZE and not responded):
            action = "hold"
        else:
            action = "motion_pass" if n == SIZE else "continue"
        reject = action in ("rollback", "half_step", "hold")
        panel = Panel(seed, split, digest([bundle, tag]), tuple(measurements))
        if n == SIZE and not reject:
            motion(2, panel)
        panels.append(panel)
        results[str(seed)] = dict(passed=n-len(failed), failed=failed, unsafe=unsafe, lost=lost,
                                  failed_by_direction=by_direction, failed_by_stratum=by_stratum,
                                  responded=responded, reject=reject, action=action,
                                  comparisons={r: stats(groups[tag], groups[r]) for r in roles})
    return dict(executed=n, missing=SIZE-n, seeds=results,
                stop=any(x["reject"] for x in results.values())), panels


def audit(root, approval_path, approval_sha256, trials):
    """A trial prefix is always measured against both pre-registered splits."""
    approval = read(checked_path(approval_path.parent, approval_path.name, approval_sha256))
    cases = _registration(root, approval)
    _screen(root, approval, {c["scene"] for rows in cases.values() for c in rows})
    require(list(trials) == list(cases)[:len(trials)], "out-of-order, repeated or unknown trial")
    require(fingerprint(STAND_FILE) == STAND, "different Stand calibration")
    with np.load(STAND_FILE, allow_pickle=False) as z:
        ref = dict(z)
    groups = {"A": [], "B": []}
    raw = set()
    bundle = approval.get("screen_bundle")
    pins = {}
    splits = {}
    for trial in trials:
        split = cases[trial][0]["split"]
        require(not any(v["stop"] for v in splits.values()), "continued after rejection")
        if split == "B":
            require("A" in splits and not splits["A"]["missing"], "B opened before A")
        identity, rows = _load(root, trial, cases[trial], approval, ref)
        if bundle is None:
            bundle = identity
        require(bundle == identity, "different simulation or controller")
        pins[trial] = fingerprint(root / ("jobs-" + trial) / "transport.json")
        for o in rows:
            for x in o.scores.values():
                require(x["sha256"] not in raw, "reused physics")
                raw.add(x["sha256"])
        groups[split].extend(rows)
        splits[split], _ = summarize(split, groups[split], bundle)
    panels = []
    for split, rows in groups.items():
        splits[split], pair = summarize(split, rows, bundle)
        panels.extend(pair)
    stop = any(s["stop"] for s in splits.values())
    complete = not stop and all(v["missing"] == 0 for v in splits.values())
    if complete:
        paired_motion(2, panels, SEEDS)
    todo = list(cases)[len(trials):]
    return dict(stage=2, criteria_version=2, approval_sha256=approval_sha256,
                registration_sha256=approval["registration_sha256"], gpu_uuid=approval["gpu_uuid"],
                weights=approval["weights"], inputs=pins, bundle=bundle, splits=splits,
                stop=stop, eligible_for_B=not stop and not splits["A"]["missing"],
                next_trial=todo[0] if todo and not stop else None, unexecuted=todo,
                paired_motion=complete, retention_sha256=approval.get("retention_sha256"),
                retention_required=True, promote=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("approval", type=Path)
    parser.add_argument("approval_sha256")
    parser.add_argument("trials", nargs="*")
    args = parser.parse_args()
    try:
        report = audit(args.root, args.approval, args.approval_sha256, args.trials)
        print(json.dumps(report, allow_nan=False))
        return 3 if report["stop"] else 0
    except (KeyError, ValueError, OSError, TypeError, IndexError, AssertionError) as exc:
        print(f"Incomplete stage-two evidence: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
