"""Audit a paired stage-two brake regression in a collected evidence directory.

Arguments are the root and two relative report paths. A decision.json represents
two eight-direction batches. The earlier arm may be a stopped development prefix.
A *-review.json after arm restricts the comparison to the one replayed scene.
Use --raw to require and independently rescore every matched trajectory.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

from .go2_gen2_credit import stats
from .go2_gen2_second_gate import inspect
from .go2_gen2_stage_two_admission import (
    ACTORS, COMMANDS, GPU_IDS, LABELS, RANDOM, SEEDS, STAND, STAND_FILE,
    _batch_inputs, _delivery, _evidence, scene_id,
)
from .go2_gen2_stage_two_review import _witness
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import ID, SHA256, checked_path, digest, fingerprint, read, require


@dataclass
class Arm:
    samples: dict
    plant: str
    brake: str
    gpu: str
    sources: dict
    replayed: dict


def _report(root, source):
    name = Path(source)
    require(len(name.parts) == 2 and ID.fullmatch(name.parent.name)
            and ID.fullmatch(name.name), "expected a relative study/report path")
    path = root/name
    pin = fingerprint(path)
    table = read(checked_path(root, name.as_posix(), pin))
    require(table["promote"] is False, "unexpected promotion")
    single = name.name.endswith("-review.json")
    if name.name.startswith("development-"):
        approval = read(checked_path(path.parent, "approval.json", table["approval_sha256"]))
        require(table["stop"] is True and table["stage"] == table["criteria_version"] == 2
                and table["weights"] == approval["weights"] and table["bundle"] == approval["screen_bundle"]
                and table["splits"]["A"]["executed"] == 16 and table["splits"]["B"]["executed"] == 0,
                "not the rejected stage-two prefix")
        return table, table["inputs"], {}, pin
    require(single or name.name == "decision.json", "unknown study report")
    require((table["public"] if single else table["diagnostic_only"]) is True, "wrong report scope")
    ledger = "reports.ok" if single else "review.ok"
    checks = {}
    for line in (path.parent/ledger).read_text().splitlines():
        h, item = line.split()
        require(SHA256.fullmatch(h) and item not in checks, "malformed report ledger")
        checks[item] = h
    require(checks[name.name] == pin, "different decision")
    inputs = ({name.name.removesuffix("-review.json"): table["source"]} if single else table["inputs"])
    return table, inputs, checks, pin


def _case(spec):
    case = {k: v for k, v in spec.items() if k not in ("gen2_screen", "gen2_stage_two")}
    case["name"] = spec["name"].removeprefix("base-")
    require(ID.fullmatch(case["name"]) and case["stratum"] == "load" and case["key"] in COMMANDS
            and case["scene"] == scene_id(case) and case["tail"] == RANDOM.tail
            and not {"robust", "ablate"} & case.keys(), "unexpected physical case")
    return case


def _verify_record(case, tag, spec, row, weights):
    expected = dict(case, name=tag+"-"+case["name"], gen2_screen=tag, gen2_stage_two=True)
    if tag != "base":
        actor = "dr"+tag[3:] if tag.startswith("off") else tag
        expected["robust"] = dict(mode="gen2", path=spec["robust"]["path"], sha256=weights[actor])
        if tag.startswith("off"):
            expected["ablate"] = "off"
    require(spec == expected and row["release"] == case["n"], "incorrect plan role or release")
    require(all(SHA256.fullmatch(row[k]) for k in ("initial_hash", "environment_hash", "command_hash")),
            "missing pairing hashes")
    _delivery(case, row)
    require(row["passed"] is (row["status"] == "PASS" and row["reached"])
            and type(row["ticks"]) is int and 0 < row["ticks"] <= case["n"]+RANDOM.tail,
            "inconsistent motion verdict")
    if row["passed"]:
        require(row["ticks"] == case["n"]+RANDOM.tail and RANDOM.hold <= row["final_hold"] <= RANDOM.tail
                and row["stable_tick"] == RANDOM.tail-row["final_hold"]+1
                and max(row["roll"], row["pitch"]) <= RANDOM.tilt, "invalid stable stop")
    if tag.startswith("off") and row["execution"] == "finished":
        require(set(row["authority"]) == {"walk", "decel", "landing"}
                and not any(phase["active"] for phase in row["authority"].values()), "active OFF")


def _reload(root, paths, case, specs, group, pin):
    require(fingerprint(STAND_FILE) == STAND, "changed Stand")
    with np.load(STAND_FILE, allow_pickle=False) as z:
        ref = dict(z)
    verified = {}
    for tag, path in paths.items():
        row = group[tag]
        f = checked_path(root, path, row["sha256"])
        _evidence(f, case, specs[tag+"-"+case["name"]], pin, tag, row, ref)
        verified[tag] = f
    for seed in map(str, SEEDS):
        with (np.load(verified["dr"+seed], allow_pickle=False) as dr,
              np.load(verified["off"+seed], allow_pickle=False) as off,
              np.load(verified["base"], allow_pickle=False) as base):
            require(contrast(dr, off, role="off") == group["dr"+seed]["effect"]
                    and all(np.array_equal(off[k], base[k]) for k in ("rows", "write")),
                    "different physical contrast")


def _arm(root, report, *, raw, select=None):
    decision, inputs, checks, source_pin = _report(root, report)
    single = Path(report).name.endswith("-review.json")
    return _read_arm(root, decision, inputs, checks, source_pin, single=single, raw=raw, select=select)


def _read_arm(root, decision, inputs, checks, source_pin, *, single, raw, select=None):
    """Audit a single replay or a 16-scene group from its validated source."""
    require(len(inputs) == (1 if single else 2), "missing or extra batches")
    samples, replayed, sources, configs = {}, {}, {}, set()
    for trial, pin in inputs.items():
        require(ID.fullmatch(trial), "invalid trial name")
        job = "jobs-"+trial
        opt = job+"/optimized/"
        t = read(checked_path(root, job+"/transport.json", pin))
        require(t["trial"] == trial and t["analysis_only"] is True and t["promote"] is False
                and t["public_only"] is bool(checks) and set(t["records"]) == {"load"},
                "wrong trial")
        weights = t["weights"]
        require(set(weights) == ACTORS and len(set(weights.values())) == len(ACTORS)
                and all(SHA256.fullmatch(p) for p in weights.values()), "invalid actor pins")
        meta_path = opt+"manifest.json"
        meta_pin = fingerprint(root/meta_path)
        meta = read(checked_path(root, meta_path, meta_pin))
        receipt_path = opt+"work/trials/receipt.json"
        receipt_pin = meta["artifacts"]["work/trials/receipt.json"]["sha256"]
        receipt = read(checked_path(root, receipt_path, receipt_pin))
        if checks:
            require(checks["../"+job+"/transport.json"] == pin and checks["../"+meta_path] == meta_pin
                    and checks["../"+receipt_path] == receipt_pin, "unbound acquisition")
        gpu = meta["executor"]["gpu_uuid"]
        require(gpu in GPU_IDS and receipt["accepted"] is True
                and (not single or weights == decision["weights"]), "invalid execution")
        plan = read(checked_path(root, trial+"/plans/d2.json", t["plan"]))
        bundle = _batch_inputs(meta, dict(gpu_uuid=gpu, weights=weights), t["plan"])
        if not checks:
            require(t["approval_sha256"] == decision["approval_sha256"]
                    and bundle == t["bundle"] == decision["bundle"], "different development bundle")
        physical = {k: v for k, v in meta["inputs"].items() if k != "cases"}
        research = dict(physical["research"])
        brake = research.pop("go2_repair_finish.py")["sha256"]
        require(SHA256.fullmatch(brake), "invalid brake pin")
        image = meta["executor"]["roles"]["sim"]["image_id"]
        configs.add((digest([dict(physical, research=research), image]), brake, gpu))
        sources[trial] = dict(transport=pin, manifest=meta_pin, receipt=receipt_pin,
                              plan=t["plan"], bundle=bundle)
        specs = {p["name"]: p for p in plan}
        cases = [_case(p) for p in plan if p["gen2_screen"] == "base"]
        public = root/trial/"plans/public.json"
        if public.exists():
            require(read(public) == cases, "different public plan")
        keys = {c["name"] for c in cases}
        records = t["records"]["load"]
        require(len(keys) == len(cases) == (1 if single else 8)
                and (single or {c["key"] for c in cases} == set(COMMANDS))
                and set(records) == LABELS and all(set(v) == keys for v in records.values())
                and len(plan) == len(specs) == len(cases)*len(LABELS)
                and set(receipt["files"]) == {k+".npz" for k in specs}
                and set(receipt["files"]) == {p.removeprefix("work/trials/results/") for p in
                    meta["artifacts"] if p.startswith("work/trials/results/") and p.endswith(".npz")},
                "incomplete registration")
        for case in cases:
            key = case["name"]
            group = {tag: rows[key] for tag, rows in records.items()}
            paths = {}
            for tag, row in group.items():
                ident = tag+"-"+key
                _verify_record(case, tag, specs[ident], row, weights)
                file = ident+".npz"
                rel = "work/trials/results/"+file
                require(SHA256.fullmatch(row["sha256"]) and row["sha256"] ==
                        receipt["files"][file] == meta["artifacts"][rel]["sha256"], "wrong result pin")
                paths[tag] = opt+rel
            require(key not in samples, "duplicate scene name")
            samples[key] = case, group
            if select is None or key in select:
                if raw or any((root/f).exists() for f in paths.values()):
                    _reload(root, paths, case, specs, group, t["plan"])
                    replayed[key] = paths
        require(all(t["summary"]["load"][str(s)]["passed"] ==
                    sum(x["passed"] for x in records[f"dr{s}"].values()) for s in SEEDS),
                "different batch summary")
    require(len(configs) == 1 and len({c["scene"] for c, _ in samples.values()}) == len(samples),
            "changed configuration or repeated physical scene")
    audit = inspect({k: (c["key"], g) for k, (c, g) in samples.items()})
    if checks and not single:
        require(all(audit[k] == decision[k] for k in
                ("stop", "seeds", "executed", "missing")), "different screening verdict")
        if "half_motion" in decision:
            require(decision["half_motion"] is audit["eligible_for_A"], "different half-stage verdict")
    return Arm(samples, *configs.pop(), dict(report=source_pin, inputs=sources), replayed)


def _summary(samples, seed):
    tag = "dr"+seed
    score = inspect({k: (c["key"], g) for k, (c, g) in samples.items()})["seeds"][seed]
    candidate = {k: g[tag] for k, (_, g) in samples.items()}
    off = {k: g["off"+seed] for k, (_, g) in samples.items()}
    witnesses = {}
    for key, x in candidate.items():
        proof = _witness(x, off[key])
        if proof:
            witnesses[key] = proof["effect"]
    return dict(passed=score["passed"], unsafe=score["unsafe"], failed=score["failed"],
                lost_to_controls=score["lost"], versus_off=stats(candidate, off),
                physical_response=witnesses,
                active_scenes={phase: sum(x["authority"][phase]["active"] > 0
                    for x in candidate.values() if x["passed"]) for phase in ("walk", "decel", "landing")})


def _brake_changes(root, old, new, seed):
    """Find the intervention tick for the code edit, separately from DR vs OFF."""
    changes = {}
    for key in sorted(old.replayed.keys() & new.replayed.keys()):
        release = old.samples[key][0]["n"]
        changes[key] = {}
        for policy in ("dr", "off"):
            tag = policy+seed
            with (np.load(root/old.replayed[key][tag], allow_pickle=False) as before,
                  np.load(root/new.replayed[key][tag], allow_pickle=False) as after):
                effect = contrast(after, before, role="brake")
            write, response = effect["first_write"], effect["first_response"]
            require((write is None or write >= release)
                    and (response is None or (write is not None and response > write)),
                    "earlier change than braking allows")
            changes[key][policy] = effect
    return changes


def compare(root, before, after, *, raw=False):
    root = Path(root)
    new = _arm(root, after, raw=raw)
    old = _arm(root, before, raw=raw, select=new.samples)
    return _compare_arms(root, old, new)


def _compare_arms(root, old, new):
    require(old.plant == new.plant and old.brake != new.brake, "expected only the brake code to change")
    common = new.samples.keys()
    require((len(common) == 1 or common == old.samples.keys()) and common <= old.samples.keys(),
            "different comparison coverage")
    matched = {k: old.samples[k] for k in common}
    for k, (case, roles) in new.samples.items():
        prior, group = matched[k]
        require(case == prior and all(group["base"][key] == roles["base"][key]
                for key in ("initial_hash", "environment_hash", "command_hash")), "unmatched input")
    seeds = {}
    for s in map(str, SEEDS):
        def series(items, tag):
            return {k: g[tag+s] for k, (_, g) in items.items()}
        change = stats(series(new.samples, "dr"), series(matched, "dr"))
        off = stats(series(new.samples, "off"), series(matched, "off"))
        seeds[s] = dict(before=_summary(matched, s), after=_summary(new.samples, s),
                        dr_change=change, off_change=off,
                        brake_response=_brake_changes(root, old, new, s),
                        also_recovered_off=sorted(set(change["recovered"]) & set(off["recovered"])))

    def evidence(arm):
        return dict(arm.sources, gpu=arm.gpu, brake=arm.brake, raw_replayed=sorted(arm.replayed))

    return dict(analysis_only=True, promote=False, paired_scenes=len(common), roles=len(LABELS),
                before=evidence(old), after=evidence(new), seeds=seeds)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("root", type=Path)
    args.add_argument("before")
    args.add_argument("after")
    args.add_argument("--raw", action="store_true", help="require all nine raw files per matched scene")
    opts = args.parse_args()
    try:
        result = compare(opts.root, opts.before, opts.after, raw=opts.raw)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, KeyError, TypeError, ValueError, AssertionError, IndexError, BadZipFile) as exc:
        print(f"Incomplete brake comparison: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
