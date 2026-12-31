"""Reconstruct a stage-two public shortlist before any development exposure.

Run from the same study snapshot used for the candidate. Actor resolution
and public input hashes are supplied by its stage_two checkpoint registry.
The output binds a candidate to one physical bundle. It never grants promotion.
"""
from pathlib import Path
from statistics import median
import argparse
import json

from .go2_gen2_loaded_retest import original
from .go2_gen2_second_gate import inspect
from .go2_gen2_stage_two_admission import GPU_IDS, LABELS, NATIVE, _batch_inputs, verify
from .go2_robust_acceptance_registry import ID, SHA256, checked_path, fingerprint, read, require
from ..support.go2_gen2_stage_two import PANELS, SEEDS, checkpoints, expand


PANES = (("lowg", "lowh"), ("grip", "wrap", "rail"), ("tip", "hug", "arm"))


def _judge(keys, rows):
    if keys == PANES[1]:
        return original(rows)
    result = inspect(rows)
    require(result["executed"] == 16, "incomplete screening")
    if keys == PANES[0]:
        for family, mode in (("tip", "G"), ("matched", "H")):
            for direction in {c for c, _ in rows.values()}:
                command, group = rows[f"{family}-d2-{direction}-385"]
                require(command == direction, "different low-load command")
                for row in group.values():
                    transport = row["transport"]
                    require(transport["mode"] == mode and abs(transport["load_kg"]-.0625) < 1e-7
                            and row["release"] == 385 and row["reached"] is transport["bounded"],
                            "different low-load exposure")
        result.update(ready_for_original=not result["stop"], eligible_for_A=False)
    return result


def _public(root, name, parents, identity):
    folder = root / name / "plans"
    cases = read(checked_path(folder, "public.json", PANELS[name]))
    plan = folder / "d2.json"
    require(read(plan) == expand(cases, parents), "different controller inputs")
    job = root / ("jobs-" + name)
    physical = job / "optimized"
    bundle = _batch_inputs(verify(physical), identity, fingerprint(plan))
    work = physical / "work/trials"
    require(NATIVE in read(work / "engine.json").values(), "native physics changed")
    path = job / "transport.json"
    data = read(path)
    require(data["public_only"] is True and data["promote"] is False and data["trial"] == name
            and data["weights"] == identity["weights"] and data["plan"] == fingerprint(plan),
            "unbound public evidence")
    receipt = read(work / "receipt.json")["files"]
    scores, files = {}, {}
    for c in cases:
        key = c["name"]
        group = data["records"][c.get("stratum", key.split("-")[0])]
        require(set(group) == LABELS and key not in scores, "incomplete or duplicate roles")
        scores[key] = c["key"], {tag: records[key] for tag, records in group.items()}
        for tag, records in group.items():
            filename = tag+"-"+key+".npz"
            pin = files[filename] = records[key]["sha256"]
            checked_path(work, "results/"+filename, pin)
    require(files == receipt and len(files) == len(cases)*len(LABELS), "public receipt")
    return bundle, fingerprint(path), scores


def _quality(groups):
    result = {}
    for seed in SEEDS:
        rows = [group["dr"+str(seed)] for _, group in groups.values()]
        require(len(rows) == 16, "incomplete candidate")
        result[str(seed)] = dict(passed=sum(x["passed"] for x in rows),
                                 minimum_hold=min(x["final_hold"] for x in rows),
                                 median_tracking=median(x["tracking_error"] for x in rows),
                                 median_unloaded=median(x["unloaded_ms"] for x in rows),
                                 median_settle=median(x["stable_tick"] for x in rows))
    return result


def rank(candidate):
    """Prefer the weaker seed's successes, then the minimum Stand reserve.

    Break remaining ties on paired tracking and settling before the name.
    This is a public-data selection rule, separate from development acceptance.
    """
    require(candidate["eligible"] is True and candidate["promote"] is False, "not a candidate")
    scores = candidate["quality"]
    require(set(scores) == {str(s) for s in SEEDS}, "two independent candidates")
    rows = list(scores.values())
    return (-min(x["passed"] for x in rows), -sum(x["passed"] for x in rows),
            -min(x["minimum_hold"] for x in rows),
            max(x["median_tracking"] for x in rows), max(x["median_unloaded"] for x in rows),
            max(x["median_settle"] for x in rows), candidate["screen"])


def evaluate(root, prefix, gpu_uuid, registration_sha256, *, count=3):
    require(ID.fullmatch(prefix) and gpu_uuid in GPU_IDS and SHA256.fullmatch(registration_sha256)
            and type(count) is int and 1 <= count <= 3, "invalid nomination")
    parents = checkpoints(root)
    weights = {k: fingerprint(Path(v)) for k, v in parents.items()}
    result = dict(stage=2, criteria_version=2, weights=weights, registration_sha256=registration_sha256,
                  gpu_uuid=gpu_uuid, eligible=False, promote=False, decisions={}, screen_bundle=None)
    for keys in PANES[:count]:
        groups, inputs = {}, {}
        for key in keys:
            name = prefix + key
            bundle, inputs[name], scores = _public(root, name, parents, result)
            if result["screen_bundle"] is None:
                result["screen_bundle"] = bundle
            require(bundle == result["screen_bundle"], "controller or physical input drift")
            require(groups.keys().isdisjoint(scores), "duplicate public case")
            groups.update(scores)
        verdict = dict(_judge(keys, groups), inputs=inputs, weights=weights)
        decision = root / (name+"-decision.json")
        require(read(decision) == verdict, "different recorded decision")
        result["decisions"][name] = fingerprint(decision)
        if verdict["stop"]:
            result["rejected"] = name
            return result
        if keys == PANES[-1]:
            require(verdict["eligible_for_A"], "ineligible for development")
            result.update(eligible=True, screen=name, screen_sha256=fingerprint(decision),
                          quality=_quality(groups))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prefix")
    parser.add_argument("gpu_uuid")
    parser.add_argument("registration_sha256")
    parser.add_argument("--count", type=int, default=3)
    data = evaluate(**vars(parser.parse_args()))
    print(json.dumps(data, allow_nan=False))
    return 3 if "rejected" in data else 0


if __name__ == "__main__":
    raise SystemExit(main())
