"""Recompute the fresh 76,064-tick V2→V3 braking update and the cumulative reports."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import go2_robust_varied_audit as audit
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_compare import matched_pair
from ..experiments import go2_robust_context as context
from ..experiments.go2_robust_brake_refit import BUDGET, jobs, registered, SEEDS


def verify_refit(before, after, expected, *, repeat=False):
    w, v, start = before
    actor, critic, end = after
    require((start, end) == (2, 3), "expected V2 to V3")
    allowed = (8,) if repeat else (3, 4, 5, 6)
    trained = np.isin(np.arange(len(w)) % len(context.DECISIONS), allowed)
    for label, old, current, fit in zip(("actor", "critic"), (w, v), (actor, critic),
                                        expected, strict=True):
        require(np.array_equal(current[~trained], old[~trained]), ("changed unrelated " if repeat else "changed walking ")+label)
        audit._compare(current, fit, "refit "+label)
    return int(np.any(actor[trained] != w[trained], axis=1).sum())


def _trial(folder, case, item, remaining, row, initial, feet, w, v, files, *, repeat=False):
    name = case["name"]
    require(remaining > 0 and item["name"] == name, "out of order refit")
    path = checked_path(folder, "results/"+name+".npz", item["sha256"])
    files[str(path.relative_to(folder.parent))] = item["sha256"]
    with np.load(path, allow_pickle=False) as z:
        raw = dict(z)
    expected = dict(case, boot=True, training_limit=min(remaining, case["n"]+220))
    require(str(raw["plan_hash"]) == row["plan_hash"] and raw["rl_updates"].item() == 2
            and str(raw["rl_checkpoint"]) == row["from_sha256"], "stale V2 trajectory")
    physical = audit.sensors.delivered(raw, expected)
    err = audit.replay(raw, expected, initial, feet, repeat=repeat)
    data = context.credit(raw, w, v)
    saved = path.with_suffix(".credit.npz")
    files[str(saved.relative_to(folder.parent))] = fingerprint(saved)
    with np.load(saved, allow_pickle=False) as credit:
        require(set(credit.files) == set(data), "wrong credit schema")
        for key, value in data.items():
            audit._compare(credit[key], value, key)
    length = len(data["reward"])
    require(length == item["steps"] == physical["motor_ticks"] == physical["actor_samples"]
            and item["fault"] == str(raw["fault"]) and item["options"] == len(raw["rl_options"])
            and item["budget_cut"] is physical["truncated"]
            and np.isclose(item["reward"], data["reward"].sum(), atol=1.e-9, rtol=1.e-9),
            "wrong refit trial statistics")
    measure = dict(case=name, registration_sha256=digest(case), steps=length, block=2,
                   local_block=0, fault=item["fault"], reserve=case["train_reserve"],
                   command=case["key"], family=case["family"], channel=case["robust"]["explore"],
                   occurrence=case["robust"]["occurrence"], budget_cut=item["budget_cut"],
                   issues=physical["issues"], physical=physical["physical"], replay_error=err)
    if not data["empty"]:
        opt = data["options"][int(data["experiment"][0])]
        if repeat:
            tr = data["options"][data["options"][:,1] == 2]
            require(len(tr)==2 and opt[1]==2 and opt[-1]==1 and opt[0] < case["n"]
                    and tr[0,-1]==0 and tr[1,0]==opt[0], "unexpected repeated option")
            measure["enabled_ticks"] = int(data["active"].sum())*int(opt[2])
        else:
            require(opt[0] >= case["n"], "pre-release refit")
        measure.update(chosen=int(opt[0]), head=context.head(int(opt[1]), opt[7:]),
                       phase=str(data["phase"]))
    return expected, raw, data, measure


def _before_release(old, raw, n):
    """Only pre-release behavior isolates the effect of learning to walk since B0."""
    effect = contrast(old, raw, role="prior")
    motor, response = effect["first_write"], effect["first_response"]
    require(response is None or (motor is not None and motor < response),
            "state diverged before actuator")
    return dict(first_write=motor, first_response=response, next_tick=effect["next_tick"],
                walking_effect=bool(response is not None and response <= n and motor < n))


def shadow(batch, before, after, labels=("v2", "v3")):
    """Compare all eligible pair states, without inferring physical success."""
    examples, _ = context.matched(batch)
    out = []
    left, right = labels
    for h, pairs in enumerate(examples):
        for obs, gain, _ in pairs:
            out.append({"head": h, "gain": float(gain), left: bool(before[h] @ obs > 0),
                        right: bool(after[h] @ obs > 0)})
    return {"pairs": len(out), "changed": sum(r[left] != r[right] for r in out),
            left: sum(r["gain"] for r in out if r[left]),
            right: sum(r["gain"] for r in out if r[right]), "decisions": out}


def _walk_shadow(root, parent, prior, v2):
    """The original second batch differs from V1 only in the explored walk option."""
    files = prior["files"]
    path = f'{parent}/results/{prior["role"]}-v1.npz'
    v1, _, step = context.load(root/path, files[path])
    require(step == 1, "expected V1")
    cases = read(root/parent/"plans"/(parent+".json"))
    batch = []
    for c in cases:
        file = f'{parent}/results/{c["name"]}.credit.npz'
        if c["train_block"] == 1 and file in files:
            with np.load(checked_path(root, file, files[file]), allow_pickle=False) as z:
                batch.append((c, dict(z)))
    return shadow(batch, v1, v2, ("v1", "v2"))


def _one(folder, plan, parent, prior, *, phase=False, repeat=False):
    root = folder.parent
    role = prior["role"]
    path = folder/"plans"/(folder.name+".json")
    require(read(path) == plan and len(plan) == 256, "unregistered refit")
    files = {}
    feet, arch = audit._inputs(folder, path, files, repeat=repeat)
    stats = prior["stats"]
    if not repeat:
        require(stats["architecture"] == arch, "changed refit architecture")
    old_src = {k[len(parent)+1:]: v for k, v in prior["files"].items() if k.startswith(parent+"/src/")}
    new_src = {k[len(folder.name)+1:]: v for k, v in files.items() if k.startswith(folder.name+"/src/")}
    if repeat:
        key = "src/go2_robust_context.py"
        require(phase and folder.name in ("ur01","ur02","ur03","ur04") and
                old_src[key] == fingerprint(Path(context.__file__)) and old_src[key]!=new_src[key],
                "unexpected transfer policy change")
        old_src[key] = new_src[key]
    require(old_src == new_src, "different refit source or model")
    initial = checked_path(folder, "plans/initial.npz", stats["actor"])
    before = context.load(initial, stats["actor"])
    require(before[2] == 2, "wrong refit initialization")
    log = folder/"results"/(role+".json")
    files[str(log.relative_to(root))] = fingerprint(log)
    timeline = read(log)
    require(len(timeline) == 1, "expected one local refit batch")
    row = timeline[0]
    require(row["batch"] == 0 and row["steps"] == BUDGET and row["plan_hash"] == fingerprint(path)
            and row["from_sha256"] == stats["actor"]
            and 0 < len(row["trajectories"]) <= len(plan), "wrong refit chronology")
    batch, measures = [], []
    remaining = BUDGET
    for index, item in enumerate(row["trajectories"]):
        source = plan[index]
        case, raw, credit, measure = _trial(folder, source, item, remaining, row, initial, feet,
                                            *before[:2], files, repeat=repeat)
        original = f'{parent}/results/{source["name"].removesuffix("-refit")}.npz'
        if phase:
            require(original not in prior["files"] and parent.startswith("xc"), "reused phase trial")
        elif original in prior["files"]:
            with np.load(checked_path(root, original, prior["files"][original]), allow_pickle=False) as old:
                measure["b0"] = _before_release(dict(old), raw, case["n"])
        else:
            require(source["train_reserve"], "missing B0 primary")
        batch.append((case, credit))
        measures.append(measure)
        remaining -= measure["steps"]
    require(remaining == 0, "incomplete refit budget")
    effects = []
    _, reasons = context.matched(batch, effects=effects)
    motor = {effect["pair"]: effect["motor"] for effect in effects}
    for (case, _), record, reason in zip(batch, measures, reasons, strict=True):
        record.update(used=not reason, discard_reason=reason, motor=motor.get(case["robust"]["noise"]))
    actor, critic, fit = context.improve(batch, *before[:2])
    audit._compare(row["statistics"], fit, "refit statistics")
    require(digest(context.coverage(plan, batch, fit)) == digest(row["coverage"]), "refit coverage")
    checkpoint = checked_path(folder, f"results/{role}-v3.npz", row["to_sha256"])
    files[str(checkpoint.relative_to(root))] = row["to_sha256"]
    after = context.load(checkpoint, row["to_sha256"])
    changed = verify_refit(before, after, (actor, critic), repeat=repeat)
    dropped = Counter(r for r in reasons if r)
    cumulative = dict(stats, architecture=arch, steps=stats["steps"]+BUDGET, updates=3, update_opportunities=3,
                      valid=stats["valid"]+2*len(effects), discarded=stats["discarded"]+sum(dropped.values()),
                      discard_reasons=sorted(set(stats["discard_reasons"]) | set(dropped)),
                      actor=row["to_sha256"])
    require(cumulative["valid"]+cumulative["discarded"] == len(prior["trials"])+len(measures),
            "incomplete cumulative counts")
    for name, sha in plan[0]["xc_reports" if phase else "xb_reports"].items():
        files[f"{name}/checks/training.json"] = sha
    return dict(role=role, stats=cumulative, files={**prior["files"], **files},
                trials=prior["trials"]+measures,
                refit=dict(parent=parent, from_sha256=stats["actor"], steps=BUDGET,
                           changed_actor_heads=changed, discarded=dropped, effects=effects,
                           walking_shadow=None if phase else _walk_shadow(root, parent, prior, before[0]),
                           training_shadow=shadow(batch, before[0], after[0])))


def replay_pair(root, seed, names=None):
    names = tuple(names or jobs(seed, "xr"))
    require(len(set(names)) == len(names) == 2 and all(Path(n).name == n and n not in ("", "..")
            and n not in jobs(seed, "xb") for n in names), "separate continuation folders required")
    plans, parents = registered(root, seed)
    results = [_one(root/name, plan, parent, record) for name, plan, parent, record
               in zip(names, plans, jobs(seed, "xb"), parents, strict=True)]
    require(matched_pair(*results) == seed, "incompatible refit arms")
    for name, result in zip(names, results, strict=True):
        (root/name/"checks/training.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return {name: dict(stats=r["stats"], changed_heads=r["refit"]["changed_actor_heads"],
                       shadow_changes=r["refit"]["training_shadow"]["changed"])
            for name, r in zip(names, results, strict=True)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--jobs", nargs=2)
    args = parser.parse_args()
    print(json.dumps(replay_pair(args.root, args.seed, args.jobs), indent=2, allow_nan=False))
