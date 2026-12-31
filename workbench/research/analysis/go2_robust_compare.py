"""Development-only matched assessment of deterministic policy-gradient outputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from .go2_robust_acceptance_contribution import contrast, paired
from .go2_robust_acceptance_registry import digest, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_training_audit import delivered, replay


def _public_baseline(folder):
    cases = read(folder/"plans"/(folder.name+".json"))
    inputs = {c["parent"]: c for c in cases}
    require(len(cases) == len(inputs) == 6 and all(c["robust"] == {"mode": "zero"}
            and "ablate" not in c and c["split"] == "development" for c in cases),
            "expected the exposed zero-reference development set")
    return inputs


def _fixed(c):
    return {k: v for k, v in c.items() if k not in ("name", "robust", "ablate")}


def matched_pair(randomized, nominal):
    """Compare a single training seed before both seeds are available."""
    dr, base = randomized["stats"], nominal["stats"]
    for meta, kind in ((randomized, "dr"), (nominal, "nominal")):
        s = meta["stats"]
        require(type(s["seed"]) is int and meta["role"] == f'{kind}-{s["seed"]}'
                and s["randomized"] is (kind == "dr") and s["teacher"] is False,
                "unexpected development branch")
        require(0 < s["updates"] <= s["update_opportunities"] and s["valid"] > 0
                and s["steps"] > 0, "untrained development actor")
    for key in ("seed", "steps", "update_opportunities", "initialization", "architecture"):
        require(dr[key] == base[key], "unmatched development "+key)
    return dr["seed"]


def evaluation_plan(folder, zero, randomized, nominal):
    """Stage development cases only. Each of six orders is used exactly once."""
    from itertools import permutations
    from shutil import copyfile

    inputs = _public_baseline(zero)
    require(folder.parent == zero.parent == randomized.parent == nominal.parent
            and folder not in (zero, randomized, nominal), "different experiment roots")
    actors = {}
    reports = [read(job/"checks/training.json") for job in (randomized, nominal)]
    matched_pair(*reports)
    for job, report in zip((randomized, nominal), reports):
        stats = report["stats"]
        name = f'{report["role"]}-v{stats["updates"]}.npz'
        source = job/"results"/name
        target = folder/"plans"/(job.name+".npz")
        require(fingerprint(source) == stats["actor"] == report["files"][f"{job.name}/results/{name}"],
                "missing final trained checkpoint")
        if not target.exists():
            copyfile(source, target)
        require(fingerprint(target) == stats["actor"], "different staged checkpoint")
        actors[job.name] = dict(mode="context", path="/trial/plans/"+target.name,
                                sha256=stats["actor"])
    cases = []
    for i, (case, order) in enumerate(zip(inputs.values(), permutations(("off", *actors)), strict=True)):
        for label in order:
            probe = label == "off"
            actor = actors[randomized.name if probe else label]
            row = dict(case, name=f"{folder.name}-{i}-{label}", robust=actor)
            if probe:
                row["ablate"] = "off"
            cases.append(row)
    return cases


def context_controls(zero, off):
    """Prove unregistered nonzero proposals were masked for all six development scenes."""
    from .go2_robust_acceptance_zero import ACTOR, COSTS, IDENTITY, SHARED
    require(zero.parent == off.parent and zero != off, "separate reference processes")
    baseline = _public_baseline(zero)
    masked = read(off/"plans"/(off.name+".json"))
    require(len(masked) == 6 and {c["parent"] for c in masked} == baseline.keys(),
            "incomplete masked references")
    with np.load(zero/"src/home_gait/loaded_stand.npz", allow_pickle=False) as z:
        stand = dict(z)
    inputs = lambda d: {p.relative_to(d): fingerprint(p) for p in (d/"src").rglob("*") if p.is_file()}
    require(inputs(zero) == inputs(off), "different fixed sources")
    old = read(zero.parent/"jg05/plans/jg05.json")
    original = {c["parent"]: c for c in old if c["robust"]["mode"] == "zero"}
    require(len(original) == 6 and original.keys() == baseline.keys(), "wrong prior development inputs")
    summary = []
    for c in masked:
        a = baseline[c["parent"]]
        parent = original[c["parent"]]
        require(digest(_fixed(c)) == digest(_fixed(a)) and c["ablate"] == "off"
                and c["robust"]["mode"] == "context" and c["boot"], "changed controller")
        checkpoint = off/"plans"/Path(c["robust"]["path"]).name
        files = [d/"results"/(case["name"]+".npz") for d, case in ((zero, a), (off, c))]
        scores = [rescore(f, parent, stand, role) for f, role in zip(files, ("zero", "off"))]
        previous = zero.parent/"jg05/results"/(parent["name"]+".npz")
        with (np.load(files[0], allow_pickle=False) as z, np.load(files[1], allow_pickle=False) as o,
              np.load(previous, allow_pickle=False) as old):
            for job, case, raw in ((zero, a, z), (off, c, o)):
                plan = job/"plans"/(job.name+".json")
                require(json.loads(str(raw["case"])) == case and str(raw["plan_hash"]) == fingerprint(plan),
                        "wrong input or schedule")
            require(str(o["rl_checkpoint"]) == fingerprint(checkpoint) == c["robust"]["sha256"]
                    and not o["robust_targets"][:, 2:26].any() and o["robust_policy_raw"].any(),
                    "ineffective intervention check")
            delivered(o, c)
            error = replay(o, c, checkpoint, stand["feet"])
            excluded = {*COSTS, *IDENTITY, "arm_dq0"}
            fields = set(z.files) - excluded
            actor_only = {*ACTOR, "rl_clock"}
            if "rl_arm_source" in o:
                actor_only.add("rl_arm_source")
            require(SHARED <= fields and set(o.files)-excluded == fields | actor_only
                    and not (fields & actor_only), "missing or unpaired physical signals")
            for field in fields:
                x, y = o[field], z[field]
                require(x.dtype == y.dtype and np.array_equal(x, y), "different physical signal "+field)
            require(scores[0]["violations"] == scores[1]["violations"]
                    and all(s["independent"] for s in scores), "different verdict or solver involvement")
            k = min(len(old["write"]), len(z["write"]))
            diff = np.flatnonzero((old["write"][:k, 7:] != z["write"][:k, 7:]).any(axis=1))
            summary.append(dict(condition=c["condition"], score=scores[0], ticks=k,
                                off=fingerprint(files[1]), zero=fingerprint(files[0]), replay=error,
                                shared=len(fields), changed_fields=[],
                                probe_peak=float(abs(o["robust_policy_raw"]).max()),
                                denied=int((z["landing_log"][:, 7] == 0).sum()),
                                departure=int(diff[0]) if len(diff) else None,
                                stand=int(np.cumprod(z["rows"][c["n"]+1:, 9][::-1]).sum())))
    return summary


def compare(folder, *, zero=None):
    root = folder.parent
    plan = folder/"plans"/(folder.name+".json")
    checks, outcomes, effects = [], {}, {}
    cases = read(plan)
    names, reports, actors = set(), {}, {}
    with np.load(folder/"src/home_gait/loaded_stand.npz", allow_pickle=False) as z:
        stand = dict(z)
    previous = read(root/"jg05/plans/jg05.json")
    baseline = _public_baseline(zero) if zero else None
    if baseline is not None:
        require(zero.parent == root, "unexpected comparison root")
    for parent in (c for c in previous if c["robust"]["mode"] == "zero"):
        key = parent["name"].split("-")[1]
        checks.append(dict(id=key))
        runs = {}
        for c in cases:
            if c["parent"] != parent["parent"]:
                continue
            name = c["name"]
            if baseline is not None:
                require(digest(_fixed(c)) == digest(_fixed(baseline[c["parent"]]))
                        and c["robust"]["mode"] == "context", "different context controller")
            else:
                require(c["robust"]["mode"] != "context", "context requires matching zero worker")
            label = name.split("-")[-1]
            require((c.get("ablate") == "off" if label == "off" else "ablate" not in c),
                    "wrong intervention role")
            f = folder/"results"/(name+".npz")
            p = folder/"plans"/Path(c["robust"]["path"]).name
            meta = read(root/p.stem/"checks/training.json")
            role = "off" if label=="off" else meta["role"]
            if role != "off":
                reports[role] = meta
            require(actors.setdefault(role, p) == p, "switched actor between cases")
            require(meta["stats"]["actor"]==fingerprint(p)==c["robust"]["sha256"],
                    "changed checkpoint")
            require(role not in runs and name not in names, "duplicate")
            names.add(name)
            with np.load(f, allow_pickle=False) as z:
                raw = dict(z)
            runs[role] = raw
            require(json.loads(str(raw["case"])) == dict(c,boot=True)
                    and str(raw["plan_hash"]) == fingerprint(plan)
                    and str(raw["rl_checkpoint"]) == fingerprint(p), "wrong raw case")
            outcome = rescore(f, parent, stand, role)
            delivered(raw, c)
            error = replay(raw, c, p, stand["feet"])
            outcomes[key, role] = dict(outcome, replay=error, sha256=fingerprint(f))
        require("off" in runs and len(runs) == 3, "incomplete development comparison")
        source = (zero/"results"/(baseline[parent["parent"]]["name"]+".npz") if baseline is not None
                  else root/"jg05/results"/(parent["name"]+".npz"))
        with np.load(source,allow_pickle=False) as z:
            extra = ("landing_log", "route_log", "robust_targets") if baseline is not None else ()
            for field in ("rows","write","trace","stages",*extra):
                np.testing.assert_array_equal(runs["off"][field], z[field])
        for role, raw in runs.items():
            if role!="off":
                effects[key,role] = contrast(raw, runs["off"], role="off",
                    shared_weights=str(raw["rl_checkpoint"])==str(runs["off"]["rl_checkpoint"]))
    require(len(checks)==6 and len(names)==len(cases)==18 and len(actors)==3,
            "missing development exposure")
    dr = [r for r in reports if r.startswith("dr-")]
    nominal = [r for r in reports if r.startswith("nominal-")]
    require(len(dr) == len(nominal) == 1 and actors["off"] == actors[dr[0]],
            "missing paired actors or incorrect off reference")
    matched_pair(reports[dr[0]], reports[nominal[0]])
    rows = [dict(condition=i, role=r, effect=effects.get((i,r)), **x)
            for (i,r),x in sorted(outcomes.items())]
    summary = {role:paired(checks, outcomes, role, "off") for role in runs if role!="off"}
    return dict(rows=rows, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--zero", type=Path, help="context zero worker used for the comparison")
    parser.add_argument("--probe-off", type=Path, help="verify a separate masked diagnostic worker")
    args = parser.parse_args()
    folder = args.folder
    if args.probe_off:
        if args.zero:
            parser.error("provide the zero worker as the first argument for --probe-off")
        pairs = context_controls(folder, args.probe_off)
        (folder/"checks/pairs.json").write_text(json.dumps(pairs, allow_nan=False, indent=1))
        for r in pairs:
            print(r["condition"], r["score"]["status"], r["stand"], r["denied"], r["replay"])
        raise SystemExit
    result = compare(folder, zero=args.zero)
    (folder/"checks/assessment.json").write_text(json.dumps(result,allow_nan=False,indent=2))
    for r in result["rows"]:
        print(r["condition"], r["role"], r["status"], r["reason"], r.get("stable_tick"),
              round(r["residual"]["peak_rad"]*1000, 4), r["replay"])
