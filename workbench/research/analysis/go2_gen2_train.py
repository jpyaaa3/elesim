"""Recalculate motor writes, option credit and each checkpoint from raw physics."""
import json
from pathlib import Path
import sys
import numpy as np
from .go2_gen2_stream import verify, digest, require, GPU, NATIVE
from .go2_robust_acceptance_trials import audit_targets
from ..experiments.go2_gen2_actor import read
from ..experiments.go2_robust_train import episode, gradient


def _registered_update(cases, expected_gpu):
    """Authorize perturbation replay only from the frozen signed plan."""
    require(bool(cases), "empty training plan")
    fourth = any(c.get("credit_version") == 4 or "gen2_stage_four" in c or "gen2_impacts" in c
                 for c in cases)
    if fourth:
        from ..experiments.go2_gen2_credit_clock import verify_impact_update
        verify_impact_update(cases)
    if expected_gpu != GPU:
        from ..support.go2_gen2_stage_two_dispatch import GPUS
        require(GPUS.get(expected_gpu) == 2 and
                (fourth or all(c.get("credit_version") == 3 and c.get("gen2_stage_three") is True
                               for c in cases)), "unregistered training device")
    return fourth


def inspect(job, plan, *, expected_gpu=GPU):
    m = verify(job)
    require(m["complete"] and m["accepted"] and m["executor"]["gpu_uuid"] == expected_gpu
            and m["inputs"]["cases"]["."]["sha256"] == digest(plan), "plan or device")
    data = job/"work/trials"
    require(NATIVE in json.loads((data/"engine.json").read_text()).values(), "engine")
    out = data/"results"
    receipt = json.loads((data/"receipt.json").read_text())
    for f, sha in receipt["files"].items():
        require(digest(out/f) == sha, "receipt")
    expected = json.loads(plan.read_text())
    fourth = _registered_update(expected, expected_gpu)
    branch = expected[0]["branch"]
    parent = expected[0].get("train_parent")
    require(all(c.get("train_parent")==parent and c["branch"]==branch for c in expected),"mixed parents")
    path = data/("zero.npz" if parent is None else "parent.npz")
    checkpoint = digest(path)
    w, v, u = read(path, checkpoint)
    start = u
    if parent is None:
        require("parent" not in m["inputs"] and not u and not w.any() and not v.any(), "nonzero parent")
    else:
        require(parent == dict(branch=branch,sha256=checkpoint,updates=start) and start>0
                and m["inputs"]["parent"]["."]["sha256"]==checkpoint, "parent identity")
    for c in expected:
        c["robust"].update(path="/bench/run/trials/"+path.name, sha256=checkpoint)
    require(expected == json.loads((data/"effective.json").read_text()), "plan mutation")
    results = []
    ledger = json.loads((out/(branch+".json")).read_text())
    require(len(ledger) == 1+max(c["train_block"] for c in expected), "missing update")
    for j, entry in enumerate(ledger):
        cases = [c for c in expected if c["train_block"] == j]
        budget = cases[0]["train_budget"]
        require(entry["from_sha256"] == checkpoint and entry["batch"] == j
                and entry["plan_hash"] == digest(data/"effective.json")
                and entry["steps"] == budget, "ledger mismatch")
        batch, count, active, seconds, diff = [], 0, 0, 0., 0
        deliveries = {}
        interruptions = {}
        previous = {}
        for i, record in enumerate(entry["trajectories"]):
            c = cases[i]
            name = c["name"]
            p = out/(name+".npz")
            require(record["name"] == name and record["sha256"] == digest(p), "trajectory")
            spec = dict(c["robust"], path="/bench/run/trials/"+str(path.relative_to(data)),
                        sha256=checkpoint)
            trial = dict(c, boot=True, robust=spec, training_limit=min(budget-count,c["n"]+c["tail"]))
            with np.load(p) as z, np.load(out/(name+".credit.npz")) as credit:
                require(json.loads(str(z["case"])) == trial and str(z["plan_hash"]) == entry["plan_hash"],
                        "case order")
                stats = audit_targets(z, trial, "on")
                active += stats["effective_ticks"]
                if fourth and "gen2_impacts" in trial:
                    from .go2_gen2_impact_reward import training_prefix
                    from ..experiments.go2_robust_train import _option_credit
                    values, proof = training_prefix(trial, z, audit_overlap=True)
                    a = _option_credit(trial, z, w, v, values, proof["fault"], proof["truncated"])
                    deliveries[name] = dict(proof, scene=trial["scene"], sign=spec["sign"],
                                            pair_index=c["pair_index"], sha256=record["sha256"])
                else:
                    a = episode(z, w, v)
                if fourth:
                    from .go2_gen2_partial_training import prefix_clock
                    clock = prefix_clock(z, trial)
                    if clock["interrupted"]:
                        interruptions[name] = clock
                    require(record["steps"] == len(a["reward"])
                            and record["fault"] == str(z["fault"])
                            and record["options"] == len(z["rl_options"])
                            and record["budget_cut"] is (not record["fault"] and record["steps"] < c["n"]+c["tail"])
                            and set(credit.files) == set(a)
                            and np.isclose(record["reward"], a["reward"].sum(), rtol=1.e-9, atol=1.e-10),
                            "impact credit ledger mismatch")
                for key in a:
                    np.testing.assert_allclose(a[key], credit[key], rtol=1e-9, atol=1e-10)
                batch.append((trial,a))
                count += len(a["reward"])
                seconds += float(z["wall"])
                r = z["rows"][:,1:20]
                if spec["sign"] == 1:
                    previous[spec["noise"]] = r
                else:
                    before = previous.pop(spec["noise"])
                    require(np.array_equal(before[0],r[0]), "unpaired initial state")
                    diff += int(not np.array_equal(before,r))
        require(count == budget and active and diff, "missing physical training effect")
        if fourth:
            from ..support.go2_gen2_exploration import allocation_proof
            allocation = allocation_proof(cases, entry["trajectories"], receipt["files"],
                                          len(cases)-8, budget)
            weights = f"{branch}-v{start+j+1}.npz"
            files = {r["name"]+suffix for r in entry["trajectories"]
                     for suffix in (".npz", ".credit.npz")}
            require(receipt["accepted"] is True and set(receipt["files"]) == files | {weights}
                    and receipt["files"][weights] == entry["to_sha256"],
                    "incomplete impact update receipt")
        w,v,stats = gradient(batch,w,v)
        np.testing.assert_allclose(stats,entry["statistics"],atol=1e-9)
        path = out/f"{branch}-v{start+j+1}.npz"
        checkpoint = entry["to_sha256"]
        a,b,u = read(path, checkpoint)
        require(u == start+j+1, "updates")
        np.testing.assert_allclose(w,a,atol=1.e-10)
        np.testing.assert_allclose(v,b,atol=1.e-9)
        w,v = a,b
        results.append(dict(update=u, steps=count, effective=active, changed_pairs=diff,
                            wall=seconds, actor_norm=float(np.linalg.norm(w)), sha256=checkpoint))
        if fourth:
            results[-1].update(allocation=allocation, interruptions=interruptions)
        if deliveries:
            from .go2_gen2_impact_timing import paired_exposure
            results[-1]["impact_pairs"] = paired_exposure(cases, deliveries)
            results[-1]["impact_delivery"] = deliveries
    return results


if __name__ == "__main__":
    job, plan = map(Path,sys.argv[1:])
    report = inspect(job, plan)
    print(report)
    (job.parent/"gradient.json").write_text(json.dumps(report,indent=2))
