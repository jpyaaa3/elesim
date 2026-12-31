"""Collect incompatible plants separately, then fit one registered update.

GPU workers receive individual plans through --deadline-collect. Their only
outputs are raw motor traces and receipts. This module joins them by signed
name in the original order and checks the frozen parent before CPU fitting.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .go2_gen2_deadline_contract import UPDATES, contract, digest, validate_batch
else:
    from go2_gen2_deadline_contract import UPDATES, contract, digest, validate_batch


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _pin(path):
    _require(path.is_file() and not path.is_symlink(), "missing or indirect artifact")
    return sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


def _group(c):
    _require(c["branch"].startswith("dr") and c["deadline_update"] in (0, 3, 5),
             "only mixed deadline practice can be collected separately")
    if c["deadline_update"] == 0:
        return c.get("gen2_terrain", {}).get("kind", "flat")
    if c["deadline_update"] == 5:
        _require("gen2_edge" in c, "unregistered edge group")
        return "grip" if "gen2_carry" in c else "direct"
    return "forced" if "gen2_impacts" in c else "quiet"


def groups(plan):
    """Return unbound primary rows. Never launch the budget reserve eagerly."""
    validate_batch(plan)
    update = plan[0]["deadline_update"]
    expected = {0:dict(flat=8, climb=4, undulation=4), 3:dict(quiet=8, forced=8),
                5:dict(grip=8, direct=16)}[update]
    result = {k: [] for k in expected}
    for c in plan[:2*UPDATES[update].pairs]:
        key = _group(c)
        _require(key in result and "path" not in c["robust"], "different plant or bound plan")
        result[key].append(deepcopy(c))
    for k, rows in result.items():
        _require(len(rows) == expected[k] and len({digest(c.get("gen2_terrain")) for c in rows}) == 1,
                 "wrong mixed allocation or inconsistent terrain geometry")
    return result


def _binding(c):
    return c["branch"], c["deadline_update"], c["deadline_epoch"], c["train_parent"]


def _check_fragment(plan):
    _require(bool(plan), "empty mixed fragment")
    first = plan[0]
    for c in plan:
        contract(c)
        _require(_binding(c) == _binding(first) and _group(c) == _group(first)
                 and c.get("gen2_terrain") == first.get("gen2_terrain")
                 and c["robust"]["path"] == first["robust"]["path"],
                 "different plant, policy or assembly")
    active = UPDATES[first["deadline_update"]].pairs
    if first["pair_index"] >= active:
        _require(len(plan) == 1 and "training_limit" in first, "unregistered budget reserve")
        return
    expected = dict(flat=8, climb=4, undulation=4, quiet=8, forced=8, grip=8, direct=16)
    _require(len(plan) == expected[_group(first)] and all("training_limit" not in c for c in plan),
             "incomplete mixed fragment")
    previous = -1
    for a, b in zip(plan[::2], plan[1::2]):
        _require(previous < a["pair_index"] < active and a["pair_index"] == b["pair_index"]
                 and a["deadline_source"] == b["deadline_source"]
                 and a["robust"]["sign"] == 1 and b["robust"]["sign"] == -1,
                 "missing signed mate")
        previous = a["pair_index"]


def collect(plan, out, run, plan_hash):
    """Compatible with the Sim runner's train(plan,out,run,plan_hash) call."""
    _check_fragment(plan)
    for source in plan:
        limit = source.get("training_limit", source["n"]+source["tail"])
        c = dict(source, boot=True, training_limit=limit)
        contract(c)
        path = out/(c["name"]+".npz")
        if not path.exists():
            run(c)
        with np.load(path, allow_pickle=False) as z:
            _require(json.loads(str(z["case"])) == c and str(z["plan_hash"]) == plan_hash
                     and str(z["rl_checkpoint"]) == c["train_parent"]["sha256"]
                     and 0 < len(z["write"]) <= limit and (str(z["fault"]) or len(z["write"]) == limit),
                     "stale or partial acquisition")


def _fragments(plan, folders):
    """Check the exact effective path binding, interventions and signatures."""
    signed = groups(plan)
    fragments, seen = {}, set()
    original = {c["name"]: c for c in plan}
    for folder in map(Path, folders):
        meta = _read(folder/"receipt.json")
        path = folder/"effective.json"
        effective, effective_sha = _read(path), _pin(path)
        _check_fragment(effective)
        _require(meta["accepted"] is True and _pin(folder/"parent.npz") == plan[0]["train_parent"]["sha256"],
                 "different parent or missing collection receipt")
        names = [c["name"] for c in effective]
        key = _group(effective[0])
        if len(names) > 1:
            _require(names == [c["name"] for c in signed[key]] and key not in seen,
                     "wrong signed group or duplicate fragment")
            seen.add(key)
        _require(set(meta["files"]) == {name+".npz" for name in names}, "changed acquisition inventory")
        for c in effective:
            name = c["name"]
            _require(name in original and name not in fragments, "unknown or duplicate rollout")
            base = original[name]
            bound = dict(base["robust"], path=c["robust"]["path"], sha256=base["train_parent"]["sha256"])
            expected = dict(base, robust=bound)
            if len(names) == 1:
                expected.update(boot=True, training_limit=c["training_limit"])
            _require(expected == c, "changed signed input")
            sample = folder/"results"/(name+".npz")
            sha = _pin(sample)
            _require(sha == meta["files"][sample.name], "different physical trace")
            fragments[name] = (sample, sha, c, effective_sha)
    _require(seen == set(signed), "not all primary groups completed")
    return fragments


def _training():
    if __package__:
        from . import go2_gen2_deadline_train
    else:
        import go2_gen2_deadline_train
    return go2_gen2_deadline_train


def _acquired(plan, folders, parent):
    rows = _fragments(plan, folders)
    training = _training()
    loader, writer, credit, gradient = training.register(plan)
    first = plan[0]
    root = first["train_parent"]
    _require(_pin(parent) == root["sha256"], "different parent for aggregation")
    w, v, updates = loader(parent, root["sha256"])
    _require(updates == root["updates"], "wrong parent generation")
    budget = first["train_budget"]
    spent, batch, ledger = 0, [], []
    todo = []
    for source in plan:
        if spent == budget:
            break
        limit = min(budget-spent, source["n"]+source["tail"])
        name = source["name"]
        if name not in rows:
            _require(source["pair_index"] >= UPDATES[first["deadline_update"]].pairs,
                     "missing mandatory primary rollout")
            todo = [dict(deepcopy(source), boot=True, training_limit=limit)]
            break
        path, signature, effective, fragment_sha = rows.pop(name)
        _require(effective.get("training_limit", limit) == limit, "wrong budget cut")
        c = dict(effective, boot=True, training_limit=limit)
        with np.load(path, allow_pickle=False) as z:
            _require(json.loads(str(z["case"])) == c and str(z["plan_hash"]) == fragment_sha,
                     "stale fragment registration")
            data = credit(z, w, v)
            steps = len(data["reward"])
            _require(0 < steps <= limit, "wrong physical budget")
            spent += steps
            ledger.append(dict(name=name, group=_group(c), sha256=signature,
                               effective_sha256=fragment_sha, fault=str(z["fault"]),
                               steps=steps, reward=float(data["reward"].sum()),
                               early=int(z["rl_early"].sum()), options=len(z["rl_options"]),
                               budget_cut=bool(not str(z["fault"]) and steps < c["n"]+c["tail"])))
        # Transport paths can differ between fragments. All actual bytes were
        # checked above, so pairing uses the same logical parent name.
        batch.append((dict(c, robust=dict(c["robust"], path="parent.npz")), data))
    _require(not rows, "extra or out-of-order reserve acquisition")
    if spent < budget and not todo:
        raise RuntimeError("deadline signed reserve exhausted")
    return todo, batch, ledger, spent, w, v, updates, loader, writer, gradient


def reserve(plan, folders):
    """One next signed draw if protection cut a prior trajectory short."""
    folders = list(map(Path, folders))
    _require(bool(folders), "empty mixed acquisition")
    return _acquired(plan, folders, folders[0]/"parent.npz")[0]


def _fit(plan, parent, folders):
    pending, batch, ledger, spent, w, v, updates, loader, writer, gradient = _acquired(
        plan, folders, Path(parent))
    first = plan[0]
    _require(not pending and spent == first["train_budget"], "budget requires another reserve")
    after, value, stats = gradient(batch, w, v)
    _require(np.all(stats[[1, 2], 0] > 0) and np.all(stats[:, 3] <= .0242+1.e-10),
             "missing trainable channel or excessive KL")
    generation = updates+1
    name = f"{first['branch']}-v{generation}.npz"
    report = dict(branch=first["branch"], generation=generation, steps=spent, trajectories=ledger,
                  plan_sha256=digest(plan), from_sha256=first["train_parent"]["sha256"],
                  child=name, statistics=stats.tolist(), study_only=True, promote=False,
                  deployed=False, sealed=False)
    return after, value, report, loader, writer


def _verify(out, expected, w, v, loader):
    child = out/expected["child"]
    signature = _pin(child)
    aw, av, version = loader(child, signature)
    _require(version == expected["generation"], "changed child version")
    for actual, reference in ((aw, w), (av, v)):
        frozen = list(_training().policy.FROZEN)
        _require(actual[frozen].tobytes() == reference[frozen].tobytes(), "changed frozen channels")
        np.testing.assert_allclose(actual, reference, atol=2.e-10, rtol=2.e-10)
    return dict(expected, to_sha256=signature)


def replay(plan, parent, folders, out):
    """Recompute a CPU aggregate, reading only the signed fragments and result."""
    out = Path(out)
    w, v, report, loader, _ = _fit(plan, parent, folders)
    expected = _verify(out, report, w, v, loader)
    ledger = out/(report["branch"]+".json")
    saved = _read(ledger)
    receipt = _read(out/"receipt.json")
    _require(receipt == dict(accepted=True, study_only=True, promote=False,
                            files={ledger.name: _pin(ledger), expected["child"]: expected["to_sha256"]}),
             "different aggregate receipt")
    np.testing.assert_allclose(saved["statistics"], expected["statistics"], atol=2.e-10, rtol=2.e-10)
    _require(dict(saved, statistics=expected["statistics"]) == expected, "different CPU ledger")
    return dict(expected, update_reproduced=True)


def _save(path, item):
    raw = json.dumps(item, sort_keys=True, allow_nan=False).encode()
    if path.exists():
        _require(_pin(path) == sha256(raw).hexdigest(), "different existing aggregate")
    else:
        temp = path.with_suffix(".partial")
        temp.write_bytes(raw)
        temp.replace(path)


def aggregate(plan, parent, folders, out):
    """Publish exactly one child. A retry reuses the same completed artifacts."""
    out = Path(out)
    w, v, report, loader, writer = _fit(plan, parent, folders)
    out.mkdir(exist_ok=True, parents=True)
    child = out/report["child"]
    if not child.exists():
        temp = child.with_suffix(".partial")
        writer(temp, w, v, report["generation"])
        temp.replace(child)
    result = _verify(out, report, w, v, loader)
    ledger = out/(report["branch"]+".json")
    _save(ledger, result)
    _save(out/"receipt.json", dict(accepted=True, study_only=True, promote=False,
                                  files={child.name: result["to_sha256"], ledger.name: _pin(ledger)}))
    return result
