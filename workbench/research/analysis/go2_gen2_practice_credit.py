"""Reproduce one signed phase790 v10 practice update from collected physics.

The caller verifies the worker bundle and arm delivery separately. The
registered surface curriculum is never changed, and practice cannot promote.
"""
import argparse
import json
from pathlib import Path
from types import FunctionType

import numpy as np

from .go2_compound_score import commanded, solver_audit
from .go2_gen2_partial_training import _hold_loss
from .go2_gen2_screen import GPU, NATIVE, STAND, STAND_FILE, replay, verify
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, parse, read, require
from .go2_robust_acceptance_trials import audit_targets
from ..experiments import go2_gen2_credit_clock as clock
from ..experiments.go2_gen2_actor import read as checkpoint
from ..experiments.go2_robust_train import _option_credit, gradient
from ..support import go2_gen2_practical_grip as grip


def _reward_function(phase790, parent):
    """Bind only this function's contract, like the private practice worker.

    The public contract maps v10 to reversal. Reuse its exact reward code
    with a private globals dictionary so simultaneous official audits keep
    their original contract. The archive may replace only an absent mount.
    """
    def contract(c):
        return grip.practical_clock(c, clock.criteria(c), phase790=phase790, replay_parent=parent)

    fn = clock.training_reward
    return FunctionType(fn.__code__, dict(fn.__globals__, contract=contract), fn.__name__)


def _history(z, case, record):
    rows, w, times = z["rows"], z["write"], z["ms"]
    n, fault = len(w), str(z["fault"])
    horizon, limit = case["n"]+case["tail"], case["training_limit"]
    cut = not fault and n < horizon
    require(type(record["steps"]) is int and n == record["steps"] and 0 < n <= limit <= horizon
            and fault == record["fault"] and record["budget_cut"] is cut
            and (n > case["n"] if fault else n == limit)
            and rows.shape == (n+1, 59) and w.shape == (n, 19) and times.shape == (n, 5)
            and all(np.isfinite(a).all() for a in (rows, w, times)) and (times >= 0.).all()
            and np.array_equal(rows[:, 0], np.arange(n+1))
            and np.array_equal(rows[:, 56:], commanded(case, n))
            and np.isin(w[:, 1], [0., 1.]).all() and all(solver_audit(z, case, w)),
            "unverified practice clock or motor ownership")
    # As in prefix_clock, only a measured first protection after release
    # authorizes reserve use. A budget cut has no protection penalty.
    envelope = (rows[:, 3] < .20) | (np.abs(np.deg2rad(rows[:, 4:6])).max(1) > .55)
    lost = np.zeros(n+1, dtype=bool)
    if n >= 9:
        lost[9:] = np.lib.stride_tricks.sliding_window_view(rows[:, 10:14].sum(1) < 1., 10).all(1)
    expected = "lost_support" if lost[-1] else "body_envelope" if envelope[-1] else ""
    stages = z["stages"]
    require(stages.shape == (n+1,), "missing practice phases")
    if np.any((stages[:-1] == "hold") & (rows[:-1, 10:14].min(1) <= 5.)):
        require(not expected, "ambiguous practice protection")
        _hold_loss(z, case["n"])
        expected = "unloaded_stand"
    require(not (lost | envelope)[:-1].any() and expected == fault, "unexplained practice protection")
    return fault, cut


def _equal(actual, expected, field):
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape and a.dtype.kind == b.dtype.kind and np.isfinite(a).all()
            and np.allclose(a, b, rtol=1.e-9, atol=1.e-10), "different practice "+field)


def _episode(z, credit, case, record, plan_hash, parent, before, feet, reward):
    require(digest(parse(str(z["case"]))) == digest(case) and str(z["plan_hash"]) == plan_hash
            and str(z["rl_checkpoint"]) == case["train_parent"]["sha256"]
            and z["rl_updates"].item() == before[2] and record["options"] == len(z["rl_options"])
            and not {"g2_impact_pose", "g2_onset_poses"} & set(z.files), "wrong practice trajectory")
    fault, cut = _history(z, case, record)
    applied = audit_targets(z, case, "on")
    # Reconstruct the actor decisions, signed draws, slew and final writes
    # before using the recorded features to compute Monte Carlo credit.
    replay(z, parent, feet)
    rows = z["rows"]
    ticks = reward(case, rows, z["knee_z"], z["robust_targets"], z["robust_phase"], fault, cut)
    data = _option_credit(case, z, *before[:2], ticks, fault, cut)
    require(set(credit.files) == set(data), "missing or extra practice credit")
    for field, value in data.items():
        _equal(credit[field], value, field)
    _equal(record["reward"], float(ticks.sum()), "ledger reward")
    return data, applied["effective_ticks"], (rows[:, 1:20], z["write"][:, 7:])


def _pair(positive, negative):
    a, wa = positive
    b, wb = negative
    end = min(len(wa), len(wb))
    changed = np.flatnonzero((wa[:end] != wb[:end]).any(axis=1))
    require(np.array_equal(a[0], b[0]), "unpaired initial practice state")
    if not len(changed):
        return False
    first = int(changed[0])
    require(np.array_equal(a[:first+1], b[:first+1]), "response before changed practice write")
    return not np.array_equal(a[first+1:end+1], b[first+1:end+1])


def inspect(job, plan, *, phase790=None):
    """Verify one optimized job against the original pre-initialize plan."""
    job, plan = Path(job), Path(plan)
    meta = verify(job)
    cases = read(plan)
    grip.verify_batch(cases, phase790=phase790)
    tag, budget = cases[0]["branch"], grip.BUDGET
    pin = grip.V10[tag]
    work = job/"work/trials"
    out = work/"results"
    require(meta["complete"] and meta["accepted"] and meta["executor"]["gpu_uuid"] == GPU
            and meta["inputs"]["cases"]["."]["sha256"] == fingerprint(plan)
            and meta["inputs"]["parent"]["."]["sha256"] == pin
            and NATIVE in read(work/"engine.json").values()
            and fingerprint(STAND_FILE) == STAND, "different practice inputs or device")
    parent = checked_path(work, "parent.npz", pin)
    before = checkpoint(parent, pin)
    require(before[2] == cases[0]["train_parent"]["updates"], "wrong practice parent version")
    with np.load(STAND_FILE, allow_pickle=False) as z:
        feet = z["feet"]
    for c in cases:
        c["robust"].update(path="/bench/run/trials/parent.npz", sha256=pin)
    effective = work/"effective.json"
    require(digest(cases) == digest(read(effective)), "changed effective practice plan")
    ledger = read(out/(tag+".json"))
    require(len(ledger) == 1, "expected exactly one practice update")
    entry = ledger[0]
    records = entry["trajectories"]
    require(entry["batch"] == 0 and entry["steps"] == budget and entry["from_sha256"] == pin
            and entry["plan_hash"] == fingerprint(effective)
            and 16 <= len(records) <= len(cases), "different practice ledger")
    receipt = read(work/"receipt.json")
    files = receipt["files"]
    child = f"{tag}-v{before[2]+1}.npz"
    names = {c["name"]+ext for c in cases[:len(records)] for ext in (".npz", ".credit.npz")}
    require(receipt["accepted"] is True and names | {child} == set(files) == {p.name for p in out.glob("*.npz")}
            and files[child] == entry["to_sha256"], "wrong practice receipt")
    reward = _reward_function(phase790, parent)
    batch, interruptions = [], {}
    spent = active = pairs = unused = reserve = 0
    for i, record in enumerate(records):
        c = cases[i]
        name, horizon = c["name"], c["n"]+c["tail"]
        require(record["name"] == name and record["sha256"] == files[name+".npz"],
                "different signed trajectory order")
        trial = dict(c, boot=True, training_limit=min(budget-spent, horizon))
        raw = checked_path(out, name+".npz", record["sha256"])
        credit = checked_path(out, name+".credit.npz", files[name+".credit.npz"])
        with np.load(raw, allow_pickle=False) as z, np.load(credit, allow_pickle=False) as stored:
            data, count, effect = _episode(z, stored, trial, record, entry["plan_hash"],
                                           parent, before, feet, reward)
        if i % 2:
            pairs += int(_pair(positive, effect))
        else:
            positive = effect
        steps = len(data["reward"])
        if i >= 16:
            reserve += steps
        elif record["fault"]:
            unused += horizon-steps
        if record["fault"] or record["budget_cut"]:
            interruptions[name] = dict(ticks=steps, reason=record["fault"] or "budget_cut")
        spent += steps
        active += count
        batch.append((trial, data))
    require(spent == budget and unused == reserve and active and pairs, "unbalanced or ineffective practice")
    w, v, stats = gradient(batch, *before[:2])
    after = checkpoint(checked_path(out, child, entry["to_sha256"]), entry["to_sha256"])
    require(after[2] == before[2]+1, "wrong practice update number")
    _equal(stats, entry["statistics"], "gradient statistics")
    _equal(w, after[0], "actor")
    _equal(v, after[1], "critic")
    return dict(branch=tag, update=after[2], parent=pin, output=entry["to_sha256"],
                steps=spent, episodes=len(batch), reserve_ticks=reserve, interruptions=interruptions,
                effective=active, changed_pairs=pairs, statistics=stats.tolist(),
                actor_change=float(np.linalg.norm(w-before[0])), critic_change=float(np.linalg.norm(v-before[1])),
                training_only=True, promote=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--phase790", type=Path)
    print(json.dumps(inspect(**vars(parser.parse_args())), sort_keys=True, allow_nan=False))
