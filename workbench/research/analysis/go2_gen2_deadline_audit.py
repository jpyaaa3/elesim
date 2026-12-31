"""Read-only reward audit and receipt-bound replay for the v5 Go2 study."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from ..experiments import go2_gen2_deadline_train as training
    from ..experiments.go2_gen2_deadline_contract import V10
    from ..support.go2_gen2_criteria import RANDOM
else:
    import go2_gen2_deadline_train as training
    from go2_gen2_deadline_contract import V10
    from go2_gen2_criteria import RANDOM


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def _check(path, digest):
    require(path.is_file() and not path.is_symlink() and pin(path) == digest,
            f"unverified evidence {path.name}")


def _read(path):
    return json.loads(path.read_bytes())


def _score(c, r, knee, targets, phases):
    clock = training.Tracking.for_case(c)
    return training.reward(r, knee, targets, horizon=c["n"]+c["tail"], fault=False,
                           placement_phases=phases, rules=RANDOM, window_credit=clock)


def _kinematic(r, v):
    """Change only measured planar displacement. No synthetic row is fit."""
    x = r.copy()
    yaw = np.r_[np.deg2rad(r[0, 6]), np.deg2rad(r[0, 6]) + np.cumsum(v[:, 2])*.01]
    angle = .5*(yaw[1:] + yaw[:-1])
    a, b = np.cos(angle), np.sin(angle)
    xy = np.column_stack((v[:, 0]*a - v[:, 1]*b, v[:, 0]*b + v[:, 1]*a))
    x[:, 6] = np.rad2deg(yaw)
    x[1:, 1:3] = r[0, 1:3] + np.cumsum(xy, axis=0)*.01
    x[1:, 14:16], x[1:, 19] = xy, v[:, 2]
    return x


def _verify_extra(r, switch, stop):
    # Independently integrate each 10 ms world displacement at mid-heading.
    expected = np.zeros(len(r)-1)
    axes = np.flatnonzero(r[switch, 56:]*r[switch-1, 56:] < 0.)
    require(len(axes), "missing direct reversal")
    for k in range(switch, stop):
        d = r[k+1]-r[k]
        turn = np.deg2rad((d[6]+180.) % 360. - 180.)
        angle = np.deg2rad(r[k, 6]) + turn*.5
        a, b = np.cos(angle), np.sin(angle)
        speed = (100*(a*d[1]+b*d[2]), 100*(a*d[2]-b*d[1]), 100*turn)
        for i in axes:
            ratio = speed[i]/r[k, 56+i]
            expected[k] -= (.04*max(0., min(-ratio, 1.))+.02*min(1., abs(1.-ratio)))/len(axes)
    delta = training.reversal_reward(r)
    np.testing.assert_allclose(delta, expected, rtol=0., atol=2.e-12)
    require(not delta[stop:].any() and not delta[:switch].any(), "out-of-window credit")
    return delta


def counterfactual(z):
    c, r = json.loads(str(z["case"])), z["rows"]
    n, switch = c["n"], c["switch"][0][0]
    end = min(n, switch+30)
    require(c["tail"] == 300 and len(r) == n+301 and not str(z["fault"])
            and np.array_equal(r[:, 0], np.arange(len(r))) and z["boot"]
            and not len(z["attempts"]) and not z["prep"].any()
            and (z["write"][:, 0] == 1).all() and not z["write"][:, 2:7].any(),
            "incomplete or assisted archive")
    before, after = np.asarray(c["cmd"]), np.asarray(c["switch"][0][1])
    require(np.all(r[:switch, 56:] == before) and np.all(r[switch:n, 56:] == after)
            and not r[n:, 56:].any(), "archive command mismatch")
    require(str(z["rl_checkpoint"]) == V10[int(c["name"][2:8])] and z["rl_updates"] == 10,
            "different frozen parent")
    delta = _verify_extra(r, switch, end)
    indices = z["rl_options"][:, 0].astype(int)
    suffix = np.cumsum(delta[::-1])[::-1][indices]
    require(not suffix[indices >= end].any(), "past loss charged after reversal")
    motion = training.speeds(r)
    mask = before*after < 0.
    rows = {}
    for name, ratio in (("target", 1.), ("zero", 0.), ("opposite", -1.)):
        v = motion.copy()
        v[switch:end, mask] = ratio*after[mask]
        rows[name] = _kinematic(r, v)
    isolated = {name: float(_verify_extra(x, switch, end).sum()) for name, x in rows.items()}
    np.testing.assert_allclose(list(isolated.values()), np.array([0., -.02, -.06])*(end-switch),
                               atol=1.e-10, rtol=0.)
    report = dict(key=c["key"], seed=int(c["name"][2:8]), ticks=end-switch,
                  later_options=int((indices >= end).sum()), extra=float(delta.sum()),
                  isolated=isolated, full_window=n-switch >= 50)
    if not report["full_window"]:
        # AQ 280 ms is diagnostic only. Do not construct a 500 ms reward window.
        return report
    knee, targets, phases = z["knee_z"], z["robust_targets"], z["robust_phase"]
    still = _kinematic(r, np.zeros_like(motion))
    still[:, 44:56] = r[0, 44:56]
    drag = r.copy()
    drag[:, 44:56] = (r[0, 44:56].reshape(4, 3) + r[:, None, 1:4]-r[0, 1:4]).reshape(-1, 12)
    v = motion.copy()
    v[switch:n, mask] = before[mask]
    ignore = _kinematic(r, v)
    scenarios = dict(actual=r, still=still, drag=drag, ignore=ignore)
    scores = {}
    for name, sample in scenarios.items():
        t = targets if name != "still" else np.zeros_like(targets)
        base = _score(c, sample, knee, t, phases)
        extra = _verify_extra(sample, switch, end)
        scores[name] = dict(previous=float(base.sum()), revised=float((base+extra).sum()))
    for other in ("still", "drag", "ignore"):
        require(scores["actual"]["revised"] > scores[other]["revised"],
                f"{other} outscored archived motion")
    report["scores"] = scores
    return report


def archive(root):
    records = []
    for job, table in (("diag961overlap", "v2-proof962/overlap.json"),
                       ("turn965control", "v2-turn965/control.json")):
        trials = root/("jobs-"+job)/"optimized/work/trials"
        pins = _read(trials/"receipt.json")["files"]
        selected = _read(root/table)["rows"]
        require(set(pins) == {name+".npz" for name in selected}, "different archive panel")
        for name, record in sorted(selected.items()):
            path = trials/"results"/(name+".npz")
            require(pins[path.name] == record["sha256"], "different archive receipts")
            _check(path, pins[path.name])
            with np.load(path, allow_pickle=False) as z:
                require(json.loads(str(z["case"]))["name"] == name, "case name mismatch")
                records.append(dict(counterfactual(z), sha256=pins[path.name]))
    require(len(records) == 8 and {(d["seed"], d["key"]) for d in records} ==
            {(s, k) for s in V10 for k in ("AQ", "AE", "DQ", "DE")}, "missing archive cells")
    return dict(records=records, full_scores=sum(d["full_window"] for d in records),
                counterfactuals="kinematic only", used_for_update=False)


def _same_credit(path, data):
    with np.load(path, allow_pickle=False) as stored:
        require(set(stored.files) == set(data), "changed credit fields")
        for k, value in data.items():
            if np.asarray(value).dtype.kind == "f":
                np.testing.assert_allclose(stored[k], value, rtol=2.e-12, atol=2.e-11, err_msg=k)
            else:
                np.testing.assert_array_equal(stored[k], value, err_msg=k)


def replay(folder, plan, parent):
    """Recompute the registered update without running a simulator or fitting old data."""
    original = _read(plan)
    loader, _, credit, update = training.register(original)
    first = original[0]
    tag, budget = first["branch"], first["train_budget"]
    before = first["train_parent"]["sha256"]
    _check(parent, before)
    _check(folder/"parent.npz", before)
    w, v, previous = loader(parent, before)
    require(previous == first["train_parent"]["updates"], "different parent generation")
    effective_path = folder/"effective.json"
    effective, digest = _read(effective_path), pin(effective_path)
    training.validate_batch(effective)
    require(len(original) == len(effective), "different signed trial count")
    for intended, actual in zip(original, effective):
        bound = dict(intended["robust"], path=actual["robust"]["path"], sha256=before)
        require(dict(intended, robust=bound) == actual, "different bound worker inputs")
    result = folder/"results"
    ledger, = _read(result/(tag+".json"))
    require(ledger["batch"] == 0 and ledger["plan_hash"] == digest and ledger["steps"] == budget
            and ledger["from_sha256"] == before, "different registered ledger")
    receipt = _read(folder/"receipt.json")
    require(receipt["accepted"] is True, "missing acquisition receipt")
    pins = receipt["files"]
    seen, batch, spent, early, active = set(), [], 0, 0, np.zeros(2, dtype=int)
    for source in effective:
        if spent == budget:
            break
        limit = min(budget-spent, source["n"]+source["tail"])
        c = dict(source, boot=True, training_limit=limit)
        index = len(batch)
        row = ledger["trajectories"][index]
        require(row["name"] == c["name"], "different trajectory order")
        traj = result/(c["name"]+".npz")
        labels = result/(c["name"]+".credit.npz")
        for path in (traj, labels):
            _check(path, pins[path.name])
            seen.add(path.name)
        with np.load(traj, allow_pickle=False) as z:
            require(json.loads(str(z["case"])) == c and str(z["plan_hash"]) == digest,
                    "trajectory plan mismatch")
            data = credit(z, w, v)
            _same_credit(labels, data)
            count = len(data["reward"])
            require(row["steps"] == count and row["sha256"] == pins[traj.name]
                    and row["options"] == len(z["rl_options"]) and row["fault"] == str(z["fault"])
                    and row["budget_cut"] == (not str(z["fault"]) and count < c["n"]+c["tail"])
                    and abs(row["reward"]-data["reward"].sum()) < 1.e-9, "ledger sample mismatch")
            early += int(z["rl_early"].sum())
            active += [(z["rl_options"][:, 1] == i).sum() for i in training.policy.ACTIVE]
        spent += count
        batch.append((c, data))
    require(len(ledger["trajectories"]) == len(batch) and spent == budget,
            "unverified or incomplete update")
    child = result/f"{tag}-v{previous+1}.npz"
    seen.add(child.name)
    require(set(pins) == seen and ledger["to_sha256"] == pins[child.name], "wrong update inventory")
    _check(child, pins[child.name])
    saved, baseline, generation = loader(child, pins[child.name])
    expected, critic, stats = update(batch, w, v)
    require(generation == previous+1, "wrong child generation")
    frozen = list(training.policy.FROZEN)
    require(saved[frozen].tobytes() == w[frozen].tobytes()
            and baseline[frozen].tobytes() == v[frozen].tobytes(), "nonselected row changed")
    require(np.array_equal(stats[[1, 2], 0], active) and (active > 0).all()
            and (stats[:, 3] <= .0242+1.e-10).all(), "missing channel or excessive mean KL")
    for a, b in ((expected, saved), (critic, baseline), (stats, ledger["statistics"])):
        np.testing.assert_allclose(a, b, atol=2.e-10, rtol=2.e-10)
    return dict(branch=tag, steps=spent, trajectories=len(batch), generation=generation,
                early=early, active=active.tolist(), kl=stats[[1, 2], 3].tolist(),
                plan_sha256=pin(plan), effective_sha256=digest, before=before, after=pins[child.name],
                frozen_rows_unchanged=True, update_reproduced=True)


def main():
    parser = argparse.ArgumentParser()
    job = parser.add_mutually_exclusive_group(required=True)
    job.add_argument("--archive", type=Path)
    job.add_argument("--training", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    if args.archive:
        report = archive(args.archive)
    else:
        if not args.plan or not args.parent:
            parser.error("--training requires --plan and --parent")
        report = replay(args.training, args.plan, args.parent)
    print(json.dumps(dict(report, ok=True, study_only=True, promote=False, deployed=False,
                          sealed=False), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
