"""Posture and motor replay for the second hind-contact research probe."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_rear_replay import mirror, projected_work, projection
from .go2_robust_training_audit import delivered
from ..experiments.go2_robust_rear_absorption import (
    MAX_FORCE_RATIO, MAX_REQUEST, RearAbsorption, RearProbe,
)
from ..experiments.go2_robust_control import RobustControl


_PLAN = "a24529b273de4db059d0483a88dc274ec3f6ec754bbb2eab526098e8c38d031e"


def _sample(row):
    rpy = row[None, 3:6]
    return SimpleNamespace(rpy=rpy, world_velocity=row[None, 6:9], omega=row[None, 9:12],
                           loads=row[None, 12:16], q=row[None, 16:28],
                           feet=row[40:].reshape(1, 4, 3))


def replay(feedback, phases, clocks, reflected=False):
    if reflected:
        feedback = feedback.copy()
        feedback[:, :12] *= [1,-1,-1, -1,1,-1, 1,-1,1, -1,1,-1]
        feedback[:, 12:16] = feedback[:, [13,12,15,14]]
        feedback[:, 16:28] = mirror(feedback[:, 16:28])
        feedback[:, 28:40] = mirror(feedback[:, 28:40])
        feet = feedback[:, 40:].reshape(-1, 4, 3)
        feet[:] = feet[:, [1,0,3,2]]*[1,-1,1]
        phases = [p[:-1]+("R" if p[-1] == "L" else "L") if p.startswith("place_")
                  else p for p in phases]
    c = RearAbsorption()
    out = [c.step(k, _sample(row), row[:3], phase, stamp)
           for k, (row, phase, stamp) in enumerate(zip(feedback, phases, clocks, strict=True))]
    return np.asarray(out), c.export()


def _check_wrench(fb, force, ticks):
    x, f = fb[ticks], force[ticks]
    ratio = np.linalg.norm(f, axis=2)/np.maximum(1.e-12, x[:, 12:16]-5.)
    require((ratio <= MAX_FORCE_RATIO+1.e-9).all(), "excess contact wrench")
    v = Rotation.from_euler("xyz", x[:, 3:6]).inv().apply(x[:, 6:9])
    hip, thigh, calf = x[:, 16:28].reshape(-1, 3, 4).transpose(1, 0, 2)
    low = Rotation.from_euler("y", calf.ravel()).apply([0., 0., -.213])
    leg = Rotation.from_euler("y", thigh.ravel()).apply(low + [0., 0., -.213])
    leg[:, 1] += .0955*np.tile([1., -1., 1., -1.], len(ticks))
    r = Rotation.from_euler("x", hip.ravel()).apply(leg).reshape(-1, 4, 3)
    r[:, :, 0] += [.1934, .1934, -.1934, -.1934]
    r[:, :, 1] += [.0465, -.0465, .0465, -.0465]
    drag = np.sum(v*f.sum(1)+x[:, 9:12]*np.cross(r, f).sum(1), axis=1)
    require((drag >= -1.e-10).all(), "positive nominal work")
    return float(ratio.max())


def _audit(z, original):
    args = z["robust_feedback"], z["robust_phase"], z["rl_clock"]
    extra, log = replay(*args)
    reflected, _ = replay(*args, reflected=True)
    np.testing.assert_array_equal(mirror(extra), reflected)
    np.testing.assert_array_equal(extra[1::2], extra[:len(extra)-1:2])
    require(abs(extra).max() <= MAX_REQUEST+1.e-12, "isolated request too large")
    fb, phases, clocks = args
    c = json.loads(str(z["case"]))
    n = c["n"]
    require(c["name"] == original["case"] and c["split"] == "train", "wrong source")
    stats = {k: original[k] for k in ("case","batch","sha256","command","status",
                                     "lost","first","final","release")}
    stats["mirror_error_rad"] = float(abs(mirror(extra)-reflected).max())
    if not extra.any():
        require("start" not in original, "lost descent")
        return stats
    target, writes, rows = z["robust_targets"], z["write"], z["rows"]
    diff = projection(target, extra)
    actual = target[:, 14:26]+diff
    take = np.flatnonzero(diff.any(1))
    active = abs(diff.reshape(-1, 3, 4)).max(1) > 1.e-12
    for leg, name in enumerate(("FL","FR","RL","RR")):
        require(not (active[:,leg] & (phases == "place_"+name)).any(), "swing toe correction")
    require(len(take) and take[0] == n+original["start"] and (writes[take, 1] == 1).all(),
            "changed descent or force mode")
    order = np.arange(12).reshape(3, 4).T.ravel()
    projected = target[take, 26:38] + actual[take][:, order]
    np.testing.assert_allclose(projected-writes[take, 7:], diff[take][:, order], atol=1.e-7)
    step = abs(np.diff(actual, axis=0, prepend=np.zeros((1, 12)))).max()
    require(abs(actual).max() <= .0400000001 and step <= .0100000001, "applied limit")
    decisions = np.flatnonzero(extra.any(1) & (np.arange(len(extra)) % 2 == 0))
    ratio = _check_wrench(fb, log["rear_force"], decisions)
    work = projected_work(rows[take], diff[take])
    load = rows[:-1, 10:14][active]
    stats.update(start=int(take[0]-n), end=int(take[-1]-n), ticks=len(take),
                 first_load_stamp=int(clocks[take[0], 1]-n), max_force_ratio=ratio,
                 peak_rad=float(abs(extra).max()), min_load_N=float(load.min()),
                 lost_contacts=int((load <= 5.).sum()), delayed_hold_alerts=int(log["rear_log"][:, -1].sum()),
                 projected_opposite=(take[work < -1.e-10]-n).tolist(),
                 projected_min_W=float(work.min()), projected_total_J=float(work.sum()/100.),
                 lost_covered=np.intersect1d(original["lost"], take-n).tolist(),
                 changed_by_bounds=int((abs(diff-extra).max(1)>1.e-12).sum()),
                 max_combined_rad=float(abs(actual).max()), max_combined_step_rad=float(step))
    return stats


def evaluate(root):
    trials = read(root/"ct02/checks/rear.json")["traces"]
    require(len(trials) == len({r["case"] for r in trials}) == 433, "wrong replay denominator")
    records = []
    for original in trials:
        require(original["batch"] in ("ct01", "ct02"), "unexpected source")
        path = checked_path(root/original["batch"], "results/"+original["case"]+".npz",
                            original["sha256"])
        with np.load(path, allow_pickle=False) as z:
            records.append(_audit(z, original))
    return dict(status=dict(Counter(row["status"] for row in records)), traces=records)


def reconstruct(raw, case, weights, ref):
    spec = dict(case["robust"], path=str(weights))
    control = RobustControl(spec, ref)
    control.actor = RearProbe(dict(case, robust=spec))
    for k, row in enumerate(raw["robust_feedback"]):
        arm = raw["rl_sensors"][k]
        control.actor.observe(k, int(arm[1]), arm[2:14].astype(np.float32),
                              arm[14:].astype(np.float32), stamps=raw["rl_clock"][k])
        s = _sample(row)
        s.rot = Rotation.from_euler("xyz", s.rpy).inv()
        s.dq = row[None, 28:40].astype(np.float32)
        s.q = s.q.astype(np.float32)
        s.world_velocity = s.world_velocity.astype(np.float32)
        s.loads = s.loads.astype(np.float32)
        control.target(k, s, row[:3], raw["robust_targets"][k, 26:38],
                       bool(raw["write"][k, 1]), raw["robust_phase"][k])
    return control.export()


def probe(folder, dry):
    """Audit the same 12 exposed pairs, with the original no-damping control."""
    plan = checked_path(folder, "plans/"+folder.name+".json", _PLAN)
    require(folder.name == "rd02" or (dry and folder.name == "rd01"), "unexpected probe folder")
    weights = folder/"plans/initial.npz"
    with np.load(folder/"src/home_gait/loaded_stand.npz", allow_pickle=False) as z:
        ref = dict(z)
    if folder.name == "rd02":
        source = Path(__file__).resolve().parents[1]/"experiments"
        for name in ("go2_robust_rear_absorption.py","go2_robust_rear_damping.py",
                     "go2_robust_rear_probe.py","go2_robust_control.py","go2_robust_context.py"):
            checked_path(folder, "src/"+name, fingerprint(source/name))
    cases = read(plan)
    expected = {r["case"]:r for r in read(folder.parent/"ct02/checks/rear.json")["traces"]}
    results = []
    for c in cases:
        key = c["name"].rsplit("-", 1)[0]
        prev = expected[key]
        src = checked_path(folder.parent/prev["batch"], "results/"+key+".npz", prev["sha256"])
        require(c["robust"]["sha256"] == fingerprint(weights), "initial weights")
        with np.load(src, allow_pickle=False) as z:
            old = dict(z)
        if dry:
            raw = old
        else:
            path = folder/"results"/(c["name"]+".npz")
            with np.load(path, allow_pickle=False) as z:
                raw = dict(z)
            require(json.loads(str(raw["case"])) == c and str(raw["plan_hash"]) == _PLAN,
                    "worker input mismatch")
        delivered(raw, c)
        check = reconstruct(raw, c, weights, ref["feet"])
        extra, log = replay(raw["robust_feedback"], raw["robust_phase"], raw["rl_clock"])
        for field, arr in log.items():
            if arr.dtype.kind in "US":
                np.testing.assert_array_equal(arr, check[field])
            else:
                np.testing.assert_allclose(arr, check[field], atol=1.e-9, rtol=1.e-9)
        np.testing.assert_allclose(check["rear_base"]+c["rear_probe"]*extra[::2],
                                   check["robust_policy_raw"][::2], atol=1.e-10, rtol=1.e-10)
        for field in ("rl_options","rl_index","rl_clock","robust_targets","robust_policy_raw",
                      "rear_base", *log):
            if dry and (field not in raw or (c["rear_probe"] and field.startswith("robust_"))):
                continue
            if check[field].dtype.kind in "US":
                np.testing.assert_array_equal(check[field], raw[field])
            else:
                np.testing.assert_allclose(check[field], raw[field], atol=1.e-9, rtol=1.e-9)
        t = int(np.flatnonzero(extra.any(axis=1))[0])
        require(t == c["n"]+prev["start"], "changed intervention onset")
        row = dict(name=c["name"], start=t, old_lost=prev["lost"], original=prev["sha256"])
        if not dry:
            if c["rear_probe"]:
                m = min(len(raw["write"]), len(old["write"]))
                diff = np.flatnonzero((raw["write"][:m, 7:] != old["write"][:m, 7:]).any(1))
                state = np.flatnonzero((raw["rows"][:m+1, 1:56] != old["rows"][:m+1, 1:56]).any(1))
                require(len(diff) and len(state) and diff[0] == t and state[0] == t+1,
                        "unconfirmed motor or state change")
            else:
                for field in ("rows","write","robust_targets","fault","stages"):
                    np.testing.assert_array_equal(raw[field], old[field])
            ready = raw["rows"][c["n"]+1:, 9].astype(bool)
            first = np.flatnonzero(ready)
            row.update(score=rescore(path, c, ref, "candidate"), sha256=fingerprint(path),
                       first=int(first[0]+1) if len(first) else None,
                       final=int(np.cumprod(ready[::-1]).sum()),
                       lost=(np.flatnonzero(np.maximum.accumulate(ready) & ~ready)+1).tolist())
        results.append(row)
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.folder) if args.replay else probe(args.folder, args.dry)
    print(json.dumps(result, indent=2, allow_nan=False))
