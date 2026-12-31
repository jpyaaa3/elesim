"""Public WE deceleration diagnostic with opposite sign and mirrored command."""
from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_swing_brake import paired_effect
from .go2_robust_training_audit import replay
from .go2_robust_training_sensors import _check
from ..experiments.go2_robust_reserve_cases import _hashes
from ..experiments.go2_robust_tripod_order import margins

PLAN = "ca1dbf6c4a06f223a98d83e0c1a7b7ad293a6444908258e4b23fdc629c8fc380"
SCORES = "6c94103ffc6f8985fb1f800a77430cb9b2172574506ed36728610846716fc649"
WE = "domain-3-WE-active"


def plan(root):
    source = root/"xf03"
    original = read(checked_path(source, "plans/xf03.json", PLAN))
    parents = [r for r in original if r["condition"] == WE]
    require(sorted(r["name"] for r in parents) == [WE+"--"+r for r in ("dr","nominal","off")],
            "incomplete comparison")
    orders = iter(permutations((0, 1, -1)))
    cases = []
    for key in ("WE", "WQ"):
        for row in parents:
            actor = row["robust"]
            checked_path(source, "plans/"+Path(actor["path"]).name, actor["sha256"])
            require(row["split"] == "development" and row["key"] == "WE"
                    and row["cmd"] == [.8, 0., -.8] and not row["switch"]
                    and not row["events"] and row["impact_decay"]
                    and all(row[k] == v for k,v in _hashes(row).items()), "bad parent")
            cmd = [.8, 0., -.8 if key == "WE" else .8]
            condition = WE if key == "WE" else "pitch-WQ-mirror"
            windows = [dict(w, cmd=cmd) if "cmd" in w else w for w in row["windows"]]
            mirrored = dict(row, key=key, id=condition, condition=condition, cmd=cmd, windows=windows)
            mirrored.update(_hashes(mirrored))
            require(mirrored["environment_hash"] == row["environment_hash"], "changed physics")
            for sign in next(orders):
                suffix = {0:"base", 1:"relief", -1:"reverse"}[sign]
                name = "pitch-"+key+"--"+row["name"].split("--")[1]+"--"+suffix
                cases.append(dict(mirrored, name=name, pitch_relief=sign))
    return cases


def expected_offset(z, t, sign):
    """Differentiate FK directly for one new command, using only delivered inputs."""
    obs = z["robust_feedback"][t-1:t+1]
    stamp = z["rl_clock"][t-1:t+1]
    if (not sign or not np.all(z["robust_phase"][t-1:t+1] == "decel")
            or z["robust_targets"][t, 1] or obs[1, :3].any()
            or not np.all(stamp[1]-stamp[0] == 1) or np.any(t-stamp[1] > 2)
            or np.any(stamp[1] > t) or obs[:, 12:14].min() <= 5. or obs[:, 14:16].max() > 5.
            or obs[:, 4].min() <= np.deg2rad(3.) or obs[:, 10].min() <= .20):
        return np.zeros(12)
    q = obs[1, 16:28].reshape(3, 4)[:, :2]
    hip, thigh, calf = q[:, :, None]+1e-20j*np.eye(3)[:, None, :]
    side = np.array([1, -1])[:, None]*.0955
    depth = .213*(np.cos(thigh)+np.cos(thigh+calf))
    xyz = np.stack((-.213*(np.sin(thigh)+np.sin(thigh+calf)),
                    side*np.cos(hip)+depth*np.sin(hip),
                    side*np.sin(hip)-depth*np.cos(hip)), axis=1)
    jac = xyz.imag/1e-20
    past, now = obs[:, 12:14]
    predicted = now + (t-stamp[1, 1])*(now-past)
    budget = .06*max(0., min(past.min(), predicted.min())-5.)
    effort = min(2., budget, 5.*(obs[1, 10]-.20))
    # Yaw cancels since the force is applied along the horizontal heading.
    force = Rotation.from_euler("xy", obs[1, 3:5]).inv().apply([-sign*effort, 0., 0.])
    raw = np.zeros((3, 4))
    raw[:, :2] = (force @ jac).T/20.
    dq = raw.ravel()
    last = z["pitch_relief_log"][max(0,t-2):t, 12:]
    allowed = np.minimum(.009, (.01+np.sign(dq)*last).min(axis=0))
    return dq*min(1., (allowed/np.maximum(1.e-12, abs(dq))).min())


def verify(z, sign):
    log = z["pitch_relief_log"]
    targets = z["robust_targets"]
    require(log.shape == (len(targets), 24) and np.isfinite(log).all(), "invalid log")
    offset = log[:, 12:]
    require(abs(offset).max() <= .0090000001 and
            all(abs(offset[d:]-offset[:-d]).max(initial=0.) <= .0100000001 for d in (1, 2)),
            "diagnostic authority")
    np.testing.assert_allclose(log[:, :12]+offset, targets[:, 26:38], atol=1e-12, rtol=0)
    active = np.flatnonzero(offset.any(1))
    expected = np.zeros_like(offset)
    for t in np.flatnonzero(z["robust_phase"] == "decel"):
        if t:
            expected[t] = expected_offset(z, t, sign)
    np.testing.assert_allclose(offset, expected, atol=1e-8, rtol=1e-7)
    return dict(first=int(active[0]) if active.size else None, ticks=active.tolist(),
                peak_rad=float(abs(offset).max()))


def capture(z, n):
    """Report drift and capture even if the second swing was never admitted."""
    r = z["rows"][n:]
    yaw = np.deg2rad(r[0,6])
    direction = np.array([np.cos(yaw), np.sin(yaw)])
    distance = 1000*(r[:,1:3]-r[0,1:3]) @ direction
    rear = (r[:32,12:14] <= 5.).all(axis=1)
    intervals = np.diff(np.flatnonzero(~np.r_[False, rear, False]))-1
    first = next((int(e[0])-n for e in z["landing_log"]
                  if e[4] == 1 and int(e[5]).bit_count() == 1 and e[7]), None)
    times = [t for t in (24, 40, 50, first) if t is not None and t < len(r)]
    readings = {}
    for t in times:
        a = r[t]
        feet = a[44:56].reshape(4,3)
        margin = margins(feet, a[1:4], a[14:17])
        h = np.deg2rad(a[6])
        readings[str(t)] = dict(speed_mps=float(a[14]*np.cos(h)+a[15]*np.sin(h)),
                                pitch_deg=float(a[5]), distance_mm=float(distance[t]),
                                loads_n=a[10:14].tolist(),
                                tripod_mm=[float(x*1000) if np.isfinite(x) else None for x in margin])
    return dict(second_lift=first, readings=readings, peak_forward_mm=float(distance.max()),
                pitch32_deg=float(abs(r[:32,5]).max()), rear_unloaded32=int(intervals.max(initial=0)))


def audit(folder):
    root = folder.parent
    source = root/"xf03"
    expected = plan(root)
    path = folder/"plans"/(folder.name+".json")
    require(read(path) == expected, "different intervention roster")
    sha = fingerprint(path)
    report = read(checked_path(source, "checks/domains.json", SCORES))
    refs, = [r["scores"] for r in report["rows"] if r["condition"] == WE]
    ref = "src/home_gait/loaded_stand.npz"
    with np.load(checked_path(folder, ref, fingerprint(source/ref)), allow_pickle=False) as z:
        stand = dict(z)
    output = []
    for i in range(0, len(expected), 3):
        runs, records = {}, {}
        for case in expected[i:i+3]:
            name = case["name"]
            direction, role, tag = name.split("--")
            weights = checked_path(folder, "plans/"+Path(case["robust"]["path"]).name,
                                   case["robust"]["sha256"])
            trial = folder/"results"/(name+".npz")
            with np.load(trial, allow_pickle=False) as z:
                raw = dict(z)
            require(str(raw["plan_hash"]) == sha, "wrong registration")
            info = _check(raw, dict(case, boot=True), learned=True, off=role=="off")
            err = replay(raw, case, weights, stand["feet"])
            support = verify(raw, case["pitch_relief"])
            motion = rescore(trial, case, stand, report["roles"][role])
            require(motion["independent"] and motion["solver_free"], "solver dependence")
            if direction == "pitch-WE" and tag == "base":
                old = checked_path(source, "results/"+WE+"--"+role+".npz", refs[role]["sha256"])
                with np.load(old, allow_pickle=False) as base:
                    for field in ("rows", "write", "stages", "landing_log", "robust_targets", "fault"):
                        np.testing.assert_array_equal(raw[field], base[field])
            # Reuse the common signed base intervention causality check.
            runs[tag] = dict(raw, swing_brake_log=raw["pitch_relief_log"])
            records[tag] = dict(name=name, role=role, sha256=fingerprint(trial), replay=err,
                                support=support, score=motion, sensors=info,
                                passed=motion["status"]=="PASS" and not info["issues"],
                                **capture(raw, case["n"]))
        for tag in ("relief", "reverse"):
            row = records[tag]
            for field in ("initial_hash", "environment_hash", "command_hash"):
                require(row["score"][field] == records["base"]["score"][field], "unmatched "+field)
            row["effect"] = paired_effect(runs["base"], runs[tag], row["support"]["first"])
        output.extend(records.values())
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows = audit(folder)
    (folder/"checks/pitch_relief.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    for r in rows:
        print(r["name"], r["support"]["ticks"], r["rear_unloaded32"], round(r["pitch32_deg"], 3),
              round(r["peak_forward_mm"], 1), r["score"].get("stable_tick"), r["passed"], r["score"]["reason"])
