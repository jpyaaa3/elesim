"""Register and replay the paired public lateral support intervention."""
from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_registry import checked_path, fingerprint, read, require
from .go2_robust_acceptance_trials import rescore
from .go2_robust_phase_intervention import XC_PLAN, XC_SCORES, XC_ROLES
from .go2_robust_training_audit import delivered, replay
from ..experiments.go2_robust_control import LEG_ORDER
from ..experiments.go2_robust_swing_brake import SwingBrake


def plan(root):
    base = root/"xe01"
    original = read(checked_path(base, "plans/xe01.json", XC_PLAN))
    cases = []
    orders = list(permutations((0, 1, -1)))
    for index in (0, 1, 3):
        parents = [r for r in original if r["name"].startswith(f"xe01-{index}-")]
        require(len(parents) == 3, "missing XC comparison")
        for mirror in (False, True):
            for row in parents:
                spec = row["robust"]
                checked_path(base, "plans/"+Path(spec["path"]).name, spec["sha256"])
                require(row["split"] == "development" and row["command_history"]
                        and row["guarded_landing"] and row["key"] in ("AQ", "DE")
                        and row["reflect_current"] and not row.get("switch")
                        and not row.get("cmd"), "unexpected command history")
                key = {"AQ": "DE", "DE": "AQ"}[row["key"]] if mirror else row["key"]
                # The original domain computes the push direction from Q/E.
                prefix = row["name"]+("--mirror" if mirror else "--original")
                for sign in orders[len(cases)//3 % len(orders)]:
                    tag = {0: "base", 1: "brake", -1: "reverse"}[sign]
                    cases.append(dict(row, name=prefix+"--"+tag, key=key,
                                      reflect=key == "DE", swing_brake=sign))
    return cases


def verify_wrench(obs, previous, age, position, sign, offset):
    """Invert joint offsets using the derivative of the measured foot positions."""
    q = obs[16:28].reshape(3, 4)
    # Complex-step derivatives of forward kinematics, independent of the
    # controller's analytic transpose Jacobian.
    hip, thigh, calf = (q[:, :, None]+1e-20j*np.eye(3)[:, None, :])
    side = np.array([1, -1, 1, -1])[:, None]*.0955
    depth = .213*(np.cos(thigh)+np.cos(thigh+calf))
    xyz = np.stack((np.array([1, 1, -1, -1])[:, None]*.1934
                    -.213*(np.sin(thigh)+np.sin(thigh+calf)),
                    side*np.cos(hip)+depth*np.sin(hip),
                    side*np.sin(hip)-depth*np.cos(hip)), axis=1)
    jac = xyz.imag/1e-20
    tau = (90. if position else 20.)*offset.reshape(3, 4).T
    forces = np.linalg.solve(jac.transpose(0, 2, 1), tau[..., None])[..., 0]
    horizontal = Rotation.from_euler("xyz", obs[3:6]).apply(forces)
    aligned = Rotation.from_euler("z", -obs[5]).apply(horizontal)
    vy = obs[7]*np.cos(obs[5])-obs[6]*np.sin(obs[5])
    shear = aligned[:, 1]
    projected = obs[12:16]+age*np.minimum(0., obs[12:16]-previous[12:16])
    budget = .06*np.maximum(0., np.minimum(previous[12:16], projected)-5.)
    require(np.max(abs(aligned[:, [0, 2]])) < 1.e-6 and
            np.all(abs(shear) <= budget+1.e-6) and abs(shear.sum()) <= 5.+1.e-6
            and np.all(shear*sign*vy >= -1.e-8) and sign*vy*shear.sum() > 0
            and abs(xyz[:, 0, 0].real @ shear) < 1.e-6, "incorrect support wrench")


def replay_support(z, case, weights):
    """Reconstruct the pre-PD base addition from the delivered history."""
    sign = case["swing_brake"]
    worker = SwingBrake(dict(case["robust"], path=str(weights)), None,
                        intervention=None, sign=sign)
    worker.actor.clocks = z["rl_clock"]
    log = z["swing_brake_log"]
    targets = z["robust_targets"]
    require(log.shape == (len(targets), 24) and np.isfinite(log).all(), "bad support trace")
    offset = log[:, 12:]
    require(abs(offset).max() <= .0090000001 and
            all(abs(offset[d:]-offset[:-d]).max(initial=0.) <= .0100000001 for d in (1, 2)),
            "support limit")
    position = targets[:, 1].astype(bool)
    applied = np.where(position[:, None], offset[:, LEG_ORDER], offset)
    np.testing.assert_allclose(log[:, :12]+applied, targets[:, 26:38], atol=1e-12, rtol=0)
    active = np.flatnonzero(offset.any(1))
    for k, obs in enumerate(z["robust_feedback"]):
        sample = SimpleNamespace(q=obs[None, 16:28], rpy=obs[None, 3:6],
                                 world_velocity=obs[None, 6:9], loads=obs[None, 12:16],
                                 rot=Rotation.from_euler("xyz", obs[None, 3:6]).inv())
        expected = worker._support(k, sample, obs[:3], z["robust_phase"][k], position[k])
        worker.feedback.append(obs)
        worker.trace.append(log[k])
        if expected is None:
            require(not offset[k].any(), "unconfirmed support")
        else:
            np.testing.assert_allclose(offset[k], expected, atol=1e-8, rtol=1e-7)
        if offset[k].any():
            verify_wrench(obs, z["robust_feedback"][k-1], k-z["rl_clock"][k, 1],
                          position[k], sign, offset[k])
    return dict(first=int(active[0]) if active.size else None,
                last=int(active[-1]) if active.size else None, ticks=int(active.size),
                peak_rad=float(abs(offset).max()))


def paired_effect(base, raw, first):
    # This is a fixed base correction. The learned residual and its inputs
    # must agree until the first motor divergence.
    effect = contrast(base, raw, role="swing_brake")
    tick = effect["first_write"]
    if tick is None:
        for field in ("rows", "stages", "write", "fault"):
            np.testing.assert_array_equal(base[field], raw[field])
    else:
        require(first is not None and tick >= first and
                (effect["first_response"] is None or effect["first_response"] > tick),
                "state or motor changed before support")
        for field in ("robust_feedback", "robust_policy_raw", "rl_sensors", "robust_phase"):
            np.testing.assert_array_equal(base[field][:tick+1], raw[field][:tick+1])
        np.testing.assert_array_equal(base["robust_targets"][:tick+1, :26],
                                      raw["robust_targets"][:tick+1, :26])
        np.testing.assert_array_equal(base["swing_brake_log"][:tick+1, :12],
                                      raw["swing_brake_log"][:tick+1, :12])
        require(raw["swing_brake_log"][tick, 12:].any(), "no support at motor change")
    return effect


def metrics(z, n):
    rows = z["rows"]
    events = [int(row[0]) for row in z["landing_log"]
              if row[4] == 1 and int(row[5]).bit_count() == 1 and row[7]]
    side = np.sign(rows[0, 57])
    theta = np.deg2rad(rows[:, 6])
    speed = side*(np.cos(theta)*rows[:, 15]-np.sin(theta)*rows[:, 14])
    return dict(second_lift=events[0] if events else None,
                lateral_at_lift=float(speed[events[0]]) if events else None,
                lateral_mps={str(t): float(speed[n+t]) if n+t < len(rows) else None
                             for t in (0, 25, 35, 45)})


def audit(folder):
    root = folder.parent
    expected = plan(root)
    path = folder/"plans"/(folder.name+".json")
    require(read(path) == expected, "changed intervention roster")
    sha = fingerprint(path)
    source = root/"xe01"
    scores = read(checked_path(source, "checks/assessment.json", XC_SCORES))["rows"]
    refs = {(r["condition"], r["role"]): r for r in scores}
    ref = "src/home_gait/loaded_stand.npz"
    with np.load(checked_path(folder, ref, fingerprint(source/ref)), allow_pickle=False) as z:
        stand = dict(z)
    output = []
    for i in range(0, len(expected), 3):
        runs, records = {}, {}
        for case in expected[i:i+3]:
            name = case["name"]
            parent, direction, tag = name.split("--")
            _, index, actor = parent.split("-")
            role = "off" if actor == "off" else XC_ROLES[actor]
            weights = checked_path(folder, "plans/"+Path(case["robust"]["path"]).name,
                                   case["robust"]["sha256"])
            trial = folder/"results"/(name+".npz")
            with np.load(trial, allow_pickle=False) as z:
                raw = dict(z)
            require(json.loads(str(raw["case"])) == case and str(raw["plan_hash"]) == sha,
                    "wrong trial registration")
            delivered(raw, case)
            error = replay(raw, case, weights, stand["feet"])
            support = replay_support(raw, case, weights)
            motion = rescore(trial, case, stand, role)
            require(motion["independent"] and motion["solver_free"], "solver dependence")
            if direction == "original" and tag == "base":
                original = checked_path(source, "results/"+parent+".npz", refs[index, role]["sha256"])
                with np.load(original, allow_pickle=False) as old:
                    for field in ("rows", "write", "stages", "landing_log", "robust_targets", "fault"):
                        np.testing.assert_array_equal(raw[field], old[field])
            runs[tag] = raw
            records[tag] = dict(name=name, role=role, sha256=fingerprint(trial), replay=error,
                                support=support, score=motion, **metrics(raw, case["n"]))
        for tag in ("brake", "reverse"):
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
    (folder/"checks/swing_brake.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    for r in rows:
        s = r["score"]
        print(r["name"], r["support"]["ticks"], r.get("effect", {}).get("first_write"),
              r["lateral_mps"]["45"], s["roll"], s.get("final_hold"), s["status"], s["reason"])
