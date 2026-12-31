"""Fixed-trace AQ02 audit. No simulation, training or policy changes."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_robust_reswing import Reswing


def mirror(q):
    result = q.reshape(-1, 3, 4)[:, :, [1, 0, 3, 2]]
    result[:, 0] *= -1
    return result.reshape(q.shape)


def replay(feedback, phases, clocks, reflected=False):
    c = Reswing()
    outputs = []
    for k, (row, phase, clock) in enumerate(zip(feedback, phases, clocks, strict=True)):
        u, rpy = row[:3], row[3:6]
        q, loads, feet = row[16:28], row[12:16], row[40:].reshape(4, 3)
        if reflected:
            u, rpy, q = u*[1, -1, -1], rpy*[-1, 1, -1], mirror(q)
            loads = loads[[1, 0, 3, 2]]
            feet = feet[[1, 0, 3, 2]]*[1, -1, 1]
        sample = SimpleNamespace(q=q[None], loads=loads[None], feet=feet[None], rpy=rpy[None])
        outputs.append(c.step(k, sample, u, phase, clock))
    return np.array(outputs), c.export()["reswing_log"]


def fk(q):
    hip, thigh, calf = q[2::4]
    shank = Rotation.from_euler("y", calf).apply([0., 0., -.213])
    leg = Rotation.from_euler("y", thigh).apply(shank + [0., 0., -.213])
    return Rotation.from_euler("x", hip).apply(leg + [0., .0955, 0.])


def torque(row, target, gain):
    q, dq = row[20:32].astype(np.float32), row[32:44].astype(np.float32)
    demand = (20*(target - q) - .5*dq)*gain
    lo = np.clip(23.5*(-1 - dq/30), -23.5, 0)
    hi = np.clip(23.5*(1 - dq/30), 0, 23.5)
    return np.clip(demand, lo, hi).reshape(3, 4).T.ravel()


def audit(raw):
    args = raw["robust_feedback"], raw["robust_phase"], raw["rl_clock"]
    out, log = replay(*args)
    other, _ = replay(*args, reflected=True)
    np.testing.assert_array_equal(mirror(out), other)
    np.testing.assert_array_equal(out[1::2], out[0:len(out)-1:2])
    if abs(out).max() > .01 or (out[:, [0, 1, 3, 4, 5, 7, 8, 9, 11]] != 0.).any():
        raise ValueError("Outside the rear-left correction subspace")

    # Only after replay, compare with the original motor and plant recordings.
    feedback = args[0]
    case = json.loads(str(raw["case"]))
    start = case["n"]
    rows, targets, writes = raw["rows"], raw["robust_targets"], raw["write"]
    if case["key"] != "AQ" or case["split"] != "train":
        raise ValueError("Expected a development AQ recording")
    delta = np.zeros(12)
    events = []
    for k, extra in enumerate(out):
        if not k % 2:
            request = np.clip(targets[k, 2:14] + extra, -.04, .04)
            delta = np.clip(request, delta-.01, delta+.01)
        np.testing.assert_allclose(delta - targets[k, 14:26], extra, atol=1.e-12, rtol=0.)
        if not extra.any():
            continue
        row = rows[k]
        if writes[k, 1] or row[12] > 1.e-6 or min(row[10], row[13]) <= 5.:
            raise ValueError("Recorded contact or non-force servo during proposed pulse")
        decision = k - k % 2
        pose = feedback[decision]
        q = pose[16:28]
        orientation = Rotation.from_euler("xyz", [*pose[3:5], 0.])
        dr = orientation.apply(fk(q+extra)-fk(q))*1.e3
        np.testing.assert_allclose(dr[[0, 2]], 0., atol=1.e-10)
        if dr[1] <= 0:
            raise ValueError("Correction points away from the last command")
        target = targets[k, 38:50]
        roll, pitch = np.deg2rad(row[4:6])
        current = Rotation.from_euler("xyz", [roll, pitch, 0.])
        projected = current.apply(fk(target + extra) - fk(target))*1.e3
        if projected[1] <= 0:
            raise ValueError("Reversed direction at the logged servo target")
        baseline = torque(row, target, case["gain"])
        np.testing.assert_allclose(baseline, writes[k, 7:], atol=1.e-5, rtol=0.)
        dtau = torque(row, target + extra, case["gain"]) - baseline
        if not np.any(dtau[6:9]) or np.any(dtau[np.r_[0:6, 9:12]]):
            raise ValueError("Incorrect torque projection")
        events.append(dict(tick=k, decision=decision, capture=int(args[2][decision, 1]),
                           gap_mm=float(log[decision, 7]*1.e3), actual_load_N=float(row[12]),
                           joint_rad=extra[2::4].tolist(), fk_mm=dr.tolist(),
                           projected_target_fk_mm=projected.tolist(),
                           predicted_torque_delta_Nm=dtau[6:9].tolist()))
    span = range(start, start+12)
    naive = [k for k in span if k % 2 == 0 and feedback[k, 14] <= 1.e-6]
    stale = [k for k in naive if rows[k:k+2, 12].max() > 5.]
    return dict(actual_unloaded=[k for k in span if rows[k, 12] <= 1.e-6],
                naive_even=naive, naive_loaded_over_5N=stale,
                mirror_error_rad=float(abs(mirror(out)-other).max()),
                max_rad=float(abs(out).max()), events=events)


def evaluate(folder):
    evidence = json.loads((folder/"checks/brake.json").read_text())
    records = {d["sha256"]: d for d in evidence}
    results = []
    for path in sorted((folder/"results").glob("probe-*.npz")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        ref = records.pop(digest)
        with np.load(path, allow_pickle=False) as raw:
            result = audit(raw)
        results.append(dict(version=ref["version"], slot=ref["slot"], brake=ref["selected"],
                            sha256=digest, **result))
    expected = {(v, p, b) for v in (0, 1) for p in (0, 9, 42) for b in (0, 1)}
    if records or len(results) != 12 or {(r["version"], r["slot"], r["brake"])
                                         for r in results} != expected:
        raise ValueError("Missing or duplicate AQ02 evidence")
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(evaluate(parser.parse_args().folder), indent=2, allow_nan=False))
