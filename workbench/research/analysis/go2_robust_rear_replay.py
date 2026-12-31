"""Replay the independent hind-landing basis on ct01 and ct02 training traces.

Only delivered streams enter the controller. The other fields are used for
offline checks after both passes. No dynamics are stepped by this analysis.
"""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_compound_audit import measured_stop
from .go2_compound_score import stance_excursion
from .go2_robust_acceptance_trials import reference
from ..experiments.go2_robust_rear_damping import RearDamping, _arms_and_jacobian


def mirror(q):
    result = q.reshape(-1, 3, 4)[:, :, [1, 0, 3, 2]]
    result[:, 0] *= -1
    return result.reshape(q.shape)


def replay(feedback, phases, clocks, reflected=False):
    c = RearDamping()
    if reflected:
        feedback = feedback.copy()
        feedback[:, :12] *= [1,-1,-1, -1,1,-1, 1,-1,1, -1,1,-1]
        feedback[:, 12:16] = feedback[:, [13, 12, 15, 14]]
        feedback[:, 16:28] = mirror(feedback[:, 16:28])
        feet = feedback[:, 40:].reshape(-1, 4, 3)
        feet[:] = feet[:, [1, 0, 3, 2]]*[1, -1, 1]
        phases = [p[:-1]+("R" if p[-1] == "L" else "L") if p.startswith("place_")
                  else p for p in phases]
    out = []
    for k, (row, phase, clock) in enumerate(zip(feedback, phases, clocks, strict=True)):
        s = SimpleNamespace(rpy=row[None, 3:6], world_velocity=row[None, 6:9],
                            omega=row[None, 9:12], loads=row[None, 12:16],
                            q=row[None, 16:28], feet=row[40:].reshape(1, 4, 3))
        out.append(c.step(k, s, row[:3], phase, clock))
    return np.array(out), c.export()


def projection(targets, extra):
    """Reconstruct both paths from the logged request, before bounds."""
    old, new = np.zeros(12), np.zeros(12)
    diff = np.empty_like(extra)
    for k in range(0, len(extra), 2):
        x = targets[k, 2:14]
        old = np.clip(np.clip(x, -.04, .04), old-.01, old+.01)
        new = np.clip(np.clip(x+extra[k], -.04, .04), new-.01, new+.01)
        diff[k:k+2] = new-old
        if not np.array_equal(old, targets[k, 14:26]):
            raise ValueError("Residual reconstruction disagrees with motor trace")
    return diff


def check_wrench(fb, force, ticks):
    """Check requested virtual work by independent FK at each decision."""
    if not len(ticks):
        return 0.
    x = fb[ticks]
    v = Rotation.from_euler("xyz", x[:, 3:6]).inv().apply(x[:, 6:9])
    f = force[ticks]
    if np.any(np.linalg.norm(f, axis=2) > .04*np.maximum(0., x[:, 12:16]-5.)+1.e-10):
        raise ValueError("Per-foot wrench allowance")
    hip, thigh, calf = x[:, 16:28].reshape(-1, 3, 4).transpose(1, 0, 2)
    side = np.tile([1., -1., 1., -1.], len(ticks))
    low = Rotation.from_euler("y", calf.ravel()).apply([0., 0., -.213])
    leg = Rotation.from_euler("y", thigh.ravel()).apply(low + [0., 0., -.213])
    leg[:, 1] += .0955*side
    r = Rotation.from_euler("x", hip.ravel()).apply(leg).reshape(-1, 4, 3)
    r[:, :, 0] += [.1934, .1934, -.1934, -.1934]
    r[:, :, 1] += [.0465, -.0465, .0465, -.0465]
    drag = np.sum(v*f.sum(1) + x[:, 9:12]*np.cross(r, f).sum(1), axis=1)
    if np.any(drag < -1.e-10):
        raise ValueError("Positive virtual work at a decision")
    return float(drag.min())


def projected_work(rows, dq):
    """Post-hoc sign diagnostic, including lag, odd holds and combined slew.

    A quasi-static torque projection cannot predict new contacts or real work.
    """
    velocity = Rotation.from_euler("xyz", rows[:, 4:7], degrees=True).inv().apply(rows[:, 14:17])
    proxy = []
    for row, offset, v in zip(rows, dq, velocity, strict=True):
        r, jac = _arms_and_jacobian(row[20:32].reshape(3, 4))
        torque = 90.*offset.reshape(3, 4).T
        f = np.linalg.solve(jac.transpose(0, 2, 1), torque[:, :, None])[:, :, 0]
        proxy.append(v @ f.sum(0) + row[17:20] @ np.cross(r, f).sum(0))
    return np.array(proxy)


def audit(z, stand):
    args = z["robust_feedback"], z["robust_phase"], z["rl_clock"]
    out, log = replay(*args)
    mirrored, _ = replay(*args, reflected=True)
    np.testing.assert_array_equal(mirror(out), mirrored)
    np.testing.assert_array_equal(out[1::2], out[:len(out)-1:2])
    if abs(out).max() > .00450000001 or abs(np.diff(out, axis=0)).max() > .01:
        raise ValueError("Unbounded isolated basis")
    fb, phases, clocks = args
    case = json.loads(str(z["case"]))
    n = case["n"]
    r = z["rows"]
    if case["split"] != "train" or len(r) != len(out)+1:
        raise ValueError("Expected training trace")
    ready = measured_stop(r, reference(z, case, stand))
    np.testing.assert_array_equal(ready, r[:, 9])
    b = r[n:]
    ready = ready[n+1:]
    bad = np.flatnonzero(np.maximum.accumulate(ready) & ~ready) + 1
    final = int(np.cumprod(ready[::-1]).sum())
    complete = len(ready) == 220 and not str(z["fault"])
    stats = dict(case=case["name"], command=case["key"], release=n,
                 status="fault" if str(z["fault"]) else "full" if complete else "partial",
                 first=int(np.argmax(ready)+1) if ready.any() else None,
                 final=final, lost=bad.tolist(),
                 last_foot=next((str(p[6:]) for p in reversed(phases)
                                 if p.startswith("place_")), None),
                 mirror_error_rad=float(abs(mirror(out)-mirrored).max()))
    if complete:
        net = np.diff(np.rad2deg(np.unwrap(np.deg2rad(b[::48, 6]))))
        stats.update(excursion_mm=float(stance_excursion(b).max()), net_deg=float(abs(net).max()),
                     distance_mm=float(np.linalg.norm(b[:, 1:3]-b[0, 1:3], axis=1).max()*1000),
                     last100_v=float(np.linalg.norm(b[-100:, 14:17], axis=1).max()),
                     last100_w=float(np.linalg.norm(b[-100:, 17:20], axis=1).max()))
    if len(bad):
        stats.update(lost_v=np.linalg.norm(b[bad, 14:17], axis=1).tolist(),
                     lost_w=np.linalg.norm(b[bad, 17:20], axis=1).tolist())
    if not out.any():
        return stats
    t, writes = z["robust_targets"], z["write"]
    diff = projection(t, out)
    take = np.flatnonzero(diff.any(1))
    if not len(take) or np.any(writes[take, 1] != 1):
        raise ValueError("Lost basis or applied outside position mode")
    np.testing.assert_allclose(t[take, 38:50], writes[take, 7:], rtol=0., atol=1.e-7)
    order = np.arange(12).reshape(3, 4).T.ravel()
    predicted = t[take, 26:38] + (t[take, 14:26]+diff[take])[:, order]
    np.testing.assert_allclose(predicted-writes[take, 7:], diff[take][:, order], atol=1.e-7)
    applied = abs(diff.reshape(-1, 3, 4)).max(1) > 1.e-12
    for leg, name in enumerate(("FL", "FR", "RL", "RR")):
        if (applied[:, leg] & (phases == "place_"+name)).any():
            raise ValueError("Added a target to the planned swing foot")
    checks = np.flatnonzero(out.any(1) & (np.arange(len(out)) % 2 == 0))
    minimum = check_wrench(fb, log["rear_force"], checks)
    load = r[:-1, 10:14][applied]
    lost = int((load <= 5.).sum())
    actual = t[:, 14:26]+diff
    work = projected_work(r[take], diff[take])
    stats.update(start=int(take[0]-n), end=int(take[-1]-n), ticks=len(take),
                 decision_count=len(checks), first_load_stamp=int(clocks[take[0], 1]-n),
                 peak_rad=float(abs(out).max()), added_rad=float(abs(diff).max()),
                 min_load_N=float(load.min()), lost_contacts=lost,
                 delayed_hold_alerts=int(log["rear_log"][:, -1].sum()),
                 projected_opposite=(take[work < -1.e-10]-n).tolist(),
                 projected_min_W=float(work.min()),
                 projected_total_J=float(work.sum()/100.),
                 lost_covered=np.intersect1d(bad, take-n).tolist(),
                 changed_by_bounds=int((abs(diff-out).max(1)>1.e-12).sum()),
                 max_combined_rad=float(abs(actual[take]).max()),
                 max_combined_step_rad=float(abs(np.diff(actual, axis=0, prepend=np.zeros((1, 12)))[take]).max()),
                 least_nominal_dissipation_W=minimum)
    return stats


def evaluate(root):
    result = []
    for batch in ("ct01", "ct02"):
        folder = root/batch
        runs = json.loads((folder/"checks/training.json").read_text())["trials"]
        files = {p.stem for p in (folder/"results").glob("*-s[01].npz")}
        if set(d["case"] for d in runs) != files or len(runs) != len(files):
            raise ValueError("Record inventory mismatch")
        with np.load(folder/"src/home_gait/loaded_stand.npz", allow_pickle=False) as z:
            stand = dict(z)
        for trial in runs:
            path = folder/"results"/(trial["case"]+".npz")
            with np.load(path, allow_pickle=False) as z:
                stats = audit(z, stand)
            if stats["case"] != path.stem:
                raise ValueError("Mislabeled trace")
            result.append(dict(batch=batch, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               **stats))
    status = Counter(row["status"] for row in result)
    return dict(status=dict(status), traces=result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2, allow_nan=False))
