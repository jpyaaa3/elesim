"""Test a signed braking action on recorded public states. No physics prediction."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_gen2_deadline_transfer_pairs as pairs
from .go2_gen2_deadline_exposed_pairs import check_archive
from .go2_gen2_deadline_brake_authority import _torque
from .go2_gen2_deadline_motor_pair import validated_output
from .go2_gen2_deadline_sensor_gap import leg_motion
from ..support import go2_gen2_deadline_register_exposed as registry
from ..experiments.go2_robust_control import bounded


require = pairs.require
# At the 20 ms action interval one step suffices to unwind this extra
# displacement if the background residual moves by at most .005 rad.
CAP = .005


def axis(rpy, gyro, q, loads, previous):
    """Return one unit of angular damping in the CTS servo's joint order.

    Only gravity direction, gyro, encoders and two consecutive load samples
    enter this channel. The gain reaches 6% of the common load margin at
    0.2 m/s vertical speed from roll/pitch. Scale all contacts together.
    """
    for a, size in ((rpy, 3), (gyro, 3), (q, 12), (loads, 4), (previous, 4)):
        require(a.shape == (size,) and np.isfinite(a).all(), "invalid delivered sensor")
    rotation = Rotation.from_euler("xyz", rpy)
    xy = rotation.apply(leg_motion(q[None], np.zeros((1, 12)))[0][0])[:, :2]
    omega = rotation.apply(gyro)[:2]
    w = np.maximum(0., np.minimum(loads, previous) - 7.)
    selected = w > 0.
    delta = np.zeros(12)
    rank = 0
    force = np.zeros(4)
    moment = np.zeros(2)
    if selected.sum() >= 2:
        centered = xy - np.average(xy, axis=0, weights=w)
        arms = np.column_stack((centered[:, 1], -centered[:, 0]))
        rank = int(np.linalg.matrix_rank(arms[selected], tol=1.e-8))
        speed = arms @ omega
        # Force exerted on the ground. The opposite force acts on the body.
        force = w * speed * (.06 / max(.2, np.max(abs(speed[selected]))))
        # Derivative of the sphere center including the rotated 2 mm offset.
        # Three unit rates evaluate all four independent legs' Jacobians.
        rates = np.repeat(np.eye(3), 4, axis=1)
        _, jac = leg_motion(np.tile(q, (3, 1)), rates)
        delta = ((jac @ rotation.inv().apply([0., 0., 1.])) * force).ravel() / 20.
        scale = CAP / max(CAP, np.max(abs(delta)))
        force *= scale
        delta *= scale
        moment = -force @ arms
    require(abs(force.sum()) < 1.e-9 and moment @ omega <= 1.e-10
            and np.all(abs(force) <= .06*w + 1.e-10), "unbalanced force or wrong sign")
    return delta, dict(rank=rank, feet=selected.tolist(), ground_n=force.tolist(),
                       moment_nm=moment.tolist(), omega=omega.tolist(),
                       power_w=float(moment @ omega))


def window(z, start):
    """Compare +1, -1 and removal of the original brake at identical states."""
    mode, writes, rows = validated_output(z)
    n = len(mode)
    require(type(start) is int and start > 0, "invalid release")
    if n <= start:
        return dict(release=start, reached=False)
    y, fb, phases = z["robust_targets"], z["robust_feedback"], z["robust_phase"]
    end = min(start+24, n)
    sl = slice(start, end)
    require((phases[sl] == "decel").all() and not mode[sl].any() and not fb[sl, :3].any()
            and fb[start-1, :3].any() and np.isfinite(rows[sl]).all(), "not a braking window")
    original = remove = plus = minus = y[start-1, 14:26]
    actions, ticks = [], []
    touched = np.zeros(4, dtype=bool)
    for k in range(start, end):
        if k % 2 == 0:
            add, detail = axis(fb[k, 3:6], fb[k, 9:12], fb[k, 16:28], fb[k, 12:16], fb[k-1, 12:16])
            original = bounded(y[k, 2:14], original)
            remove = bounded(np.zeros(12), remove)
            # Return to the original target on the last even tick. Record
            # a failed return even if all earlier commanded moments were valid.
            requested = add if k-start < 22 else np.zeros(12)
            if k-start >= 22:
                detail.update(ground_n=[0.]*4, moment_nm=[0.]*2, power_w=0.)
            touched = np.abs(detail["ground_n"]) > 1.e-10
            plus = bounded(original+requested, plus)
            minus = bounded(original-requested, minus)
            exact = max(np.max(abs(plus-original-requested)), np.max(abs(minus-original+requested)))
            actions.append(dict(age=k-start, requested=bool(requested.any()),
                                clipped=bool(exact > 1.e-12), **detail))
        np.testing.assert_allclose(original, y[k, 14:26], atol=1.e-12, rtol=0.)
        def torque(offset):
            return _torque(y[k, 26:38]+offset, rows[k])
        motor = torque(original)
        np.testing.assert_allclose(motor, writes[k], atol=4.e-6, rtol=1.e-7)
        up, down = torque(plus)-motor, torque(minus)-motor
        expected = 20.*(plus-original)[pairs.LEG_ORDER]
        reverse = 20.*(minus-original)[pairs.LEG_ORDER]
        # Delayed sensor load and true archive load are compared only for
        # diagnosis, after generating the command. Neither revises the hold.
        active = bool(touched.any())
        lost = bool(np.any(touched & (fb[k, 12:16] <= 7.)))
        physical = bool(np.any(touched & (rows[k, 10:14] <= 7.)))
        ticks.append(dict(age=k-start, plus=float(abs(up).max()), minus=float(abs(down).max()),
                          legacy=float(abs(torque(remove)-motor).max()),
                          active=active, lost=lost, physical_low=physical, odd=bool(k%2),
                          saturated=bool(max(abs(up-expected).max(), abs(down-reverse).max()) > 1.e-9)))
    complete = end == start+24
    return dict(release=start, reached=True, complete=complete, actions=actions, ticks=ticks,
                returned=bool(complete and np.array_equal(original, plus) and np.array_equal(original, minus)))


def review(base):
    field = base.parent/"go2-gen2-v2-field413"
    frozen = pairs.read(base/"v2-frozen1193/inputs.json", registry.INPUTS)
    records, pins = [], {}
    for suffix, (seed, _) in registry.JOBS.items():
        name = "v2-control1193"+suffix
        pin, data = pairs.verified(base, name, seed, registry.p.PUBLIC_REGRESSION)
        spec = frozen["seeds"][str(seed)]
        require(pairs.read(base/name/"request.json") == spec["spec"], "changed comparison")
        pins[name] = pin
        for role, results in data.items():
            for scene, row in results.items():
                with pairs.source(field, row) as z:
                    case = check_archive(z, row, role, seed)
                    require("physical" not in case and case.get("gain", 1.) == 1. and
                            row["evidence"]["code"] == registry.BASELINE_CODE and
                            row["evidence"]["plan"] in spec["plans"] and
                            case["n"] == row["stop"]["release"], "unverified plant")
                    pauses = row["tracking"]["pauses"]
                    stops = [("pause", a["release"]) for a in pauses] + [("final", case["n"])]
                    for phase, start in stops:
                        records.append(dict(role=role, seed=seed, scene=scene, arm=row["arm"]["mode"],
                                            key=row["key"], phase=phase, passed=row["passed"],
                                            first=row["first_violation"], origin=row["evidence"]["hash"],
                                            **window(z, start)))
    require(len(records) == 96 and len(set(r["origin"] for r in records)) == 64, "public inventory")
    return dict(public=True, promote=False, physics=False, review=pins, records=records)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = review(args.base.resolve(strict=True))
    with args.out.open("x") as stream:
        stream.write(json.dumps(report, sort_keys=True, allow_nan=False)+"\n")
