"""Read-only audit of the first 240 ms of the final stop on public v10 traces."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import go2_gen2_deadline_transfer_pairs as source
from .go2_gen2_deadline_motor_pair import validated_output
from ..experiments.go2_gen2_actor import BRAKE
from ..experiments.go2_gen2_deadline_contract import V10
from ..experiments.go2_robust_actor import body, shear
from ..experiments.go2_robust_control import bounded


def _support(obs):
    return SimpleNamespace(rpy=obs[None, 3:6], world_velocity=obs[None, 6:9],
                           omega=obs[None, 9:12], loads=obs[None, 12:16],
                           q=obs[None, 16:28])


def _basis(obs):
    s = _support(obs)
    return shear(s, np.clip(4.*body(s)[:2], -2., 2.))


def _verify_choice(k, start, obs, ids, opts, weights, raw):
    source.require(not np.any(np.delete(ids, BRAKE) != -1), "mixed option")
    i = int(ids[BRAKE])
    basis = _basis(obs)
    active = np.max(abs(basis)) > 1.e-10
    source.require(0 <= i < len(opts) if active else i == -1, "basis mismatch")
    if not active:
        source.require(not np.any(raw), "unexplained proposal")
        return None
    t, channel, value, mean, sigma, logp, _ = opts[i, :7]
    source.require(start <= t <= k and t % 2 == 0 and channel == BRAKE and value == mean
                   and sigma == logp == 0 and abs(weights @ opts[i, 7:]-mean) < 1.e-12,
                   "unverified brake decision")
    np.testing.assert_allclose(np.tanh(value)*basis, raw, rtol=2.e-6, atol=1.e-9)
    return int(t)


def _torque(goal, state):
    q, dq = state[20:32], state[32:44]
    return np.clip(20.*(goal-q)-.5*dq, np.clip(-23.5*(1.+dq/30.), -23.5, 0.),
                   np.clip(23.5*(1.-dq/30.), 0., 23.5))[source.LEG_ORDER]


def window(z, start, weights):
    """Replay proposals and motor outputs. Keep pre-stop slew and odd-tick holds.

    The alternative uses the same measured joints at every tick. It does not
    predict a trajectory, realized ground reaction or success without braking.
    """
    mode, writes, rows = validated_output(z)
    n = len(writes)
    if n < start + 24:
        return dict(complete=False, available=max(0, n-start))
    ids, opts = z["rl_index"], z["rl_options"]
    y, obs, raw = z["robust_targets"], z["robust_feedback"], z["robust_policy_raw"]
    sl = slice(start, start+24)
    source.require(start > 0 and ids.shape == ((n+1)//2, 7) and ids.dtype.kind == "i"
                   and opts.shape[1:] == (37,) and np.isfinite(opts).all()
                   and np.isfinite(obs[sl]).all() and np.all(z["robust_phase"][sl] == "decel")
                   and not mode[sl].any() and not obs[sl, :3].any() and obs[start-1, :3].any()
                   and np.array_equal(raw[sl], y[sl, 2:14]), "wrong deceleration interval")
    delta = zero = y[start-1, 14:26]
    choices, peaks, servo = [], [], []
    for k in range(start, start+24):
        if k % 2 == 0:
            t = _verify_choice(k, start, obs[k], ids[k//2], opts, weights, raw[k])
            choices.append(dict(tick=k-start, age=k-t if t is not None else None,
                                low=bool(np.all(obs[k, 14:16] <= 5.)),
                                supports=int(np.sum(obs[k, 12:16] > 7.))))
            delta = bounded(raw[k], delta)
            zero = bounded(np.zeros(12), zero)
        np.testing.assert_allclose(delta, y[k, 14:26], atol=1.e-12, rtol=0.)
        motor = _torque(y[k, 38:], rows[k])
        without = _torque(y[k, 26:38]+zero, rows[k])
        np.testing.assert_allclose(motor, writes[k], atol=4.e-6, rtol=1.e-7)
        peaks.append(float(np.max(abs(motor-without))))
        servo.append(float(np.max(abs(motor))))
    return dict(complete=True, choices=choices, peak_nm=max(peaks), servo_peak_nm=max(servo),
                delivered_ticks=sum(p > 1.e-9 for p in peaks), vz=float(obs[start, 8]),
                physical_vz=float(rows[start, 16]),
                delivered_low_ticks=int(np.all(obs[sl, 14:16] <= 5., axis=1).sum()),
                physical_low_ticks=int(np.all(rows[sl, 12:14] <= 5., axis=1).sum()))


def review(base):
    field = base.parent / "go2-gen2-v2-field413"
    records = []
    for job, seed, study in source.JOBS.values():
        _, pairs = source.verified(base, job, seed, study)
        name = f"dr{seed}"
        file = field / ("jobs-brake780-"+name) / "optimized/work/trials/results" / (name+"-v10.npz")
        with np.load(BytesIO(source.contents(file, V10[seed])), allow_pickle=False) as cp:
            weights = cp["actor"][BRAKE]
        for scene, row in pairs["parent"].items():
            with source.source(field, row) as z:
                case = json.loads(str(z["case"]))
                source.require("physical" not in case and case.get("gain", 1.) == 1.
                               and case["robust"]["sha256"] == str(z["rl_checkpoint"]) == V10[seed]
                               and int(z["rl_updates"]) == 10, "unexpected controller or plant")
                source.audit_targets(z, "parent")
                records.append(dict(study=study, scene=scene, seed=seed, origin=row["evidence"]["hash"],
                                    passed=row["passed"], balance=row["balance"], fault=row["fault"],
                                    key=row["key"], release=case["n"], first=row["first_violation"],
                                    **window(z, case["n"], weights)))
    source.require(len(records) == 64, "incomplete public panel")
    return dict(public=True, promote=False, records=records)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = review(args.base.resolve())
    with args.out.open("x") as stream:
        stream.write(json.dumps(result, allow_nan=False, sort_keys=True)+"\n")
