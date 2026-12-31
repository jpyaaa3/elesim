"""Estimate trunk velocity without engine velocity on the two public v10 panels.

Only use simulated versions of IMU attitude/rates, encoders and foot loads.
Foot centers are assumed stationary in stance. Rolling, slip and compliant
contacts violate this assumption. This is a diagnostic, not a robot estimator.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import FRONT, LEFT, LEG_ORDER
from . import go2_gen2_deadline_transfer_pairs as pairs
from .go2_gen2_deadline_brake_authority import review


def leg_motion(q, dq, *, center=True):
    """Sphere center or link origin and its derivative in the rotating trunk frame."""
    def axes(x):
        return x[:, LEG_ORDER].reshape(-1, 4, 3).transpose(2, 0, 1)

    hip, thigh, calf = axes(q)
    dh, dt, dc = axes(dq)
    s, c = np.sin(hip), np.cos(hip)
    side = .0955*LEFT
    length = .213
    x = -length*(np.sin(thigh)+np.sin(thigh+calf))
    h = length*(np.cos(thigh)+np.cos(thigh+calf))
    dx = -h*dt-length*np.cos(thigh+calf)*dc
    depth_rate = x*dt-length*np.sin(thigh+calf)*dc
    if center:
        # ZED Mini physics URDF and HomeGait.sample rotate the -2 mm link
        # offset with the calf. Its derivative matters during a fast swing.
        a, da = thigh+calf, dt+dc
        x -= .002*np.cos(a)
        h -= .002*np.sin(a)
        dx += .002*np.sin(a)*da
        depth_rate -= .002*np.cos(a)*da
    y, z = side*c+h*s, side*s-h*c
    pos = np.stack((x+.1934*FRONT, y+.0465*LEFT, z), axis=-1)
    vel = np.stack((dx, -z*dh+s*depth_rate, y*dh-c*depth_rate), axis=-1)
    return pos, vel


def estimate(rpy, gyro, loads, q, dq, *, center=True):
    n = len(rpy)
    for array, width in zip((rpy, gyro, loads, q, dq), (3, 3, 4, 12, 12)):
        pairs.require(array.shape == (n, width) and np.isfinite(array).all(), "sensor input")
    positions, rates = leg_motion(q, dq, center=center)
    velocity = -rates - np.cross(gyro[:, None, :], positions)
    weights = np.maximum(loads-7., 0.)
    total = weights.sum(axis=1)
    valid = total > 0.
    world = np.full((n, 3), np.nan)
    if valid.any():
        local = (velocity*weights[..., None]).sum(axis=1)[valid] / total[valid, None]
        world[valid] = Rotation.from_euler("xyz", rpy[valid]).apply(local)
    return world, valid


def measure(obs, rows, *, center=True):
    # Read the held Sim velocity and the true foot geometry only after estimation.
    rpy, gyro, load = obs[:, 3:6], obs[:, 9:12], obs[:, 12:16]
    q, dq = obs[:, 16:28], obs[:, 28:40]
    est, valid = estimate(rpy, gyro, load, q, dq, center=center)
    truth = rows[:, 14:17]
    pairs.require(np.array_equal(obs[:, 6:9], truth), "velocity is not simultaneous")
    foot = leg_motion(q, dq, center=center)[0]
    recorded = rows[:, 44:56].reshape(-1, 4, 3) - rows[:, None, 1:4]
    reconstructed = np.einsum("nij,nfj->nfi", Rotation.from_euler("xyz", rpy).as_matrix(), foot)
    gap = np.linalg.norm(recorded-reconstructed, axis=2)
    if center:
        pairs.require(gap.max() < 1.e-5, "unexpected collision geometry or observation delay")
    delta = est-truth
    return dict(ticks=len(obs), missing=int((~valid).sum()),
                low=np.all(load[:, 2:] <= 5., axis=1).tolist(),
                radius_gap_mm=float(1000.*gap.max()), direct_match=int((obs[:, 6:9]==truth).all(1).sum()),
                errors=[None if not ok else [float(np.linalg.norm(d[:2])), float(abs(d[2]))]
                        for ok, d in zip(valid, delta)])


def analyze(base, *, center=True):
    previous = pairs.contents(base/"v2-audit1190/authority.json",
                              "28e5b361e92e2b5164e39a62b280c3e3b5257fda11bb926ccc2d17752c512217")
    actual = json.dumps(review(base), allow_nan=False, sort_keys=True)+"\n"
    pairs.require(previous == actual.encode(), "brake reconstruction mismatch")
    field = base.parent/"go2-gen2-v2-field413"
    result = []
    for job, seed, study in pairs.JOBS.values():
        _, roles = pairs.verified(base, job, seed, study)
        for scene, row in roles["parent"].items():
            with pairs.source(field, row) as z:
                k = json.loads(str(z["case"]))["n"]
                complete = len(z["write"]) >= k+24
                item = dict(study=study, seed=seed, scene=scene, origin=row["evidence"]["hash"],
                            passed=row["passed"], balance=row["balance"], complete=complete)
                if complete:
                    obs, frames = z["robust_feedback"], z["rows"]
                    for label, sl in (("entry", slice(k-24, k)), ("decel", slice(k, k+24))):
                        item[label] = measure(obs[sl], frames[sl], center=center)
                result.append(item)
    pairs.require(len(result) == 64, "incomplete panel")
    output = dict(public=True, promote=False, replay=sha256(previous).hexdigest(), records=result)
    if center:
        output["point"] = "sphere_center"
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--link-origin", action="store_true", help="replay the 1191 approximation")
    args = parser.parse_args()
    data = analyze(args.base.resolve(), center=not args.link_origin)
    with args.out.open("x") as out:
        out.write(json.dumps(data, sort_keys=True, allow_nan=False)+"\n")
