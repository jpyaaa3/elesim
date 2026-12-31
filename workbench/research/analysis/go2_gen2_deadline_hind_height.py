"""Separate body motion from hind foot target changes on public GPU1 stops.

Use the physical pose preceding each write, never a delayed pose for this
kinematic identity. The PD position equivalent includes preload and velocity
feedforward. It is neither a planned contact point nor an actual penetration.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import go2_gen2_deadline_transfer_cohort as cohort
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import go2_gen2_deadline_transfer_cohort as cohort


def feet(q):
    """Body coordinates of simulated collision centres, in FL FR RL RR order."""
    hip, thigh, calf = np.moveaxis(q, -1, 0)
    side = np.array([1., -1., 1., -1.])
    angle = thigh + calf
    depth = .213 * (np.cos(thigh) + np.cos(angle)) - .002 * np.sin(angle)
    x = .1934 * np.array([1., 1., -1., -1.]) - .213 * (np.sin(thigh) + np.sin(angle))
    y = side * (.0465 + .0955 * np.cos(hip)) + depth * np.sin(hip)
    z = .0955 * side * np.sin(hip) - depth * np.cos(hip)
    return np.stack((x - .002 * np.cos(angle), y, z), axis=-1)


def split_height(z, up, point):
    """Move the body first, then the joints at the new orientation."""
    base = np.broadcast_to(np.diff(z)[:, None], point[1:].shape[:2])
    attitude = np.einsum("nk,nlk->nl", np.diff(up, axis=0), point[:-1])
    joint = np.einsum("nk,nlk->nl", up[1:], np.diff(point, axis=0))
    height = z[:, None] + np.einsum("nk,nlk->nl", up, point)
    total = np.diff(height, axis=0)
    cohort.require(np.allclose(total, base + attitude + joint, rtol=0., atol=1.e-12), "height closure")
    return dict(base=base, attitude=attitude, joint=joint, total=total)


def rear_events(phase, r, write, feedback, start, end):
    """Count the first loaded return within a swing and later support losses.

    A physical frame k precedes write k. The frame at end is observable, but
    neither a subsequent command nor its result can explain an earlier tilt.
    """
    roll, pitch = np.deg2rad(r[:, 4:6]).T
    up = np.stack((-np.sin(pitch), np.sin(roll)*np.cos(pitch),
                   np.cos(roll)*np.cos(pitch)), axis=1)
    measured = feet(r[:, 20:32].reshape(-1, 3, 4).transpose(0, 2, 1))
    error = np.max(abs(r[:, 3, None] + np.einsum("nk,nlk->nl", up, measured) - r[:, 46:56:3]))
    cohort.require(error < 1.e-6, "foot centre calibration")
    pos = write[:, 1] == 1
    goal = feet(np.where(pos[:, None], write[:, -12:], 0.).reshape(-1, 4, 3))
    parts = split_height(r[:-1, 3], up[:-1], goal)
    height = r[:-1, 3, None] + np.einsum("nk,nlk->nl", up[:-1], goal)

    def sample(t, leg):
        cohort.require(start < t < end and pos[t-1] and pos[t], "invalid position event")
        return dict(tick=int(t), load_N=r[t-1:t+2, 10+leg].tolist(),
                    delivered_N=float(feedback[t, 12+leg]),
                    actual_mm=(r[t-1:t+2, 46+3*leg]*1000).tolist(),
                    target_mm=(height[t-1:t+1, leg]*1000).tolist(),
                    change_mm={k: float(a[t-1, leg]*1000) for k, a in parts.items()})

    events = []
    for leg in (2, 3):
        swing = phase[start:end] == "place_" + cohort.LEGS[leg]
        edges = np.diff(np.r_[0, swing, 0])
        for begin, stop in zip(start+np.flatnonzero(edges == 1), start+np.flatnonzero(edges == -1)):
            contact = r[:, 10+leg] > 5.
            loaded = np.flatnonzero(contact[begin+1:stop] & ~contact[begin:stop-1]) + begin+1
            # Exclude the next commanded swing of this leg from stance loss.
            next_swing = np.flatnonzero(swing[stop-start:])
            limit = stop + next_swing[0] if next_swing.size else end
            t = np.arange(stop, limit)
            t = t[pos[t] & pos[t-1] & ~contact[t] & contact[t-1]]
            events.append(dict(leg=cohort.LEGS[leg], begin=int(begin), stop=int(stop),
                               completed_phase=bool(stop < end),
                               returned=sample(loaded[0], leg) if loaded.size else None,
                               reloads=int(loaded.size),
                               first_loss=sample(t[0], leg) if t.size else None))
    return events, float(error)


def measure(base):
    records = []
    for (scene, seed, role), row in cohort.inventory(base).items():
        with cohort.trajectory(base, row) as z:
            case, phase, a = cohort.arrays(z, row)
        start = case["n"]
        bad = row["first_violation"]
        end = min(row["ticks"], bad["tick"]) if bad else row["ticks"]
        events, error = rear_events(phase, a["rows"], a["write"], a["robust_feedback"], start, end)
        records.append(dict(scene=scene, seed=seed, role=role, name=row["evidence"]["name"],
                            npz=row["evidence"]["hash"], release=start, end=end, passed=row["passed"],
                            violation=bad, events=events, max_error_m=error))
    return dict(public=True, promote=False, pins=cohort.PINS, records=records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = measure(args.base.resolve(strict=True))
    raw = json.dumps(data, allow_nan=False, sort_keys=True)
    with args.out.open("x") as out:
        out.write(raw)
    print(len(data["records"]), "verified trajectories. Max height error (m)",
          max(x["max_error_m"] for x in data["records"]))


if __name__ == "__main__":
    main()
