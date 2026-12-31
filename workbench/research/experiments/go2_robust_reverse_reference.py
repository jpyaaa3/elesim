"""Causal early catch probe from successful backward braking demonstrations.

The stored setpoints end before the native forefoot transfer. There is no
replay of body state, arm state, simulation forces or future observations.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from .go2_robust_straight import CHANNELS, JOINT, LEG, protect
else:
    from go2_robust_straight import CHANNELS, JOINT, LEG, protect

LENGTH = 45
K = 50.
D = np.sqrt(K/80.)
FILE = "reverse_reference.npz"


def signature(q, dq, load):
    # Compare joint position extrapolated over one 50 Hz update and
    # the two supporting legs. No departure ID or absolute heading.
    return np.r_[q, .02*dq, .12*np.clip(load/60., 0., 1.)]


def select(keys, measured):
    d = np.linalg.norm(keys-measured, axis=1)
    i = int(d.argmin())
    # Outside the observed neighbourhood give full authority to RFixed.
    return i, d, float(np.clip((.22-d[i])/.10, 0., 1.))


def bank(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("reverse reference digest")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {"keys", "goals"}:
            raise ValueError("reverse reference fields")
        keys, goals = archive["keys"], archive["goals"]
    if (keys.shape != (5, 28) or goals.shape != (5, LENGTH, 12)
            or not np.isfinite(keys).all() or not np.isfinite(goals).all()):
        raise ValueError("invalid reverse reference")
    return keys, goals


class ReverseReference:
    def __init__(self, spec, sample, root=Path("/trial/plans")):
        if (set(spec) != {"mode", "gain", "sha256"} or spec["mode"] != "reverse_reference"
                or type(spec["gain"]) is not int or spec["gain"] not in (-1, 0, 1)):
            raise ValueError("invalid reverse reference probe")
        keys, goals = bank(root/FILE, spec["sha256"])
        measured = signature(sample.q[0], sample.dq[0], sample.loads[0])
        self.index, self.distance, confidence = select(keys, measured)
        self.scale = confidence*spec["gain"]
        self.goals = goals[self.index]
        self.proposal = np.zeros(12)
        self.axes = []

    def command(self, age, sample, gait, original, position):
        if age != len(self.axes) or (age < LENGTH) == position:
            raise ValueError("unexpected reverse brake command schedule")
        q, dq = sample.q[0].astype(float), sample.dq[0].astype(float)
        raw = np.asarray(original, dtype=float).reshape(12)[JOINT]
        kp, kd = (gait.ref["kp"], gait.ref["kd"]) if position else (K, D)
        kp, kd = (np.broadcast_to(v, (12,)) for v in (kp, kd))
        if age >= LENGTH:
            self.proposal.fill(0.)
        elif age % 2 == 0:
            # Compare equivalent PD goals, not torques from different states.
            # Ramp out over the last 80 ms of the effort stage.
            fade = min(1., (LENGTH-1-age)/8.)
            self.proposal = self.scale*fade*(K*(self.goals[age]-q)-D*dq-raw)
        record = protect(raw, position, q, dq, kp, kd, gait.policy.bounds[:, JOINT],
                         self.proposal)
        self.axes.append(record)
        if not record[6].any():
            return original
        return record[-1, LEG].reshape(np.shape(original))

    def export(self):
        return dict(r_back_profile=np.int64(self.index), r_back_distance=self.distance,
                    r_back_scale=np.float64(self.scale), r_back_axis=np.asarray(self.axes),
                    r_back_channels=np.asarray(CHANNELS))
