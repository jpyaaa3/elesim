"""Offline D2 hypothesis for contact loss after all four foot placements.

At the first low-load observation, suppress the abrupt lateral part of a
downward retargeting step. All coordinates are leg-major here. This operates
on the fixed servo input before the original terminal damper and actor.
"""
import numpy as np


# Leave room in either direction for the original terminal and actor offsets.
_DOWNSTREAM = .005 + .040
DELTA = slice(33, 45)
BEFORE = slice(45, 57)
AFTER = slice(57, 69)


def _jacobian(sample, q):
    """World-frame velocity Jacobians from the same measured Go2 leg model."""
    if __package__:
        from ..experiments.go2_repair_finish import _reaction_torque
    else:
        from go2_repair_finish import _reaction_torque
    axes = sample.rot[0].apply(np.eye(3))
    return np.stack([_reaction_torque(q, np.broadcast_to(v, q.shape)) for v in axes], axis=1)


def _attenuate(step, margin, jac, kp):
    """Return only reductions of the existing step and signed motor effort.

    margin is PD demand divided by kp, in rad. Within the per-joint box, use
    opposing vertical contributions to keep the linearized downward reach
    unchanged. Reject a projection that would increase the horizontal step.
    """
    before = jac @ step
    if before[2] >= 0.:
        return np.zeros(3)
    room = np.maximum(0., abs(margin)-_DOWNSTREAM)
    cap = np.minimum(.010, .8/kp)
    limits = np.minimum(np.minimum(.5*abs(step), room), cap)
    delta = np.where(step*margin > 0., -np.sign(step)*limits, 0.)
    vertical = jac[2]*delta
    up, down = vertical > 0., vertical < 0.
    pos, neg = vertical[up].sum(), -vertical[down].sum()
    if pos > neg:
        delta[up] *= neg/pos
    elif neg > pos:
        delta[down] *= pos/neg
    revised = before + jac @ delta
    if (abs(revised[2]-before[2]) >= 1.e-12
            or np.linalg.norm(revised[:2]) >= np.linalg.norm(before[:2])):
        return np.zeros(3)
    return delta


def correction(sample, gains, previous, goal, eligible):
    """No future samples, scene labels, policy role, or command direction."""
    if __package__:
        from ..experiments.go2_repair_finish import LEG_ORDER
    else:
        from go2_repair_finish import LEG_ORDER
    q = sample.q[0, LEG_ORDER].reshape(4, 3)
    dq = sample.dq[0, LEG_ORDER].reshape(4, 3)
    kp, kd = map(np.asarray, gains)
    J = _jacobian(sample, q)
    if (kp.shape != (4, 3) or kd.shape != (4, 3) or (kp <= 0.).any() or (kd < 0.).any()
            or not all(np.isfinite(x).all() for x in (q, dq, kp, kd, J))):
        raise ValueError("invalid measured settle state or gains")
    step = (goal - previous).reshape(4, 3)
    margin = goal.reshape(4, 3) - q - kd/kp*dq
    before = (J @ step[..., None])[..., 0]
    delta = np.zeros_like(step, dtype=float)
    for i in np.flatnonzero(eligible):
        delta[i] = _attenuate(step[i], margin[i], J[i], kp[i])
    after = before + (J @ delta[..., None])[..., 0]
    return delta.ravel(), before.ravel(), after.ravel()


class SettleContact:
    """One-shot attenuation on each measured support loss, no persistent offset."""

    def __init__(self, servo_gain=None):
        self.gains = None
        if servo_gain is not None and np.size(servo_gain):
            if np.shape(servo_gain) != (4, 12):
                raise ValueError("missing servo gain readback")
            self.gains = np.array(servo_gain[2:], dtype=float).reshape(2, 4, 3)
        self.previous = None
        self.trace = []

    def target(self, tick, brake, sample, goal):
        if (brake.fault or brake.phase not in ("settle", "hold")
                or brake.leg is not None or sorted(brake.done) != [0, 1, 2, 3]):
            self.previous = None
            return goal
        loads = np.asarray(sample.loads[0])
        base = np.asarray(goal)
        if (base.shape != (12,) or loads.shape != (4,)
                or not np.isfinite(base).all() or not np.isfinite(loads).all()):
            raise ValueError("invalid settle target or loads")
        old = self.previous
        self.previous = (brake, tick, loads.copy(), base.copy())
        if old is None or old[0] is not brake or tick != old[1]+1:
            return goal
        lost = (old[2] > 5.) & (loads <= 5.)
        if not lost.any() or np.count_nonzero(loads > 5.) < 2:
            return goal
        gains = (brake.kp, brake.kd) if self.gains is None else self.gains
        delta, before, after = correction(sample, gains, old[3], base, lost)
        self.trace.append(np.r_[tick, old[2], loads, old[3], base, delta, before, after])
        return base+delta if delta.any() else goal

    def export(self):
        # Tick, old/current load N, old/current fixed target rad, delta rad,
        # linearized foot step before/after in m. Only observed contact edges.
        trace = np.asarray(self.trace, dtype=float).reshape(-1, 69)
        active = trace[trace[:, DELTA].any(axis=1)]
        return dict(gen2_settle_contact=trace,
                    gen2_settle_first=int(active[0, 0]) if len(active) else -1)


def compare_prefix(reference, trial):
    """Verify identical physical states through the first changed motor tick.

    A changed target at k can first affect state k+1. If no correction was
    applied the complete replay must match. This is not a motion verdict.
    """
    edge = np.asarray(trial["gen2_settle_contact"])
    if (edge.ndim != 2 or edge.shape[1] != 69 or not np.isfinite(edge).all()
            or (np.diff(edge[:, 0]) <= 0).any() or (edge[:, 0] % 1).any()
            or (edge[:, 0] < 0).any() or (edge[:, 0] >= len(trial["write"])).any()):
        raise ValueError("malformed settle trace")
    active = edge[edge[:, DELTA].any(axis=1)]
    k = int(active[0, 0]) if len(active) else -1
    if trial["gen2_settle_first"] != k:
        raise ValueError("wrong first settle intervention")
    for key in ("rows", "stages", "write", "robust_phase", "robust_targets", "robust_policy_raw"):
        a, b = reference[key], trial[key]
        if k >= 0:
            stop = k + int(key in ("rows", "stages", "robust_phase", "robust_policy_raw"))
            a, b = a[:stop], b[:stop]
            if len(a) != stop:
                raise ValueError("baseline ended before intervention")
        np.testing.assert_array_equal(a, b, err_msg="settle prefix mismatch in "+key)
    if k >= 0:
        if (len(reference["write"]) <= k or trial["stages"][k] not in ("settle", "hold")
                or reference["write"][k, 1] != 1 or trial["write"][k, 1] != 1):
            raise ValueError("settle intervention outside position phase")
        delta = active[0, DELTA]
        for key, begin in (("write", 7), ("robust_targets", 38)):
            np.testing.assert_allclose(trial[key][k, begin:]-reference[key][k, begin:],
                                       delta, rtol=0., atol=2.e-8)
    return k


def overlay(raw):
    """Apply to a frozen public worker, stage this module beside the trial."""
    text = raw.decode() if isinstance(raw, bytes) else raw
    if "SettleContact" in text:
        raise ValueError("settle correction already registered")
    changes = (
        ("    source, timing, knees, elapsed, motor = [], [], [], [], []",
         """    source, timing, knees, elapsed, motor = [], [], [], [], []
    from go2_gen2_deadline_settle import SettleContact
    settle_contact=SettleContact(servo_gain)"""),
        ("                    landing=landing+trim.apply(sensed)", """                    landing=landing+trim.apply(sensed)
                    landing=settle_contact.target(k,finish,sensed,landing)"""),
        ("    if replay:\n        evidence.update(replay.finish())",
         "    evidence.update(settle_contact.export())\n    if replay:\n        evidence.update(replay.finish())"),
    )
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError("unrecognized settle anchor " + old)
        text = text.replace(old, new)
    compile(text, "go2_compound_trial.py", "exec")
    return text.encode() if isinstance(raw, bytes) else text
