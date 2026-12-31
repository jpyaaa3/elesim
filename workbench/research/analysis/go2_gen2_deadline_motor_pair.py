"""Check physical writer provenance and the first difference of a paired trial."""
import numpy as np


def validated_output(z):
    writes = z["write"]
    frames = z["rows"]
    targets = z["robust_targets"]
    trace = z["trace"]
    n = len(writes)
    if (n < 1 or writes.shape != (n, 19) or frames.shape != (n+1, 59)
            or targets.shape != (n, 50) or trace.shape != (n, 39)
            or not all(np.isfinite(x).all() for x in (writes, targets, trace))
            or not np.all(writes[:, 0] == 1.)
            or not np.isin(writes[:, 1], [0., 1.]).all()
            or not np.array_equal(targets[:, 0], np.arange(n))
            or not np.array_equal(writes[:, 1], targets[:, 1])):
        raise ValueError("invalid command stream")
    # Position gains are applied in the physics engine. This verifies the
    # target that crossed the writer, not actual post-PD torque or tracking.
    pos = writes[:, 1] == 1.
    torque = trace[:, 15:27].reshape(n, 3, 4).transpose(0, 2, 1).reshape(n, 12)
    if (not np.array_equal(writes[pos, -12:], targets[pos, -12:])
            or not np.array_equal(writes[~pos, -12:], torque[~pos])):
        raise ValueError("different motor writer")
    return writes[:, 1], writes[:, -12:], frames


def first_output(reference, trial, trigger):
    kind_a, a, state_a = validated_output(reference)
    kind_b, b, state_b = validated_output(trial)
    n = min(len(a), len(b))
    if trigger is not None and (type(trigger) is not int or not 0 <= trigger < n):
        raise ValueError("invalid controller event")
    changed = np.flatnonzero((kind_a[:n] != kind_b[:n]) | np.any(a[:n] != b[:n], axis=1))
    if not changed.size:
        if len(a) != len(b) or not np.array_equal(state_a, state_b):
            raise ValueError("different physics without an output change")
        return dict(first=None, trigger=trigger, ticks=len(b))
    k = int(changed[0])
    if trigger is None or k < trigger or not np.array_equal(state_a[:k+1], state_b[:k+1]):
        raise ValueError("unexplained prefix difference")
    # A control mode change alone is causal. Never subtract Nm from radians.
    if kind_a[k] != kind_b[k]:
        return dict(first=k, trigger=trigger, ticks=len(b), mode="switch")
    diff = np.abs(b[k]-a[k])
    return dict(first=k, trigger=trigger, ticks=len(b),
                mode="position_rad" if kind_b[k] else "torque_Nm",
                max_delta=float(diff.max()), joint=int(diff.argmax()),
                phase=str(trial["robust_phase"][k]))
