"""Separate the fixed support, learned residual and final public motor writes.

The actor itself is replayed independently by go2_gen2_screen. This check
bridges the gap between its inputs and the leg solver, including saturated
torques, reordering on the change of control mode and the position ramp.
"""
import json

import numpy as np

from .go2_gen2_last_contact import sample
from ..experiments.go2_gen2_pitch_support import LEG_ORDER, pitch_target


def _matrix(z, key, shape):
    data = np.asarray(z[key])
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"invalid {key} timeline")
    return data


def _match(actual, expected, tolerance):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=tolerance, equal_nan=False)


def position_command(row, actor):
    """Apply fixed terminal damping before the actor. Both targets are leg-major."""
    reference = row[27:] + row[15:27]
    if actor is None:
        return reference
    k = int(row[0])
    if k != row[0] or k < 0 or k >= len(actor) or actor[k, 0] != k or actor[k, 1] != 1:
        raise ValueError("unmatched position tick")
    _match(actor[k, 26:38], reference, 2.e-8)
    return actor[k, 38:50]


def _undamped_hold(z, rows, actor):
    """The first loss during hold suppresses damping, but still writes Stand."""
    from .go2_gen2_partial_training import _hold_loss

    release = json.loads(str(z["case"]))["n"]
    if type(release) is not int or release <= 0:
        raise ValueError("invalid hold release")
    loss = _hold_loss(z, release)
    stand = _matrix(z, "stand", (12,))
    if actor is None:
        return stand, stand
    start = loss["hold_tick"]
    n = len(actor)
    feedback = _matrix(z, "robust_feedback", (n, 52))
    phases = z["robust_phase"]
    if (phases.shape != (n,) or not (phases[start:] == "hold").all()
            or not np.array_equal(feedback[start:, 12:16], rows[start:n, 10:14])
            or not np.array_equal(actor[-1, 26:38], stand)):
        raise ValueError("unverified actor input at hold loss")
    # The final motor target must include the same leg-major residual as
    # every other position tick, even though the terminal trace ends early.
    return stand, stand + actor[-1, 14:26][LEG_ORDER]


def verify_servo(z, *, pitch_feedback):
    """Audit a single unit-gain, undelayed run from the registered surface panel.

    The pre-servo trace stores CTS and the fixed extra pressure separately.
    Compute the fixed contribution with the same observed state. Differences
    with the residual removed here describe commands, not a new physical run.
    """
    n = len(z["write"])
    w = _matrix(z, "write", (n, 19))
    rows = _matrix(z, "rows", (n+1, 59))
    trace = _matrix(z, "trace", (n, 39))
    pair = _matrix(z, "pressure_pair", (n, 24))
    count = np.count_nonzero(w[:, 1] == 0)
    if not count or not np.all(w[:, 0] == 1) or not np.array_equal(w[:, 1], np.arange(n) >= count):
        raise ValueError("expected one contiguous torque interval and one writer per tick")
    hold_loss = "fault" in z and str(z["fault"]) == "unloaded_stand"
    damped_end = n - int(hold_loss)
    motor = _matrix(z, "terminal_trace", (damped_end-count, 39))
    if not np.array_equal(motor[:, 0], np.arange(count, damped_end)):
        raise ValueError("incomplete placement trace")
    actor = None
    if "robust_targets" in z:
        actor = _matrix(z, "robust_targets", (n, 50))
        if (not np.array_equal(actor[:, 0], np.arange(n))
                or not np.array_equal(actor[:, 1], w[:, 1])):
            raise ValueError("mismatched actor tick or motor mode")
        delta = actor[:, 14:26].copy()
        delta[count:] = delta[count:, LEG_ORDER]
        _match(actor[:, 38:], actor[:, 26:38]+delta, 2.e-8)

    r = rows[:count]
    bias = np.zeros((count, 12))
    if pitch_feedback:
        # The pitch law uses only the forward sign. Follow reversals at
        # the actual input tick and retain the final direction during braking.
        last = np.zeros(3)
        for k, row in enumerate(r):
            if row[56:59].any():
                last = row[56:59]
            bias[k] = pitch_target(sample(row), last)
    _match(pair[:count, 12:], bias, 2.e-7)
    raw = pair[:count, :12]
    fixed = raw+bias
    command = fixed
    if actor is not None:
        _match(actor[:count, 26:38], fixed, 2.e-7)
        command = actor[:count, 38:]
    dq = r[:, 32:44]
    lo = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
    hi = np.clip(23.5*(1.-dq/30.), 0., 23.5)

    def effort(target):
        demand = 20.*(target-r[:, 20:32])-.5*dq
        return demand, np.clip(demand, lo, hi)

    demand, applied = effort(command)
    nominal, supported = effort(raw)[1], effort(fixed)[1]
    _match(trace[:count, 3:15], demand, 2.e-5)
    _match(trace[:count, 15:27], applied, 2.e-5)
    _match(w[:count, 7:], applied[:, LEG_ORDER], 2.e-5)
    position = np.array([position_command(row, actor) for row in motor]).reshape(-1, 12)
    reference = motor[:, 27:]+motor[:, 15:27]
    if hold_loss:
        stand, output = _undamped_hold(z, rows, actor)
        reference = np.vstack((reference, stand))
        position = np.vstack((position, output))
    _match(w[count:, 7:], position, 2.e-8)

    def changed(matrix, tolerance):
        return int(np.sum(np.any(np.abs(matrix) > tolerance, axis=1)))

    return dict(torque_ticks=int(count), position_ticks=n-int(count),
                support_ticks=changed(supported-nominal, 1.e-6),
                residual_torque_ticks=changed(applied-supported, 1.e-6),
                residual_position_ticks=changed(position-reference, 2.e-8),
                peak_support_Nm=float(np.max(abs(supported-nominal))),
                max_error_Nm=float(np.max(abs(w[:count, 7:]-applied[:, LEG_ORDER]))))
