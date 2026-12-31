"""Verify final leg writes on the two torque intervals of a Stand restart."""
import numpy as np

from .go2_gen2_surface_servo import (
    LEG_ORDER, _match, _matrix, _undamped_hold, position_command, verify_servo,
)
from .go2_robust_acceptance_registry import require
from ..experiments.go2_gen2_restart_clock import restart_clock


def verify(z, case):
    """Preserve the physical clock through both torque-to-position transfers.

    The approved toe259f controller does not add a pressure couple. A restart
    can contain two torque intervals. Count actuator effects after clipping
    and check each phase against the original absolute dispatch ticks.
    """
    if case.get("gen2_restart") != "stand":
        return verify_servo(z, pitch_feedback=False)
    stop, start, end = restart_clock(case)
    n = len(z["write"])
    w = _matrix(z, "write", (n, 19))
    rows = _matrix(z, "rows", (n+1, 59))
    trace = _matrix(z, "trace", (n, 39))
    pair = _matrix(z, "pressure_pair", (n, 24))
    dispatch = _matrix(z, "gen2_dispatch", (n, 6))
    require(n > 0 and (w[:, 0] == 1).all() and np.isin(w[:, 1], [0, 1]).all()
            and np.array_equal(dispatch[:, 0], np.arange(n))
            and np.array_equal(rows[:, 0], np.arange(n+1)), "missing physical restart tick")
    position = w[:, 1] == 1
    torque = ~position
    rises = np.flatnonzero(np.diff(position.astype(int)) == 1)+1
    falls = np.flatnonzero(np.diff(position.astype(int)) == -1)+1
    resumed = np.flatnonzero(dispatch[start:end, 1] == -1)+start
    require(not position[0] and len(falls) == bool(resumed.size)
            and (not resumed.size or (falls[0] == resumed[0] and not position[falls[0]:end].any()))
            and (not len(rises) or rises[0] >= stop)
            and (len(rises) <= 1 or rises[1] >= end), "unexpected motor transition or restart")
    lost = "fault" in z and str(z["fault"]) == "unloaded_stand"
    timed = np.flatnonzero(position)
    if lost:
        require(position[-1], "hold loss without position control")
        timed = timed[:-1]
    motor = _matrix(z, "terminal_trace", (len(timed), 39))
    require(np.array_equal(motor[:, 0], timed), "incomplete restart terminal trace")
    raw = pair[torque, :12]
    _match(pair[torque, 12:], 0., 2.e-7)
    target, actor = raw, None
    if "robust_targets" in z:
        actor = _matrix(z, "robust_targets", (n, 50))
        require(np.array_equal(actor[:, 0], np.arange(n)) and np.array_equal(actor[:, 1], w[:, 1]),
                "actor timeline changed across restart")
        delta = actor[:, 14:26].copy()
        delta[position] = delta[position][:, LEG_ORDER]
        _match(actor[:, 38:], actor[:, 26:38]+delta, 2.e-8)
        _match(actor[torque, 26:38], raw, 2.e-7)
        target = actor[torque, 38:]
    r = rows[:-1][torque]
    dq = r[:, 32:44]
    low = np.clip(23.5*(-1.-dq/30.), -23.5, 0.)
    high = np.clip(23.5*(1.-dq/30.), 0., 23.5)

    def effort(goal):
        demand = 20.*(goal-r[:, 20:32])-.5*dq
        return demand, np.clip(demand, low, high)

    demand, applied = effort(target)
    _match(trace[torque, 3:15], demand, 2.e-5)
    _match(trace[torque, 15:27], applied, 2.e-5)
    _match(w[torque, 7:], applied[:, LEG_ORDER], 2.e-5)
    reference = motor[:, 27:]+motor[:, 15:27]
    output = np.array([position_command(x, actor) for x in motor]).reshape(-1, 12)
    if lost:
        stand, final = _undamped_hold(z, rows, actor)
        reference = np.vstack((reference, stand))
        output = np.vstack((output, final))
    _match(w[position, 7:], output, 2.e-8)

    def changed(matrix, tol):
        return int((np.abs(matrix) > tol).any(axis=1).sum())

    return dict(torque_ticks=int(torque.sum()), position_ticks=int(position.sum()),
                support_ticks=0, peak_support_Nm=0.,
                residual_torque_ticks=changed(applied-effort(raw)[1], 1.e-6),
                residual_position_ticks=changed(output-reference, 2.e-8),
                max_error_Nm=float(np.max(abs(w[torque, 7:]-applied[:, LEG_ORDER]))))
