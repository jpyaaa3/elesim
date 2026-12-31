import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_surface_keep_servo import verify
from workbench.tests.research.analysis.test_go2_gen2_surface_servo import sample_trace


def restarted(policy):
    case = dict(gen2_restart="stand", gen2_terminal="angular135", event_stop=True, path="D2",
                switch=[[150, [0, 0, 0]], [370, [.8, 0, 0]]], n=520)
    one = sample_trace(policy=policy, pitch=False)
    # The two position intervals begin 24 ticks after each release.
    index = np.repeat([0, 2, 1, 3], [174, 196, 174, 196])
    z = {k: x[index].copy() for k, x in one.items() if k not in ("rows", "terminal_trace")}
    z["rows"] = one["rows"][np.r_[index, 4]].copy()
    z["rows"][:, 0] = np.arange(len(index)+1)
    dispatch = np.zeros((len(index), 6))
    dispatch[:, 0] = np.arange(len(index))
    dispatch[:, 1] = -1
    dispatch[150:370, 1] = np.arange(220)
    dispatch[520:, 1] = np.arange(220)
    z["gen2_dispatch"] = dispatch
    if policy:
        z["robust_targets"][:, 0] = dispatch[:, 0]
    pos = np.flatnonzero(index >= 2)
    terminal = one["terminal_trace"][index[pos]-2].copy()
    terminal[:, 0] = pos
    z["terminal_trace"] = terminal
    return case, z


@pytest.mark.parametrize("policy", [True, False])
def test_restart_replays_absolute_physical_ticks(policy):
    case, z = restarted(policy)
    result = verify(z, case)
    assert result["torque_ticks"] == 348
    assert result["position_ticks"] == 392
    assert result["max_error_Nm"] == 0
    assert result["residual_torque_ticks"] == 348*int(policy)
    assert result["residual_position_ticks"] == 392*int(policy)


@pytest.mark.parametrize("k,t,c", [
    ("write", 1, 11), ("write", 200, 8), ("write", 370, 16), ("write", 600, 18),
    ("write", 370, 1), ("write", 213, 0), ("gen2_dispatch", 370, 1),
    ("terminal_trace", 211, 0), ("terminal_trace", 198, 15), ("trace", 388, 16),
    ("pressure_pair", 510, 13), ("robust_targets", 400, 15), ("rows", 290, 0),
])
def test_cannot_hide_changed_tick_between_transfers(k, t, c):
    case, z = restarted(True)
    z[k][t, c] += .1
    with pytest.raises((AssertionError, ValueError)):
        verify(z, case)


def test_regular_stop_keeps_original_validator():
    assert verify(sample_trace(pitch=False), {})["position_ticks"] == 2
