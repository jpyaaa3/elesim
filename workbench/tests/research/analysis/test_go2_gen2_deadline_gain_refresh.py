import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_gain_refresh as refresh


def test_exact_sensor_history():
    obs = np.zeros((3, 52))
    obs[0, 2] = .8
    obs[:, [12, 15]] = 50.
    sensors = np.zeros((3, 26))
    sensors[:, 0] = np.arange(3)
    sensors[:, 2] = -.065
    trace = dict(robust_feedback=obs, robust_phase=["walk", "decel", "decel"],
                 rl_options=[], rl_sensors=sensors)
    f = refresh.features(trace, 3)
    assert list(f) == [0, 2]
    assert f[2][refresh.FEATURES.index("support_side")] == 1.
    assert f[2][refresh.FEATURES.index("slide")] == 0.
    trace["rl_options"] = [np.r_[2, np.zeros(6), f[2]]]
    refresh.features(trace, 3)
    sensors[2, 2] = 0.
    with pytest.raises(AssertionError):
        refresh.features(trace, 3)
    sensors[2, 1] = 3.
    with pytest.raises(ValueError):
        refresh.features(trace, 3)


@pytest.mark.parametrize("tick", [0, 2, 3, None])
def test_causal_cutoff(tick):
    rows = np.full((25, 14), 6.)
    deltas = np.zeros((24, 2))
    deltas[2:, 0] = .04
    if tick is not None:
        rows[1+tick, 12:14] = 5.
    metrics = refresh.timing(rows, 1, deltas)
    assert metrics["first_change_ms"] == 20
    assert metrics["first_low_ms"] == (None if tick is None else tick*10)
    assert metrics["pre_low_nm"] == (None if tick is None else (.04 if tick > 2 else 0.))
