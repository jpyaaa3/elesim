from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_floor_gap import FloorGap


def observe():
    feet = np.zeros((1, 4, 3))
    feet[0, :, 2] = [.0215, .021, .022, .0215]
    return SimpleNamespace(feet=feet, loads=np.array([[83., 86., 0., 19.]]))


def test_first_settle_sample_limits_all_axes_together_without_sensor_writes():
    s = observe()
    control = FloorGap()
    goal = np.array([[.012, -.016, -.015], [0., 0., 0.], [.01, 0., -.003], [0., .002, 0.]])
    inputs = (s.feet, s.loads, goal)
    copies = [x.copy() for x in inputs]
    result = control.apply(s, goal)
    assert control.scale == pytest.approx(.003 / .025)
    assert control.losses == 1
    np.testing.assert_allclose(result, goal * control.scale)
    assert np.linalg.norm(result, axis=1).max() == pytest.approx(.003)
    for x, saved in zip(inputs, copies, strict=True):
        np.testing.assert_array_equal(x, saved)


def test_repeated_contact_loss_counts_ticks_and_never_gates_the_limit():
    control = FloorGap()
    s = observe()
    s.feet[0, :, 2] = .021
    goal = np.full((4, 3), -.01)
    for rear in [(0., 19.), (70., 3.), (16., 39.)] * 3:
        s.loads[0, 2:] = rear
        out = control.apply(s, goal)
        assert np.linalg.norm(out, axis=1).max() == pytest.approx(.002)
    assert control.losses == 6
    s.loads[0, 2:] = 5.
    s.feet[0, 2, 2] += .04
    assert control.apply(s, goal) is goal
    assert control.losses == 7 and control.scale == 1.
    zero = np.zeros_like(goal)
    assert control.apply(s, zero) is zero


@pytest.mark.parametrize("field", ["feet", "loads", "adjust"])
@pytest.mark.parametrize("invalid", [None, np.nan, np.inf, -np.inf])
def test_rejects_invalid_observations_without_changing_diagnostics(field, invalid):
    s = observe()
    s.adjust = np.ones((4, 3)) * -.03
    control = FloorGap()
    control.apply(s, s.adjust)
    initial = control.scale, control.losses
    x = getattr(s, field)
    if invalid is None:
        setattr(s, field, x.reshape(-1))
    else:
        x.flat[0] = invalid
    with pytest.raises(ValueError):
        control.apply(s, s.adjust)
    assert (control.scale, control.losses) == initial
