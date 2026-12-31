"""Motor-boundary checks for the research-only 50 Hz correction."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_control import (
    LEG_ORDER, Pulse, RobustControl, bounded, yaw_basis,
)


def sample():
    feet = np.array([[[.2, .14, .02], [.2, -.14, .02],
                      [-.2, .14, .02], [-.2, -.14, .02]]])
    return SimpleNamespace(
        feet=feet, q=np.array([[0.]*4+[.8]*4+[-1.5]*4]), dq=np.zeros((1, 12)),
        rpy=np.zeros((1, 3)), omega=np.zeros((1, 3)), world_velocity=np.zeros((1, 3)),
        rot=Rotation.from_euler("xyz", [[0., 0., 0.]]), loads=np.full((1, 4), 49.),
    )


def test_zero_target_exact():
    control = RobustControl({"mode": "zero"})
    q = np.arange(12, dtype=np.float32)
    for i in range(4):
        assert control.target(i, sample(), np.zeros(3), q, i > 0, "test") is q
    assert control.export()["robust_targets"].shape == (4, 50)
    assert control.export()["robust_feedback"].shape == (4, 52)


def test_odd_switch_holds_in_physical_joint_order():
    c = RobustControl(dict(mode="pulse", joint=9, amplitude=.04, begin=0, end=4))
    x = np.zeros(12)
    for i, expected in enumerate([.01, .01, .02, .02, .01, .01, 0., 0.]):
        y = c.target(i, sample(), np.zeros(3), x, i > 0, "test")
        reference = x.copy()
        reference[9] = expected
        np.testing.assert_allclose(y, reference[LEG_ORDER] if i else reference, atol=1.e-12)
    with pytest.raises(ValueError):
        c.target(9, sample(), np.zeros(3), x, True, "test")


@pytest.mark.parametrize("bad", [dict(begin=1), dict(end=0), dict(amplitude=.04001),
                                 dict(joint=12), dict(joint=-1), dict(ignore=True)])
def test_invalid_interventions(bad):
    with pytest.raises(ValueError):
        Pulse({**dict(mode="pulse", begin=0, end=6, amplitude=.01, joint=9), **bad})


def test_action_projection():
    previous = np.zeros(12)
    for _ in range(7):
        previous = bounded(np.full(12, 1.), previous)
    np.testing.assert_array_equal(previous, [.04]*12)
    with pytest.raises(ValueError):
        bounded(np.full(12, np.nan), previous)


def test_unloaded_limbs_and_reflection():
    s = sample()
    a = yaw_basis(s)
    assert np.any(a)
    assert np.allclose(a[:4], a[[1, 0, 3, 2]])
    assert np.allclose(a[4:], -a[[5, 4, 7, 6, 9, 8, 11, 10]])
    s.loads[0, :2] = 0.
    assert not yaw_basis(s)[LEG_ORDER[:6]].any()
    s.loads[0, 2] = 0.
    assert not yaw_basis(s).any()
