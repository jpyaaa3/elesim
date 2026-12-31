"""Speed feedback is bounded, causal and resets across command breaks."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support.go2_gen2_deadline_speed import MODES, SpeedGuard


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("sign", [-1., 1.])
def test_guard(mode, sign):
    x = SpeedGuard(mode)
    u = np.array([.8*sign, 0., .8])
    s = SimpleNamespace(rpy=np.array([[0., .14, np.pi/2]]),
                        world_velocity=np.array([[3., .8*sign+.15, 0.]]),
                        loads=np.array([[90., 90., 10., 10.]]))
    for k in range(100):
        r = x.apply(k, u, s, u.copy())
        np.testing.assert_array_equal(r[1:], u[1:])
        if k < 39:
            np.testing.assert_array_equal(r, u)
    expected = 0. if mode in ("reserve", "front") and sign < 0 else (-.05 if sign < 0 or mode == "track"
                                                          else -.07 if mode in ("reserve", "support") else -.08)
    assert r[0]-u[0] == pytest.approx(expected)
    assert np.max(abs(np.diff(np.asarray(x.trace)[:, 5]))) <= .00200001
    np.testing.assert_array_equal(x.apply(104, u, s, u.copy()), u)
    lateral = np.array([0., .35, .8])
    np.testing.assert_array_equal(x.apply(105, lateral, s, lateral.copy()), lateral)
    assert not x.history
