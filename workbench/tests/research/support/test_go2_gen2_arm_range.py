from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support.go2_gen2_arm_range import (
    ACCEL, HOME, SPEED, TRACKING, excluded_band, excursion, joints, segments,
)


def test_complete_return_and_clock():
    path = excursion()
    assert np.array_equal(path, path[::-1])
    assert np.array_equal(path[0], HOME)
    lengths = [len(q)-1 for q, _ in segments()]
    assert len(path) == 2*sum(lengths)+1
    speed = np.diff(np.vstack((path[0], path, path[-1])), axis=0)*100.
    assert (abs(speed) <= .80*np.asarray(SPEED)).all()
    assert (abs(np.diff(speed, axis=0))*100 <= ACCEL).all()
    for q, fraction in segments():
        assert np.all(fraction[np.ptp(q, axis=0) > 0] >= .20)
    assert np.allclose(path.min(axis=0), joints(-129, -89, -179, -179))
    assert np.allclose(path.max(axis=0), joints(-1, 89, 173, 179))
    with pytest.raises(ValueError):
        joints(1, 0, 0, 0)


def test_exclusion_requires_full_box():
    guard = SimpleNamespace(pairs=[("housing", "node4")], uncertainty=np.array(TRACKING),
                            bounds=np.array([[-.13, 0], [-np.pi/2, np.pi/2],
                                             [-np.pi/5, np.pi/5], [-np.pi/5, np.pi/5]]),
                            pair_lipschitz=np.array([[0., 1., 1., 0.]]),
                            pair_clearances=lambda q: [-.2], required_gap=[0.])
    assert not excluded_band(guard, budget=1)["excluded"]
    result = excluded_band(guard)
    assert result["excluded"] and result["upper_margin_mm"] < 0
    guard.pair_clearances = lambda q: [q[1]-1.50]
    assert not excluded_band(guard)["excluded"]
    guard.pair_lipschitz[0, 3] = .01
    with pytest.raises(ValueError):
        excluded_band(guard)
