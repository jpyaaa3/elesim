import numpy as np
import pytest

from workbench.research.analysis.go2_robust_stand_credit import settle_limits


def test_floor_decay_uses_history_before_the_current_write():
    s = np.zeros((10, 52))
    s[:, 12:16] = 50.
    s[4, 12] = 0.
    phases = np.array(['place_FR'] * 5 + ['settle'] * 4 + ['hold'])
    assert settle_limits(s, phases, dict(rpy=np.zeros(3))) == [['floor']] * 4
    phases[8] = 'hold'
    with pytest.raises(ValueError, match='handoff mismatch'):
        settle_limits(s, phases, dict(rpy=np.zeros(3)))


def test_handoff_uses_servo_reference_and_first_hold_only():
    s = np.zeros((8, 52))
    s[:, 12:16] = 50.
    s[5, 3] = -.038
    s[5, 6] = .10
    s[7, 6] = .2
    phases = np.array(['place_FL']*5 + ['settle', 'hold', 'hold'])
    assert settle_limits(s, phases, dict(rpy=np.zeros(3))) == [['tilt','speed']]
    assert settle_limits(s, phases, dict(rpy=np.array([-.006, 0., 0.]))) == [['speed']]
