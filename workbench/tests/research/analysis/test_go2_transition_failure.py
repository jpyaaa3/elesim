"""Conservative eligibility for a changed third toe, not a physics outcome."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.analysis.go2_transition_failure import (
    candidate, front_only_ticks, heading_peak, prefer_hind, state_trace,
)


@pytest.mark.parametrize('margins, spans, verdict', [
    ([[37., 56.], [39., 75.]], [[59., 39.], [58., 39.]], True),
    ([[37., 36.], [39., 75.]], [[59., 39.], [58., 39.]], False),
    ([[-np.inf, -np.inf], [29.36, 29.39]], [[65., 41.], [65., 41.]], False),
    ([[-1., 55.], [39., 75.]], [[59., 39.], [58., 39.]], False),
    ([[37., 56.], [39., 75.]], [[39., 39.], [58., 39.]], False),
    ([[37., np.nan], [39., 75.]], [[59., 39.], [58., 39.]], False),
])
def test_both_feasible_and_strictly_better_in_both_measurements(margins, spans, verdict):
    assert prefer_hind(np.array(margins), np.array(spans)) is verdict


@pytest.mark.parametrize('fore', [0, 1])
def test_left_right_equivalence_and_long_swing_required(fore):
    brake = SimpleNamespace(targets=np.zeros((4, 3)), swing_speed=1.32, front_ticks=10,
                            done=[2+fore, fore^1], leg=fore,
                            _support=lambda s, i: .040 if i < 2 else .060)
    feet = np.zeros((1, 4, 3))
    feet[0, fore, 0] = .06
    feet[0, 3-fore, 0] = .04
    s = SimpleNamespace(feet=feet)
    assert candidate(brake, s, s, 12)['proposed']
    assert not candidate(brake, s, s, 10)['proposed']
    brake.leg = 3-fore
    assert not candidate(brake, s, s, 12)['proposed']
    brake.leg = fore
    brake.swing_speed = None
    assert not candidate(brake, s, s, 12)['proposed']


def test_two_front_ticks_apply_only_before_actual_catch():
    fore = [60., 60., 5., 4.]
    third = [38., 40., 16., 0.]
    other = [30., 0., 0., 40.]
    for rows, target in (([third, fore, fore], 0), ([fore, other, third], 0),
                         ([fore, fore, third], 2)):
        assert front_only_ticks(np.asarray(rows)) == target


def test_replay_units_and_unregistered_odd_schedule():
    r = np.zeros((400, 59))
    r[0, 6] = 90.
    r[0, 10] = 52.
    r[0, 55] = .23
    np.testing.assert_allclose(state_trace(r)[0, [5, 6, 51]], [np.pi/2., 52., .23])
    with pytest.raises(ValueError):
        heading_peak(dict(n=399, switch=[[202, [0., 0., .8]]]), r)
