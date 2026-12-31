"""The first measured touchdown must not retract a still-unconfirmed hind toe."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_landing_preload import preserve_late, preserve_pending


def touchdown(leg, done, step):
    previous = np.array([.4, .6, 1., 1.])
    current = previous - .2
    brake = SimpleNamespace(leg=leg, bearing=1, step=step, swing_ticks=12,
                            done=done, floor_weight=current)
    active = [*done, leg]
    delta = np.array([[.012, -.004, -.020], [-.014, .022, -.013],
                      [-.015, -.047, -.0412], [.020, -.016, -.0355]])
    adjust = current[active, None] * delta[active]
    return brake, previous, active, delta, adjust


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize("step", [12, 16, 31])
@pytest.mark.parametrize("count", range(4))
def test_only_pending_hind_z_keeps_previous_weight(leg, step, count):
    done = [leg ^ 1, 1, 0][:count]
    b, previous, active, delta, adjust = touchdown(leg, done, step)
    expected = adjust.copy()
    expected[active.index(leg), 2] = delta[leg, 2]
    for a in (b.floor_weight, previous, delta, adjust):
        a.flags.writeable = False
    result = preserve_pending(b, previous, active, delta, adjust)
    np.testing.assert_array_equal(result, expected)
    assert b.leg == leg and b.bearing == 1 and b.done == done
    assert b.floor_weight[leg] == .8 and active == [*done, leg]
    assert not np.shares_memory(result, adjust)


@pytest.mark.parametrize("leg,bearing,step",
                         [(0, 1, 12), (1, 1, 12), (None, 1, 12),
                          (2, 0, 12), (2, 2, 12), (2, 1, 11)])
def test_no_change_outside_pending_hind_touchdown(leg, bearing, step):
    b, previous, active, delta, adjust = touchdown(2, [3, 0, 1], step)
    b.leg, b.bearing = leg, bearing
    assert preserve_pending(b, previous, active, delta, adjust) is adjust


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize("step,done,reach,active_hold", [
    (12, 2, .050, False), (13, 0, .040, False), (13, 1, .040, False),
    (13, 2, .025, False), (13, 3, .022, False), (13, 2, .0355, True),
    (15, 3, .0412, True)])
def test_large_retraction_only_after_pair_and_missed_touchdown(leg, step, done, reach, active_hold):
    b, previous, active, delta, adjust = touchdown(leg, [leg ^ 1, 0, 1][:done], step)
    delta[leg, 2] = -reach
    adjust[-1, 2] = -reach*b.floor_weight[leg]
    for value in (previous, delta, adjust, b.floor_weight):
        value.flags.writeable = False
    result = preserve_late(b, previous, active, delta, adjust)
    if active_hold:
        assert result[-1, 2] == -reach
        np.testing.assert_array_equal(result[:-1], adjust[:-1])
        np.testing.assert_array_equal(result[-1, :2], adjust[-1, :2])
    else:
        assert result is adjust
    b.bearing = 2
    assert preserve_late(b, previous, active, delta, adjust) is adjust


def test_preserves_partial_weight_and_normal_decay_after_confirmation():
    b, previous, active, delta, adjust = touchdown(2, [3, 0], 16)
    previous[2] = .7
    b.floor_weight[2] = .5
    adjust[-1] = .5 * delta[2]
    result = preserve_pending(b, previous, active, delta, adjust)
    assert result[-1, 2] == pytest.approx(.7 * delta[2, 2])
    previous = b.floor_weight
    b.floor_weight = np.maximum(0., previous - .2)
    b.bearing, b.leg = 0, None
    ordinary = b.floor_weight[active, None] * delta[active]
    assert preserve_pending(b, previous, active, delta, ordinary) is ordinary
    assert ordinary[-1, 2] == pytest.approx(.3 * delta[2, 2])


def test_unchanged_when_no_retraction_or_inactive():
    b, previous, active, delta, adjust = touchdown(3, [0], 12)
    other = adjust[:1]
    assert preserve_pending(b, previous, active[:1], delta, other) is other
    previous[3] = .5
    assert preserve_pending(b, previous, active, delta, adjust) is adjust
    previous[3] = 1.
    delta[3, 2] = 0.
    adjust[-1, 2] = 0.
    assert preserve_pending(b, previous, active, delta, adjust) is adjust


@pytest.mark.parametrize('leg', [2, 3])
def test_pending_weight_avoids_retraction_then_decays_once(leg):
    from workbench.research.experiments.go2_gen2_landing_preload import pending_floor_weight
    b, previous, active, delta, _ = touchdown(leg, [leg ^ 1, leg - 2], 18)
    delta[leg] = [-.034168, -.05, -.05]
    current = b.floor_weight
    current.flags.writeable = False
    result = pending_floor_weight(b, previous, current, delta)
    np.testing.assert_array_equal(result[active[:-1]], current[active[:-1]])
    np.testing.assert_array_equal(result[leg] * delta[leg], delta[leg])
    assert b.bearing == 1 and current[leg] == .8
    b.leg, b.bearing = None, 0
    after = pending_floor_weight(b, result, np.maximum(result - .2, 0), delta)
    assert after[leg] == .8


@pytest.mark.parametrize('leg,done,age,bearing,reach', [
    (2, [3], 18, 1, .05), (1, [3, 0], 18, 1, .05),
    (2, [3, 0], 12, 1, .05), (2, [3, 0], 18, 0, .05),
    (2, [3, 0], 18, 2, .05), (2, [3, 0], 18, 1, .025)])
def test_no_pending_weight_outside_late_retraction(leg, done, age, bearing, reach):
    from workbench.research.experiments.go2_gen2_landing_preload import pending_floor_weight
    b, previous, _, delta, _ = touchdown(leg, done, age)
    b.bearing = bearing
    delta[leg, 2] = -reach
    assert pending_floor_weight(b, previous, b.floor_weight, delta) is b.floor_weight


@pytest.mark.parametrize("leg", [2, 3])
def test_pair_keeps_late_reach_only_until_actual_front_swing(leg):
    from workbench.research.experiments.go2_gen2_landing_preload import paired_floor_weight
    b, prev, _, delta, _ = touchdown(leg, [leg ^ 1, leg - 2], 18)
    first = paired_floor_weight(b, prev, b.floor_weight, delta)
    assert first[leg] == 1.
    b.done.append(leg)
    b.leg, b.bearing, b.phase = None, 0, "transfer"
    for _ in range(3):
        w = paired_floor_weight(b, first, b.floor_weight, delta)
        assert w[leg] == 1. and w[leg ^ 1] == b.floor_weight[leg ^ 1]
        assert b.bearing == 0 and b.leg is None
    b.leg = 3 - leg
    assert paired_floor_weight(b, w, b.floor_weight, delta) is b.floor_weight
    assert b.pending_hind is None


@pytest.mark.parametrize("rear,sign", [(3, -1), (2, 1)])
@pytest.mark.parametrize("delay,swing,rate,expected", [
    (2, 14, .2, 13), (1, 14, .2, 14), (2, 10, .2, 10), (2, 14, -.2, 14)])
def test_late_diagonal_respects_support_wait_and_front_limit(rear, sign, delay, swing, rate, expected):
    from workbench.research.experiments.go2_gen2_landing_preload import debit_forefoot_wait
    b = SimpleNamespace(guarded=True, done=[rear], leg=None, phase='transfer',
                        front_ticks=10, swing_ticks=swing, step=0)
    sample = SimpleNamespace(rpy=np.array([[sign*.04, 0, 0]]), omega=np.array([[sign*rate, 0, 0]]))
    for _ in range(delay):
        debit_forefoot_wait(b, sample)
        assert b.leg is None and b.swing_ticks == swing
    b.leg = 3-rear
    debit_forefoot_wait(b, sample)
    b.step = 1
    debit_forefoot_wait(b, sample)
    assert b.swing_ticks == expected


@pytest.mark.parametrize('leg', [2, 3])
def test_unloaded_search_respects_ramp_and_does_not_authorize_lift(leg):
    from workbench.research.experiments.go2_gen2_landing_preload import search_load
    b = SimpleNamespace(leg=leg, done=[leg ^ 1, leg-2], swing_ticks=12, step=13, bearing=0)
    s = SimpleNamespace(loads=np.zeros((1, 4)))
    assert search_load(b, s) == 0.
    b.step = 14
    assert [search_load(b, s) for _ in range(7)] == [2, 4, 6, 8, 10, 12, 12]
    assert b.bearing == 0 and b.search_hind == b.leg == leg
    s.loads[0, leg] = 18.
    assert search_load(b, s) == 12.
    b.done.append(leg)
    b.leg = None
    assert [search_load(b, s) for _ in range(7)] == [10, 8, 6, 4, 2, 0, 0]
