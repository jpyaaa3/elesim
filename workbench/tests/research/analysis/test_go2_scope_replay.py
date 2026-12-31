"""Ensure archived 20 ms inputs and causal timing stay separate from outcomes."""
import numpy as np
import pytest

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER
from workbench.research.experiments.go2_compound_finish import LoadedFinish
from workbench.research.experiments.go2_repair_finish import RepairFinish
from workbench.research.analysis.go2_scope_replay import (
    braking, check_write, observation, timing,
)


def test_restore_delivered_precision_without_extrapolating_gyro_or_feet():
    x = np.linspace(0., .3, 52, dtype=np.float32).astype(float)
    x[13:16] += 1.e-11
    x[40:] += 1.e-10
    packet = observation(x)
    assert packet.pos.dtype == packet.q.dtype == packet.dq.dtype == np.float32
    assert packet.omega.dtype == packet.feet.dtype == np.float64
    np.testing.assert_array_equal(packet.omega[0], x[13:16])
    np.testing.assert_array_equal(packet.feet[0].ravel(), x[40:])
    np.testing.assert_array_equal(packet.loads[0], x[6:10])
    np.testing.assert_allclose(packet.rpy[0], x[3:6], rtol=0., atol=1.e-15)
    x[16] += 1.e-10
    with pytest.raises(ValueError, match='precision'):
        observation(x)
    with pytest.raises(ValueError):
        observation(x[:50])
    x[13] = np.nan
    with pytest.raises(ValueError):
        observation(x)


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('direction', ['WE', 'SE', 'DE', 'AQ'])
def test_routes_retain_distinct_forward_reverse_lateral_policies(direction, enabled):
    x = observation(np.zeros(52))
    c = dict(path='D2', key=direction, delay=2, observation_lead='admit',
             event_stop=dict(power=4.5), reverse_stop=dict(power=2.),
             reverse_turn=True, turn_swing_speed=1.32, lateral_limit=.23)
    ref = dict(joints=np.zeros(12), kp=np.ones(12)*90, kd=np.ones(12)*6,
               feet=np.tile([0., 0., -.3], (4, 1)))
    controller = braking(c, np.zeros(12), ref, enabled, x)
    assert isinstance(controller, LoadedFinish)
    assert isinstance(controller, RepairFinish) == (direction[0] in 'WS')
    assert hasattr(controller, 'projection') == enabled
    if direction[0] in 'WS':
        assert controller.power == (4.5 if direction[0] == 'W' else 2.)
    for change in (dict(delay=1), dict(arm_settle={}), dict(path='D0')):
        with pytest.raises(ValueError):
            braking(dict(c, **change), np.zeros(12), ref, enabled, x)


def test_compare_both_write_types_and_reject_shifted_landing_clock():
    tau = np.arange(12.)
    output = np.r_[1., 0., np.zeros(5), tau[LEG_ORDER]]
    assert check_write(output, tau, None, 'catch', 'zero') == 0.
    with pytest.raises(ValueError, match='write mismatch'):
        check_write(output, tau+1.e-7, None, 'catch', 'zero')
    goal = output[7:].copy()
    with pytest.raises(ValueError, match='write kind'):
        check_write(output, tau, goal, 'settle', 'settle')
    output[1] = 1.
    with pytest.raises(ValueError, match='timeline'):
        check_write(output, tau, goal, 'settle', 'hold')
    assert check_write(output, tau, goal-1.e-7, 'hold', 'hold') == pytest.approx(1.e-7)
    with pytest.raises(ValueError, match='write mismatch'):
        check_write(output, tau, goal-1.e-4, 'hold', 'hold')


def test_write_at_observed_stand_revocation_cannot_repair_that_sample():
    event = timing([466, 467, 468], 466)
    assert event['advance_ticks'] == 0 and event['earliest_effect'] == 467
    assert not event['before_violation']
    assert timing([465], 466)['before_violation']
    assert timing([468], 501)['advance_ticks'] == 33
    assert timing([], 466)['before_violation'] is None
    assert timing([470], None)['before_violation'] is None
