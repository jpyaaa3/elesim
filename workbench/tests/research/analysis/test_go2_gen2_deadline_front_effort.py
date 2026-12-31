"""Front calf work on short synthetic 100 Hz motor traces."""
import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_deadline_clip_clock import LEG_ORDER
from workbench.research.analysis.go2_gen2_deadline_front_effort import limits


def trace(t, steps, base=(0.,0.), residual=(0.,0.), velocity=(0.,0.)):
    k, n = t+8, t+16
    x = np.zeros((n+1,59))
    targets, log, w = np.zeros((n,50)), np.zeros((n,39)), np.zeros((n,19))
    x[:,0] = np.arange(n+1)
    targets[:,0] = np.arange(n)
    w[:,0] = 1.
    # Large unrelated motion before the interval and on a rear calf.
    x[:k,28] = 2.
    x[:,30] = x[:,0]
    x[k+1:,28:30] = np.cumsum(np.broadcast_to(steps,(8,2)),axis=0)
    x[k:-1,40:42] = velocity
    targets[:,26:38] = x[:-1,20:32]
    targets[:,36] += 1.
    targets[:,34:36] += base
    targets[:,22:24] = residual
    targets[:,38:50] = targets[:,26:38]+targets[:,14:26]
    dq = x[:-1,32:44]
    demand = 20.*(targets[:,38:50]-x[:-1,20:32])-.5*dq
    lower = np.clip(23.5*(-1.-dq/30.),-23.5,0.)
    upper = np.clip(23.5*(1.-dq/30.),0.,23.5)
    log[:,3:15] = demand
    log[:,15:27] = np.clip(demand,lower,upper)
    w[:,-12:] = log[:,15:27][:,LEG_ORDER]
    return dict(rows=x,robust_targets=targets,trace=log,write=w)


@pytest.mark.parametrize("t",[2,3])
def test_only_front_calves_and_whole_residual_replacement(t):
    z = trace(t,[.01,-.02],base=[.05,.10],residual=[.01,-.01])
    actual,low,high = limits(z,t)
    assert actual == pytest.approx(8*(.01*1.2-.02*1.8))
    # ±0.8 Nm about uncorrected CTS, not about the recorded residual.
    assert low == pytest.approx(8*(.01*.2-.02*2.8))
    assert high == pytest.approx(8*(.01*1.8-.02*1.2))


def test_per_tick_relaxation_does_not_cancel_opposite_displacements():
    z = trace(1,[[.01,0.],[-.01,0.]]*4)
    assert limits(z,1) == pytest.approx((0.,-.064,.064))


def test_bounds_clip_pd_torque_before_multiplying_by_travel():
    # At ±15 rad/s the outward torque is limited to ±11.75 Nm.
    z = trace(2,[.01,-.01],base=[.95,-.95],velocity=[15.,-15.])
    assert limits(z,2) == pytest.approx((.16*11.5,.16*10.7,.16*11.75))


def test_invalid_window_mode_or_motor_record_cannot_be_measured():
    z = trace(3,[.01,0.])
    for bad in (-1,4,3.5):
        with pytest.raises(ValueError,match="incomplete"):
            limits(z,bad)
    z["write"][-1,1] = z["robust_targets"][-1,1] = 1.
    z["write"][-1,-12:] = z["robust_targets"][-1,-12:]
    with pytest.raises(ValueError,match="position control"):
        limits(z,3)
    z["write"][-2,-1] += 1.
    with pytest.raises(AssertionError):
        limits(z,3)
