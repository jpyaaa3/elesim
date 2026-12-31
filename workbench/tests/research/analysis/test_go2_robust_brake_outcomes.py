import pytest

from workbench.research.analysis.go2_robust_brake_outcomes import order_effect


def batch(gain, delta, n=364):
    return {"rows":[dict(noise=1,head=3,cmd="WE",off={"release":n},gain=gain,pass_delta=delta)]}


def test_reward_order_can_change_without_success_change():
    result = order_effect(batch(-.02,0),batch(.03,0))
    assert result["reward_flip"]==1 and not result["pass_flip"]
    assert not result["reward_flip_with_pass_change"]
    assert result["reward_flip_median_weaker_gain"]==.02


def test_actual_success_reversal():
    result = order_effect(batch(1.,1),batch(-1.,-1))
    assert result["pass_flip"]==result["reward_flip_with_pass_change"]==1


def test_different_stop_tick_is_not_matched():
    with pytest.raises(ValueError):
        order_effect(batch(.01,1),batch(-.02,-1,n=365))


def test_motion_along_release_heading():
    import numpy as np
    from workbench.research.analysis.go2_robust_brake_outcomes import initial_brake
    states = np.zeros((26,59))
    states[0,56] = -.8
    states[1,6] = 90.
    states[-1,2] = -.110
    states[-1,15] = -.25
    states[2:4,12] = 6.
    x = initial_brake({"rows":states, "robust_targets":np.zeros((25,50))},1)
    assert x["distance_mm"] == pytest.approx(110.)
    assert x["speed_mps"] == pytest.approx(.25)
    assert x["rear_loss_ms"] == 220
