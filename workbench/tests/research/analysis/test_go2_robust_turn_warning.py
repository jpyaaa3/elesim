import numpy as np
import pytest

from workbench.research.analysis.go2_robust_turn_warning import estimate


def test_compensate_age_and_rotate_world_pitch_rate():
    feedback = np.zeros((21,52))
    clock = np.tile(np.arange(21)[:,None], (1,4))
    clock[20,3] = 18
    feedback[20,[3,4,10,11]] = np.pi/2, .1, .4, -.5
    result = estimate(feedback,clock,0,20)
    assert result["lag"] == 2
    assert result["pitch"] == pytest.approx(np.rad2deg(.1))
    assert result["forecast"] == pytest.approx(np.rad2deg(.13))


@pytest.mark.parametrize("stamp", [17,21])
def test_reject_stale_or_future(stamp):
    clock = np.zeros((21,4),int)
    clock[-1,3] = stamp
    with pytest.raises(ValueError):
        estimate(np.zeros((21,52)),clock,0,20)


def support():
    z = dict(entry=0, domain_sensed=np.zeros((6,52)),
             sensor_timestamp=np.repeat(np.arange(6)[:,None],4,axis=1),
             stages=np.array(["transfer","place_RL","place_RL","place_FR","place_FR","hold"]),
             landing_log=np.array([[3,3,2,1,0,4,1,1,20,20,20],[4,4,3,1,1,4,1,1,20,20,20]]))
    s = z["domain_sensed"]
    s[:,2] = .33
    s[:,6:10] = 50
    s[:,40:] = [.2,.13,.02,.2,-.13,.02,-.2,.13,.02,-.2,-.13,.02]
    return z


def test_second_step_excludes_wait_and_rejected_step():
    from workbench.research.analysis.go2_robust_turn_warning import second_step
    z = support()
    assert second_step(z,0)["age"] == 4
    z["landing_log"][1,7] = 0
    assert second_step(z,0) is None


@pytest.mark.parametrize("k", [3,4])
def test_second_step_rejects_missing_support(k):
    from workbench.research.analysis.go2_robust_turn_warning import second_step
    z = support()
    z["domain_sensed"][k,8] = 0.
    with pytest.raises(ValueError):
        second_step(z,0)
