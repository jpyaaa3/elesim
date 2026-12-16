"""A certified straight joint segment stays straight under delayed feedback."""
import numpy as np
import pytest
from elesim_pilot.robot.arm.approach import JointApproach


@pytest.mark.parametrize("delta", [-.108, .108, 0.])
def test_linear_reference_is_signed_and_tapers_to_rest_at_both_endpoints(delta):
    start = np.array([-.12, 0., 0., 0.])
    motion = JointApproach(start, start + [delta, .7, .2, .4])
    actual = start.copy()
    velocities = [motion.linear_velocity_reference()]
    for _ in range(1000):
        actual = motion.step(actual, .05)
        velocities.append(motion.linear_velocity_reference())
        if motion.fraction == 1.:
            break
    else:
        pytest.fail(f"arm approach stalled at fraction {motion.fraction} for travel {delta} m")
    assert velocities[0] == 0.
    assert velocities[-1] == pytest.approx(0., abs=1e-12)
    nominal = np.sign(delta) * .005  # Linear travel is the limiting axis for both nonzero cases.
    assert max(np.abs(velocities)) == pytest.approx(abs(nominal))
    assert np.all(np.array(velocities) * delta >= 0)


def test_different_axis_travel_times_do_not_leave_the_certified_segment():
    start=np.array([-.12,0.,-.59,.59]);goal=np.array([-.08,1.,-.2,.1])
    motion=JointApproach(start,goal);actual=start.copy();previous=start.copy()
    for _ in range(1000):
        command=motion.step(actual,.05)
        fractions=(command-start)/(goal-start)
        np.testing.assert_allclose(fractions,np.repeat(motion.fraction,4),atol=1e-12)
        assert np.all(abs(command-previous)<=np.array([.005,.04,.04,.04])*.05+1e-12)
        actual=command;previous=command
        if motion.fraction==1:break
    np.testing.assert_allclose(actual,goal)


def test_commands_wait_for_delayed_measurements_and_keep_the_same_tracking_gate():
    start=np.array([-.12,0.,-.59,.59]);goal=np.array([-.06,.4,-.2,.1])
    motion=JointApproach(start,goal)
    for _ in range(30):motion.step(start,.05)
    assert 0<motion.fraction<.1
    assert np.all(abs(motion.command-start) <= np.array([.0008, .012, .012, .012]) + 1e-12)
    fraction=motion.fraction
    for _ in range(30):motion.step(start,.05)
    assert motion.fraction==pytest.approx(fraction)
    actual=motion.command.copy();motion.step(actual,.05)
    assert motion.fraction>fraction
    actual=motion.command.copy();actual[0]-=.0011
    with pytest.raises(RuntimeError,match='follow'):
        motion.step(actual,.05)
