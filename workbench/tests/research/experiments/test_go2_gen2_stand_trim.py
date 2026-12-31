import numpy as np
import pytest
from workbench.research.experiments.go2_gen2_stand_trim import StandTrim, inputs
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


def test_quiet_hold_trim():
    s,b=setup_brake()
    feedback=StandTrim(b.ref)
    assert inputs(s).shape==(40,)
    assert not feedback.apply(s).any()
    s.rpy[0,1]+=.02
    feedback=StandTrim(b.ref)
    first=feedback.apply(s)
    for _ in range(20):
        last=feedback.apply(s)
    assert 0<max(abs(last))<=.005000000001
    np.testing.assert_allclose(first*20,last)
    s.rpy[0,1]-=.04
    np.testing.assert_allclose(feedback.apply(s),-last)
    s.loads[0,2]=5.
    assert not feedback.apply(s).any() and feedback.age==0
    s.loads[0,2]=35.
    s.omega[0,0]=.16
    assert not feedback.apply(s).any()
    s.omega[0,0]=np.nan
    with pytest.raises(ValueError):
        feedback.apply(s)


def test_settled_trim_preserves_contact_speed_and_joint_bounds():
    from workbench.research.experiments.go2_gen2_settled_trim import SettledTrim
    for error in (-1.25, -.85, -.65, 0., .65, .85, 1.25):
        s, brake = setup_brake()
        s.rpy[0, 1] += np.deg2rad(error)
        old, new = StandTrim(brake.ref), SettledTrim(brake.ref)
        for tick in range(1, 22):
            before, after = old.apply(s), new.apply(s)
            assert max(abs(after)) <= .005 * min(1., tick / 20.) + 1.e-12
            if abs(error) <= .70:
                np.testing.assert_array_equal(before, after)
            else:
                gain = 1. + .5625 * min(1., (abs(error) - .70) / .30)
                np.testing.assert_allclose(after, before * min(gain, .005 / max(abs(before))))
        s.world_velocity[0, 0] = .036
        assert not new.apply(s).any() and new.age == 0
        s.world_velocity[:] = 0.
        s.loads[0, 3] = 5.
        assert not new.apply(s).any() and new.age == 0
