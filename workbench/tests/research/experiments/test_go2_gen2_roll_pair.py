import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, mirror
from workbench.research.experiments.go2_gen2_roll_pair import roll_target, vertical_pair
from workbench.tests.research.experiments.test_go2_gen2_pitch_support import sample


@pytest.mark.parametrize("loads", [[95, 65, 0, 80], [100, 80, 90, 60], [0, 65, 0, 80]])
def test_roll_couple(loads):
    values = []
    for side in (1, -1):
        s = sample(loads, reflected=side < 0)
        assert not roll_target(s, [0, side*.35, .8]).any()
        s.rpy[0, 0] = side*.18
        s.rot = Rotation.from_euler("xyz", s.rpy).inv()
        z = vertical_pair(s.rpy[0], s.omega[0], s.loads[0], s.feet[0])
        np.testing.assert_array_equal(z.reshape(2, 2).sum(1), 0.)
        assert np.all(abs(z) <= .15*np.maximum(0, s.loads[0]-5))
        assert np.all(z[::2]*side >= 0)
        assert np.linalg.norm(s.feet[0, :, :2].T @ z) <= 3.000001
        assert not roll_target(s, [0, 0, 0]).any()
        delta = roll_target(s, [0, side*.35, side*.8])[LEG_ORDER]
        assert abs(delta).max() <= .050001
        assert bool(delta.any()) == bool(loads[0])
        values.append(delta)
    np.testing.assert_allclose(mirror(values[0]), values[1], atol=1.e-12)


@pytest.mark.parametrize("side", [1, -1])
def test_diagonal_moment_and_adverse_pitch(side):
    s = sample([120., 0., 0., 80.], reflected=side < 0)
    angles = np.array([side*.18, .04, s.rpy[0, 2]])
    feet, loads = s.feet[0], s.loads[0]
    z = vertical_pair(angles, np.zeros(3), loads, feet)
    assert z.sum() == 0 and not z[loads == 0].any()
    assert side*z[::2].sum() > 0
    lever = Rotation.from_euler("z", -angles[2]).apply(feet).T @ z
    assert 0 < lever[0] <= 2.000001
    assert np.linalg.norm(lever[:2]) <= 3.000001
    assert not vertical_pair(angles, [0., 2., 0.], loads, feet).any()
