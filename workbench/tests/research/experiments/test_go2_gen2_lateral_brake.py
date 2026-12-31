import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, mirror
from workbench.research.experiments.go2_gen2_lateral_brake import LateralBrake
from workbench.tests.research.experiments.test_go2_gen2_pitch_support import sample


def motion(side, roll):
    s = sample([110., 0., 0., 85.], reflected=side < 0)
    s.rpy[0, 0] = side*np.deg2rad(roll)
    s.world_velocity = Rotation.from_euler("z", s.rpy[:, 2]).apply([0., -.4*side, 0.])
    return s


@pytest.mark.parametrize("roll", [4, 15])
def test_brake_mirror_and_release(roll):
    outputs = []
    for side in (1, -1):
        s = motion(side, roll)
        b = LateralBrake()
        cmd = np.array([0., side*.35, .8*side])
        assert not b.update(s, -cmd).any()
        result = b.update(s, cmd)[LEG_ORDER]
        assert abs(result).max() <= .075001
        assert bool(result.any()) == (roll < 10)
        assert not result.reshape(4, 3)[s.loads[0]==0].any()
        outputs.append(result)
        s.world_velocity *= -1
        assert not b.update(s, cmd).any()
        s.world_velocity *= -1
        assert not b.update(s, cmd).any()
        b.update(s, -cmd)
        b.update(s, cmd)
        assert not b.update(s, np.zeros(3)).any() and not b.active
    np.testing.assert_allclose(mirror(outputs[0]), outputs[1], atol=1.e-12)
