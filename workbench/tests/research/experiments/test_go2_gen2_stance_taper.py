from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_stance_taper import (
    isolated_turn_stance, stance_taper, turn_stance, unfinished_turn,
)


@pytest.mark.parametrize("leg,rate", [(0, -.8), (1, .8)])
def test_single_stance_is_mirrored_and_excludes_supported_diagonal(leg, rate):
    s = SimpleNamespace(loads=np.zeros((1, 4)), feet=np.zeros((1, 4, 3)),
                        pos=np.zeros((1, 3)), world_velocity=np.array([[0., .5, 0.]]),
                        rpy=np.array([[0., np.deg2rad(5.), np.pi/2]]),
                        omega=np.array([[0., 0., rate]]))
    s.feet[0, leg, 1] = .059
    s.loads[0, leg] = 162.
    assert turn_stance(s) == isolated_turn_stance(s) == (leg, rate)
    s.loads[0, 3-leg] = 5.1
    assert isolated_turn_stance(s) is None
    assert turn_stance(s) == (leg, rate)
    s.loads[0, 3-leg] = 5.
    s.feet[0, leg, 1] = .060
    assert turn_stance(s) is isolated_turn_stance(s) is None
    s.feet[0, leg, 1] = .059
    s.omega[0, 2] *= -1
    assert turn_stance(s) is isolated_turn_stance(s) is None


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("rate", [-.8, 0., .8])
def test_diagonal_needs_two_loaded_feet_and_less_than_half_reach(leg, rate):
    s = SimpleNamespace(loads=np.full((1, 4), 5.), feet=np.zeros((1, 4, 3)),
                        pos=np.zeros((1, 3)), world_velocity=np.array([[.5, 0., 0.]]),
                        rpy=np.array([[0., np.deg2rad(5.), 0.]]),
                        omega=np.array([[0., 0., rate]]))
    s.loads[0, [leg, 3-leg]] = [60., 55.]
    s.feet[0, leg, 0] = .1565
    assert turn_stance(s) is None
    s.feet[0, leg, 0] = np.nextafter(.1565, 0.)
    assert turn_stance(s) == (leg, rate)
    assert isolated_turn_stance(s) is None
    for toe in range(4):
        old = s.loads[0, toe]
        s.loads[0, toe] = 5. if old > 5. else 5.1
        assert turn_stance(s) is None
        s.loads[0, toe] = old
    s.world_velocity[0, 0] = .499
    s.feet[0, leg, 0] = .10
    assert turn_stance(s) is None
    s.world_velocity[0, 0] = .5
    s.rpy[0, 1] = np.deg2rad(4.99)
    assert turn_stance(s) is None


def test_only_outgoing_outer_stance():
    for leg, yaw in ((0, -.8), (1, .8)):
        loads = [115., 68.][::1-2*leg]
        assert unfinished_turn(leg, yaw, loads)
        assert not unfinished_turn(leg, -yaw, loads)
        assert not unfinished_turn(leg, yaw, loads[::-1])
        assert not unfinished_turn(leg, yaw, [5., 0.])
        assert not unfinished_turn(leg, 0., loads)


@pytest.mark.parametrize("exponent", [1., 3.375, 4.5])
def test_clock_and_nonincreasing_velocity(exponent):
    values = [stance_taper(k/18., exponent) for k in range(19)]
    assert values[0] == 1. and values[-1] == 0.
    assert all(x>y for x,y in zip(values, values[1:]))
    assert values[2] > (1.-2./18.)**exponent
    assert max(x-y for x,y in zip(values, values[2:])) < 1.-(1.-2./18.)**3.375
    with pytest.raises(ValueError):
        stance_taper(1.01, exponent)
