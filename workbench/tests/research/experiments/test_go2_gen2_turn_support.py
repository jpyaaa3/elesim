from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_turn_support import supported_turn


class Taper:
    swing_window = 6

    def observe_release(self, age, s):
        self.observed = age
        self.soft_taper = True


@pytest.mark.parametrize("leg", [0, 1])
@pytest.mark.parametrize("reach,hind,new_front,age,soft", [
    (.133, 72., 65., 6, False), (.055, 72., 65., 6, True),
    (.133, 0., 65., 6, True), (.133, 10., 65., 6, True),
    (.133, 72., 5., 6, True), (.133, 72., 65., 5, True),
])
def test_both_directions_keep_existing_clock(leg, reach, hind, new_front, age, soft):
    brake = supported_turn(Taper)()
    brake.turn_pair = (leg, .8 if leg else -.8)
    sample = SimpleNamespace(rpy=np.array([[0., 0., np.pi/2]]), feet=np.zeros((1, 4, 3)),
                             pos=np.zeros((1, 3)), loads=np.zeros((1, 4)))
    sample.feet[0, leg, 1] = reach
    sample.loads[0, [leg, leg ^ 1, 3-leg]] = [114., new_front, hind]
    brake.observe_release(age, sample)
    assert brake.soft_taper is soft and brake.observed == age
