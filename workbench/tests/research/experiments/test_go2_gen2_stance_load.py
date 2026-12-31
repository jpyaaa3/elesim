import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_loaded_gait import SettlingTrim
from workbench.research.experiments.go2_gen2_stand_trim import StandTrim
from workbench.research.experiments.go2_gen2_stance_load import StanceLoad
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


@pytest.mark.parametrize("feedback", [StandTrim, SettlingTrim])
def test_balanced_hold_and_measured_load(feedback):
    s, b = setup_brake()
    bias = StanceLoad(feedback(b.ref))
    for _ in range(30):
        np.testing.assert_array_equal(bias.apply(s), np.zeros(12))
    bias = StanceLoad(feedback(b.ref))
    prior = feedback(b.ref)
    s.loads[0] = [76., 71., 31., 26.]
    s.rpy[0, 1] += np.deg2rad(1.35)
    for tick in range(50):
        applied = bias.apply(s)
        np.testing.assert_array_equal(bias.trim, prior.apply(s))
        np.testing.assert_allclose(applied, bias.trim+bias.gravity)
        assert abs(bias.gravity).max() <= .015000001
        assert abs(applied).max() <= .020000001
        assert bias.force == pytest.approx(min(.35*tick, 7.5))
    # Lengthen the loaded front legs, flex the rear legs.
    assert np.all(bias.gravity.reshape(4, 3)[:, 2]*[1., 1., -1., -1.] > 0)
    s.loads[0, 3] = 7.
    bias.apply(s)
    assert bias.force == 1.
    s.loads[0, 3] = 5.
    assert not bias.apply(s).any()
    assert bias.force == 0 and bias.imbalance is None
    s.loads[0, 3] = 26.
    s.omega[0, 0] = .31
    assert not bias.apply(s).any()
    s.q[0, 0] = np.nan
    with pytest.raises(ValueError):
        bias.apply(s)
