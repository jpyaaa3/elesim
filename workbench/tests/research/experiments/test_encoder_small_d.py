"""Cross-check zero-speed events and fixed-period encoder readings."""
import numpy as np
import pytest

pytest.importorskip('numba')
from workbench.research.experiments.encoder_small_d import advance, trial


@pytest.mark.parametrize('drive', [-1., -.1, 0., .1, 1.])
def test_freeze_and_reverse(drive):
    args = (drive, 1.2, .15, .005)
    full = advance(0., .01, *args, .003)
    half = advance(0., .01, *args, .0015)
    twice = advance(*half, *args, .0015)
    np.testing.assert_allclose(full, twice, atol=1e-13)
    if drive == .1:
        # Sliding friction cancels the drive. Viscous damping decays exponentially.
        assert full[1] == pytest.approx(.01 * np.exp(-1.2 * .003 / .005))
    elif abs(drive) <= .15:
        assert full[1] == 0.
    else:
        assert np.sign(full[1]) == np.sign(drive)


def test_control_period_independent_of_plant_substeps():
    args = (.013, 7.3, 53., .015, .01, 1., .05, 1200, 8, 0, .002)
    coarse = trial(*args, 2)
    fine = trial(*args, 4)
    np.testing.assert_allclose(coarse[:6], fine[:6])
    assert fine[6] <= 1 and fine[8] > 0
