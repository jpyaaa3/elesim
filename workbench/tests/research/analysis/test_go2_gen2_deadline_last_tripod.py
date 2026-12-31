import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_last_tripod as tripod


def test_signed_pressure_margin_is_independent_of_winding():
    triangle = np.array([[0., 0.], [1., 0.], [0., 1.]])
    for points in (triangle, triangle[::-1]):
        assert tripod.margin(points, np.array([.4, .4])) == pytest.approx(.2/np.sqrt(2))
        assert tripod.margin(points, np.array([.1, -.3])) == pytest.approx(-.3)
    with pytest.raises(ValueError, match="degenerate"):
        tripod.margin(np.zeros((3,2)), np.zeros(2))


@pytest.mark.parametrize("forward,midpoint", [(.1,.06), (.11,.05)])
def test_tripod_uses_other_feet_and_entry_speed(forward, midpoint):
    entry, obs = np.zeros(52), np.zeros(52)
    entry[6] = forward
    obs[6] = -.25
    obs[12:16] = [0., 60., 30., 30.]
    obs[43:52] = [0.,0.,0.,1.,0.,0.,0.,1.,0.]
    body = np.array([.09, .3, .2])
    expected = [242., (.1-.25*midpoint+.05)*1000.]
    np.testing.assert_allclose(tripod.reserve(0, entry, body, obs), expected)
    obs[15] = 5.
    with pytest.raises(ValueError, match="unloaded"):
        tripod.reserve(0, entry, body, obs)


def test_first_loss_uses_only_first_contiguous_run():
    force = np.array([0., 20., 10., 5., 1., 6., 0., 7.])
    assert tripod.first_low(force,1,8) == (3,5)
    assert tripod.first_low(force,1,3) is None
    with pytest.raises(ValueError, match="censored"):
        tripod.first_low(force,1,5)
    with pytest.raises(ValueError, match="initial support"):
        tripod.first_low(force,0,8)


def test_height_terms_account_for_coupled_rotation_and_reach():
    x, f = np.zeros((2,59)), np.zeros((2,52))
    x[1,3] = .012
    f[1,3] = np.pi/2
    f[0,49:52] = [0., .1, -.2]
    f[1,49:52] = [0., .2, .162]
    # Local toe moves from y=.10 to y=.15 at unchanged z=-.20.
    # The symmetric product difference assigns half that motion to rotation.
    np.testing.assert_allclose(tripod.height_terms(x,f,3,0,1), [12., 325., 25.], atol=1.e-10)
