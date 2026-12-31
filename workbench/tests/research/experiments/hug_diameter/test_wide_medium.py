"""Offline checks for the loaded-roll centring controls and force trace."""
import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import blend, wide_medium as medium
from workbench.research.experiments.hug_diameter.wide_medium_trace import normal_load, support


@pytest.mark.parametrize('d', [175., 180., 185.])
def test_aim_uses_the_same_pocket_on_both_sides_of_paddle_sweep(d):
    q = (-40., -138.)
    for side in (52., 54., 56.2):
        a, b = (medium.pocket(d, q, (-d/2.-offset, 201.), side) for offset in (49., 67.))
        np.testing.assert_allclose(a, b, rtol=0., atol=1.e-12)
        branch = 5.*round(np.rad2deg(a[753, 2]))
        assert branch == (-40. if side > 55. else -35.)
        blend.validate(a)


@pytest.mark.parametrize(('d', 'q', 'xy'), [
    (175., (-18.5, -139.76), (-138.69, 263.83)),
    (177.5, (-40., -138.), (-140., 210.)),
    (180., (-50., -132.), (-152., 205.)),
    (182.5, (-45., -133.), (-147., 220.)),
    (185., (-80., -120.), (-151.7, 164.)),
])
def test_studies_valid_including_intermediate_diameters(d, q, xy):
    for fn, count in [(medium.study, 36), (medium.lateral, 10), (medium.slope, 9)]:
        rows = fn(d, None, None, None, None, q, dict(xy_mm=xy))
        assert len(rows) == count
        for path in rows.values():
            blend.validate(path)
            assert np.allclose(path[1000:, :2], 0.)
            assert np.array_equal(path[1000], path[-1])


@pytest.mark.parametrize('d', [175., 180., 185.])
def test_projected_target_keeps_the_depth_control_inside_slide_travel(d):
    q = (-40., -138.)
    stop = medium.pregrip(d, -25., 8.)['linear_reference_solver_y_mm'] - 6.
    for y in (stop-40., stop, stop+30.):
        xy = (-d/2.-54., y)
        base = medium.lateral(d, None, None, None, None, q, dict(xy_mm=xy))['pocket_54_0']
        assert np.array_equal(medium.projected(d, q, xy, 0.), base)
        if y <= stop:
            assert np.array_equal(medium.projected(d, q, xy, 3.6), base)
        else:
            assert medium.slope_side(d, y, 3.6) == pytest.approx(54.-30.*np.tan(np.deg2rad(3.6)))
    assert medium.slope_side(d, stop+80., 6.) == 51.


def test_dip_does_not_change_the_capture_or_final_seat():
    base = medium.pocket(175., (-40., -138.), (-145., 210.), 52.)
    before = base.copy()
    for path, lo, hi, peak in [
            (medium.opening(base, 2., 907, 11), 891, 932, 907),
            (medium.settle(base, 2.), 858, 995, 903),
            (medium.settle(base, 2., 1.), 858, 947, 903)]:
        np.testing.assert_array_equal(path[:, :3], before[:, :3])
        np.testing.assert_array_equal(path[:lo+1], before[:lo+1])
        np.testing.assert_array_equal(path[hi:], before[hi:])
        delta = np.rad2deg(5.*(path[:, 3] - before[:, 3]))
        assert delta[peak] == pytest.approx(2.)
        assert delta.max() == pytest.approx(2.)
        assert delta.min() == 0.
    np.testing.assert_array_equal(base, before)


def test_overreach_is_monotone_and_bounded():
    y = np.arange(160., 281.)
    gain = np.array([medium.reach(175., v) for v in y])
    assert np.all(np.diff(gain) >= 0.)
    assert np.all(gain[y <= 217.] == 0.)
    assert .95 < gain[-1] < 1.


def test_normal_load_adds_contacts_with_either_link_order_and_omits_housing():
    contacts = np.zeros((5, 14))
    contacts[:, 1:4] = [[1, 4, 3], [1, 4, 2], [1, 2, 4], [1, 1, 4], [2, 1, 4]]
    contacts[:, 7] = [1., -1., 1., 1., 1.]
    contacts[:, 10] = [3., -2., 1., 8., 5.]
    contacts[:, 11] = 1.5
    names = {1: 'housing', 2: 'gripper_claw_left', 3: 'node2'}
    load = normal_load(contacts, names, 4, 3)
    np.testing.assert_array_equal(load, [[0., 0.], [3., 3.], [0., 0.]])
    with pytest.raises(ValueError, match='robot/cylinder'):
        normal_load(contacts, names, 1, 3)


def test_edge_center_in_rolled_frame_accounts_for_force_direction():
    # Rotation −90° about x sends local z to world y and local y to −z.
    arm = np.zeros((2, 7))
    arm[:, 3:5] = [np.sqrt(.5), -np.sqrt(.5)]
    contacts = np.zeros((3, 14))
    contacts[:, 1:4] = [[1, 2, 1], [1, 1, 2], [1, 3, 2]]
    contacts[:, 6] = [.044, .044, 0.]
    contacts[:, 11] = [1., -2., 3.]
    moments = support(contacts, {1: 'node2', 3: 'housing'}, 2, arm)
    np.testing.assert_allclose(moments, [[0., 0.], [-132., 3.]])
