import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_tripod_shift import (
    AnticipateTransfer, DiagonalPlacement, FinalTransfer, FootprintCenter, arc_clearance,
    footprint_center, forefoot_lead,
    remaining_span_shift, tripod_shift,
)


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize("past,current,held,step,expected", [
    (.088, .097, 0, 0, True), (.088, .097, 3, 0, True),
    (.088, .097, 4, 0, False), (.088, .097, 0, 1, False),
    (.097, .088, 0, 0, False), (.088, .091, 0, 0, False),
    (.097, .108, 0, 0, False),
])
def test_anticipation_only_defers_one_unstarted_lift(leg, past, current, held, step, expected):
    class Base:
        guarded = True
        done = []
        diagonal_wait = held
        held_transfers = held
        ref = {"feet": np.full((4, 3), .193)}

        def _transfer(self, sample):
            self.leg = leg
            self.phase = "place"
            self.step = step

    class Brake(AnticipateTransfer, Base):
        pass

    class Sample:
        rpy = np.array([[0., .11, np.pi/2]])
        feet = np.zeros((1, 4, 3))
        pos = np.zeros((1, 3))
        world_velocity = np.array([[0., past, 0.]])

    s = Sample()
    s.feet[0, [leg-2, 3-leg], 1] = [.046, .130]
    brake = Brake()
    brake._transfer(s)
    assert brake.leg == leg
    s.world_velocity[0, 1] = current
    brake._transfer(s)
    assert (brake.leg is None) == expected
    assert brake.phase == ("transfer" if expected else "place")
    assert brake.diagonal_wait == brake.held_transfers == held+int(expected)
    if expected:
        s.world_velocity[0, 1] = .099
        brake._transfer(s)
        assert brake.leg == leg
        assert brake.diagonal_wait == held+1


@pytest.mark.parametrize("hind", [2, 3])
def test_retarget_only_remaining_diagonal_once(hind):
    class Base:
        guarded = True
        leg = None
        done = []

        def _transfer(self, sample):
            pass

    class Brake(DiagonalPlacement, Base):
        pass

    brake = Brake()
    brake._transfer(None)  # No swing has begun. There is no step field yet.
    brake.attitude = np.zeros(3)
    brake.targets = np.zeros((4, 3))
    brake.step = 0
    brake.swing_ticks = 12
    brake.leg = hind
    brake.done = [hind ^ 1, hind-2]
    feet = np.zeros((1, 4, 3))
    feet[0, hind-2, 0] = -.04
    sample = type("Sample", (), {"feet": feet})()
    brake._transfer(sample)
    brake._transfer(sample)
    np.testing.assert_array_equal(brake.targets[brake.done], 0.)
    np.testing.assert_allclose(brake.targets[[hind, 3-hind], 0], -.01)
    np.testing.assert_array_equal(brake.targets[:, 1:], 0.)


@pytest.mark.parametrize("points,center", [
    ([[1, 0], [3, 0], [0, 0], [4, 0]], [2, 0]),
    ([[0, 0], [2, 0], [1, 2], [1, 1]], [1, .75]),
    ([[1, 1]]*4, [1, 1]),
])
def test_common_center_uses_radial_distance(points, center):
    p = np.array(points)*.001
    reflection = np.array([[.6, .8], [.8, -.6]])
    np.testing.assert_allclose(footprint_center(p), np.array(center)*.001, atol=1.e-14)
    np.testing.assert_allclose(footprint_center(p[::-1]@reflection + .005),
                               footprint_center(p)@reflection + .005, atol=1.e-14)


def test_four_contact_center_tracks_translation_and_releases():
    policy = FootprintCenter()
    error = np.array([[3.,3.],[-14.,-4.],[2.,-4.],[4.,2.]])*.001
    loads = np.array([60.,60.,30.,30.])
    path = np.array([policy.update(error, loads) for _ in range(100)])
    assert np.linalg.norm(path, axis=1).max() <= .004
    assert np.linalg.norm(np.diff(path, axis=0), axis=1).max() <= .000250001
    assert np.linalg.norm(error+path[-1], axis=1).max() < np.linalg.norm(error, axis=1).max()
    loads[2] = 5.
    for _ in range(120):
        bias = policy.update(error, loads)
    assert np.linalg.norm(bias) < 1.e-8
    with pytest.raises(ValueError):
        policy.update(error*np.nan, loads)


@pytest.mark.parametrize("short,mm", [(-30, 0), (19, 0), (32, 6), (60, 15)])
def test_planted_span_is_translation_invariant_and_mirrored(short, mm):
    targets = np.array([[.2,.14,0.],[.2,-.14,0.],[-.2,.14,0.],[-.2,-.14,0.]])
    feet = targets + [.3, .4, 0.]
    feet[1,0] -= short/1000.
    np.testing.assert_allclose(remaining_span_shift(feet, targets, 0., 1), [-mm/1000., 0.])
    swap = [1,0,3,2]
    rot = np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,1.]])
    offset = remaining_span_shift(feet[swap]@rot, targets[swap]@rot, np.pi/2, 0)
    np.testing.assert_allclose(offset, [0., -mm/1000.], atol=1.e-12)


def test_only_compensate_height_during_forward_swing():
    assert arc_clearance(-.2, .1, .5) == arc_clearance(.2, -.1, .5) == 0.
    assert arc_clearance(.2, .1, 0.) == arc_clearance(.2, .1, 1.) == 0.
    assert arc_clearance(.2, .1, .5) == pytest.approx(.1*np.sin(.1))
    assert arc_clearance(.2, .3, .5) == pytest.approx(.012)


@pytest.mark.parametrize("length", [.12, .15, .153, .19, .25])
def test_long_swing_lead_is_monotone_and_mirrored(length):
    path = length*np.array([.8, .6])
    mirror = np.array([1., -1.])
    ticks = np.linspace(0., 1., 201)
    offsets = np.array([forefoot_lead(path, t) for t in ticks])
    np.testing.assert_allclose(offsets*mirror, [forefoot_lead(path*mirror, t) for t in ticks])
    assert not offsets[(ticks <= .15) | (ticks >= .83)].any()
    assert (offsets.any() == (length > .15))
    assert np.max(np.linalg.norm(offsets, axis=1)) <= .012
    u = np.clip((ticks-.15)/.68, 0., 1.)
    progress = u*u*(3.-2.*u) + offsets@path/length**2
    assert np.min(np.diff(progress)) >= -1.e-12


def test_inward_offset_reflects_and_preserves_measured_geometry():
    feet = np.array([[.2,.14,0.],[.2,-.14,0.],[-.2,.14,0.],[-.2,-.14,0.]])
    original = feet.copy()
    x = np.array([.10,-.05,.30])
    v = np.array([.12,-.02,0.])
    shift = tripod_shift(feet,x,v,0.,1,10)
    assert shift[0] < 0 < shift[1] and np.linalg.norm(shift) == pytest.approx(.030)
    mirror = np.array([1.,-1.,1.])
    left = tripod_shift(feet[[1,0,3,2]]*mirror,x*mirror,v*mirror,0.,0,10)
    np.testing.assert_allclose(left, shift*mirror[:2])
    np.testing.assert_array_equal(feet, original)
    assert not tripod_shift(feet, np.array([0.,0.,.3]), v, 0., 1, 10).any()
    assert not tripod_shift(feet*0.,x,v,0.,1,10).any()


@pytest.mark.parametrize("landing", [14, 24, 86])
def test_shift_returns_without_jump_even_after_long_wait(landing):
    shift = FinalTransfer(10, np.array([0.,.03]))
    before = shift.displacement(10+landing)
    shift.return_age = 10+landing
    trace = np.array([shift.displacement(k) for k in range(11+landing+24)])
    np.testing.assert_allclose(trace[10+landing], before)
    assert not trace[:11].any() and not trace[-1].any()
    assert np.max(np.abs(np.diff(trace[:,1]))) <= .001875
    assert np.max(trace) <= .03
