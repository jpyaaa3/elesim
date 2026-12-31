"""The braking interventions cannot admit a new swing or fabricate contact."""
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_recontact import RearContact
from workbench.research.experiments.go2_gen2_tripod_bias import inward_reaction
from workbench.research.experiments.go2_gen2_landing_preload import preload
from workbench.research.experiments.go2_gen2_diagonal_catch import urgent_diagonal


@pytest.mark.parametrize("low", [[0, 3, 6], [1, 3, 7], [2, 3, 4], [0, 4], []])
def test_retraction_moderation_requires_repeated_late_loss(low):
    contact = RearContact()
    for k in range(8):
        load = np.array([60., 70., 30., 0. if k in low else 30.])
        previous = np.array([.3, .3, .8, .8])
        raw = np.maximum(np.clip((15.-load)/10., 0., 1.), previous-.2)
        new = contact.weights(load, previous, [1, 3, 2], None)
        if k < 7 or low not in ([0, 3, 6], [1, 3, 7]):
            np.testing.assert_array_equal(new, raw)
            assert not contact.active
        else:
            assert contact.active
            np.testing.assert_array_equal(new[:2], raw[:2])
            np.testing.assert_allclose(new[2:], [.76, 1. if k in low else .76])
        assert previous[2] == .8 and load[0] == 60.


def test_mid_swing_and_first_placements_never_accumulate_losses():
    contact = RearContact()
    for done, leg in [([2, 3], None), ([2, 3, 0], 1), ([1, 0, 3], None)]:
        for k in range(15):
            loads = np.array([60., 70., 30., 0. if k % 2 else 30.])
            contact.weights(loads, np.ones(4), done, leg)
            assert not contact.active


def test_inward_request_is_bounded_and_releases_at_measured_boundary():
    brake = SimpleNamespace(phase="transfer", leg=None, done=[0, 2, 3],
                            attitude=np.zeros(3), front_ticks=10)
    s = SimpleNamespace(loads=np.full((1, 4), 40.), world_velocity=np.zeros((1, 3)),
                        pos=np.array([[.3, -.2, .3]]),
                        feet=np.array([[[.2, .1, 0.], [.2, -.1, 0.],
                                        [-.2, .1, 0.], [-.2, -.1, 0.]]]))
    original = inward_reaction(brake, s)
    assert np.linalg.norm(original) == pytest.approx(5.)
    # Opposite to the desired acceleration of the body.
    assert original[0] > 0 and original[1] < 0
    brake.done.reverse()
    np.testing.assert_allclose(inward_reaction(brake, s), original)
    s.loads[0, 3] = 5.
    assert not inward_reaction(brake, s).any()
    s.loads[0, 3] = 35.
    brake.leg = 1
    assert not inward_reaction(brake, s).any()
    brake.leg = None
    s.pos[0, :2] = [-.1, .05]
    assert not inward_reaction(brake, s).any()
    s.feet[:] = 0.
    assert not inward_reaction(brake, s).any()


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize(("gap", "expected"), [
    (-.001, 0.), (0., 0.), (.0008, .0008), (.01, .002),
])
def test_first_contact_never_exceeds_compression_or_floor(leg, gap, expected):
    b = SimpleNamespace(done=[], leg=leg, bearing=1, step=12, swing_ticks=12)
    s = SimpleNamespace(loads=np.full((1, 4), 40.), feet=np.zeros((1, 4, 3)))
    s.feet[0, leg, 2] = -gap
    delta = np.zeros((4, 3))
    delta[leg, 2] = -.008
    current = np.array([[.002, -.004, -.004]])
    result = preload(b, s, [leg], delta, current)
    np.testing.assert_allclose(result - current, [[0., 0., -expected]])
    delta[leg, 2] = -.0041
    assert preload(b, s, [leg], delta, current)[0, 2] >= delta[leg, 2]
    np.testing.assert_array_equal(current, [[.002, -.004, -.004]])
    assert b.bearing == 1 and b.step == 12 and s.loads.min() == 40.
    for key, value in (("done", [0]), ("leg", 0), ("step", 13), ("bearing", 0)):
        changed = SimpleNamespace(**dict(vars(b), **{key: value}))
        assert preload(changed, s, [leg], delta, current) is current
    s.loads[0, leg] = 5.
    assert preload(b, s, [leg], delta, current) is current


@pytest.mark.parametrize("leg", [2, 3])
def test_urgent_step_is_short_and_diagonally_paired(leg):
    fore = 3 - leg
    b = SimpleNamespace(guarded=True, front_capture=True, done=[], leg=leg, step=0,
                        front_ticks=10, swing_ticks=12, ref={"feet": np.full((4, 3), .19)},
                        targets=np.zeros((4, 3)))
    b.targets[fore, 0], b.targets[fore ^ 1, 0] = .131, .03
    s = SimpleNamespace(world_velocity=np.array([[.136, 0., 0.]]), feet=np.zeros((1, 4, 3)))
    f = np.array([1., 0.])
    reach = np.array([.109, .109])
    assert urgent_diagonal(b, s, f, reach, .0533)
    assert urgent_diagonal(b, s, f, reach, .0664)
    assert not urgent_diagonal(b, s, f, reach, .072)
    assert not urgent_diagonal(b, s, -f, reach, .05)
    assert not urgent_diagonal(b, s, f, reach + .1, .05)
    for key, value in (("step", 1), ("done", [3]), ("leg", leg ^ 1), ("leg", 0),
                       ("swing_ticks", 10), ("front_ticks", 12), ("guarded", False)):
        other = SimpleNamespace(**dict(vars(b), **{key: value}))
        assert not urgent_diagonal(other, s, f, reach, .05)
    b.targets[fore ^ 1, 0] = .120
    assert not urgent_diagonal(b, s, f, reach, .05)
    assert b.leg == leg and b.step == 0 and b.swing_ticks == 12
