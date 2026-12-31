"""The stop clock is independent of the delayed contact clock."""
import numpy as np
import pytest

from workbench.research.experiments.go2_robust_routes import LandingLoads
from workbench.research.analysis.go2_robust_motor import validate_landing
from workbench.tests.research.experiments.test_go2_compound_finish import sample


@pytest.mark.parametrize("before,now,allowed", [
    (106.2, 71.4, True), (41.67, 23.62, True), (34.6, 15.1, False),
    (72.8, 25.9, False), (0., 80., False), (80., 5., False),
])
def test_impact_decay_requires_two_real_samples_at_lift(before, now, allowed):
    loads = LandingLoads(impact_decay=True)
    loads.observe(11, 9, [20., 35., 36., before])
    loads.observe(12, 10, [20., 35., 36., now])
    assert loads.allow([3], 0, 1) == allowed


def test_candidate_at_zero_swing_does_not_certify_a_contact():
    guard = LandingLoads(impact_decay=True)
    guard.observe(10, 8, [40., 60., 40., 0.])
    guard.observe(11, 10, [40., 60., 40., 25.])
    assert guard.allow([3], 0, 0)
    guard.observe(12, 10, [40., 60., 40., 25.])
    assert not guard.allow([3], 0, 1)


def braking(toe=3):
    s, finish = sample()
    contacts = finish.landing_loads = LandingLoads()

    def deliver(k, stamp, load):
        s.loads[0, toe] = load
        contacts.observe(k, stamp, s.loads[0])
        return finish.command(s, np.zeros(12))

    for k in range(20):
        deliver(k, max(0, k-2), 0.)
    assert not finish.done and finish.leg == toe
    return finish, deliver


@pytest.mark.parametrize("toe", [2, 3])
def test_impact_tail_holds_anchors_then_releases_on_real_support(toe):
    finish, deliver = braking(toe)
    deliver(20, 18, 149.5)
    deliver(21, 19, 34.6)
    assert finish.done == [toe] and finish.leg == 3-toe and finish.step == 0
    anchors = finish.anchors.copy()
    for k, p in enumerate((15.1, 11.2, 0., 25.), start=22):
        deliver(k, k-2, p)
        assert (finish.leg is None or finish.step == 0) and not finish.hold
        if k == 22:
            assert finish.leg is None and finish.phase == 'transfer'
        np.testing.assert_array_equal(finish.anchors, anchors)
    deliver(26, 24, 26.)
    assert finish.leg == 3-toe and finish.step == 0
    deliver(27, 25, 25.)
    assert finish.leg == 3-toe and finish.step == 1 and finish.age == 27
    assert [row[7] for row in finish.landing_loads.log] == [1, 0, 1, 0, 0, 1, 1]


def test_decay_that_levels_out_does_not_add_a_wait_tick():
    finish, deliver = braking()
    deliver(20, 18, 132.6)
    deliver(21, 19, 42.2)
    assert finish.leg == 0 and finish.step == 0
    deliver(22, 20, 32.9)
    assert finish.leg == 0 and finish.step == 1
    assert finish.landing_loads.log[-1][-1] == pytest.approx(14.3)


def test_reused_capture_does_not_confirm_landing_or_lift():
    finish, deliver = braking()
    deliver(20, 19, 40.)
    deliver(21, 19, 40.)
    assert finish.bearing == 1 and finish.leg == 3 and not finish.done
    deliver(22, 21, 40.)
    assert finish.step == 0 and finish.leg == 0
    deliver(23, 21, 40.)
    assert finish.phase == 'transfer' and finish.leg is None
    assert finish.landing_loads.log[-1][:8] == (23, 21, 19, 0, 1, 8, 0, 0)


def test_veto_only_until_first_swing_and_never_extend_the_episode():
    finish, deliver = braking()
    for k in (20, 21):
        deliver(k, k-2, 50.)
    assert finish.leg == 0 and finish.step == 0
    deliver(22, 20, 30.)
    assert finish.leg is None
    for k in (23, 24):
        deliver(k, k-2, 32.)
    assert finish.leg == 0 and finish.step == 1
    deliver(25, 23, 0.)
    assert finish.leg == 0 and finish.step == 2
    for k in range(26, 95):
        deliver(k, k-2, 35.)
    assert finish.age < 95 and finish.hold and not finish.fault
    deliver(95, 93, 0.)
    assert finish.fault == 'unloaded_stand'


def test_uses_capture_spacing_and_only_projects_to_present():
    c = LandingLoads()
    c.observe(10, 8, [30., 50., 60., 50.])
    c.observe(11, 10, [30., 50., 60., 24.])
    assert c.allow([3], 0, 0) and c.log[-1][-1] == 11.
    c.observe(12, 12, [30., 50., 60., 8.])
    assert c.allow([3], 0, 1) and c.log[-1][-1] == 8.
    with pytest.raises(ValueError):
        c.observe(13, 12, [30., 50., 60., 99.])
    with pytest.raises(ValueError):
        c.observe(13, 14, [30., 50., 60., 8.])


def test_no_prediction_can_override_an_unloaded_support():
    c = LandingLoads()
    c.observe(0, 0, [0., 5., 40., 40.])
    c.observe(1, 1, [0., 5., 40., 40.])
    assert not c.allow([3], 0, 0)
    c.observe(2, 2, [0., 35., 40., 40.])
    assert c.allow([3], 0, 0)


@pytest.mark.parametrize('delay', [0, 1, 2])
def test_quiet_contacts_no_change_to_baseline_and_full_log(delay):
    s, base = sample()
    _, checked = sample()
    history = checked.landing_loads = LandingLoads()
    phases = []
    for k in range(90):
        history.observe(k, max(0, k-delay), s.loads[0])
        np.testing.assert_array_equal(checked.command(s, np.zeros(12)),
                                      base.command(s, np.zeros(12)))
        assert checked.phase == base.phase
        phases.append(checked.phase)
    assert checked.hold and len(history.log) == 6
    rows = np.zeros((91, 59))
    rows[:, 10:14] = s.loads[0]
    z = dict(rows=rows, robust_phase=np.asarray(phases), landing_log=np.array(history.log))
    validate_landing(z, dict(delay=delay))


def test_independent_landing_audit_tracks_the_load_clock_and_cancelled_launch():
    # The joint clock moves at tick 6, while timestamp 4 is delivered again
    # on the contact stream. The second attempt is allowed two ticks later.
    phase = np.array(['decel', 'transfer', 'place_RR', 'place_RR', 'place_RR',
                      'place_FL', 'transfer', 'place_FL', 'place_FL', 'place_FL'])
    clocks = np.repeat(np.arange(10)[:, None], 4, axis=1)
    clocks[:, 1] = [0, 0, 1, 2, 3, 4, 4, 5, 6, 7]
    rows = np.zeros((11, 59))
    rows[:, 10:14] = 40.
    rows[6, 13] = 36.
    log = np.array([[5, 4, 3, 0, 0, 8, 1, 1, 40, 40, 40],
                    [6, 4, 3, 0, 1, 8, 0, 0, 40, 40, 40],
                    [7, 5, 4, 0, 0, 8, 1, 1, 40, 40, 40],
                    [8, 6, 5, 0, 1, 8, 1, 1, 40, 36, 28]], dtype=float)
    z = dict(robust_phase=phase, rows=rows, landing_log=log, sensor_timestamp=clocks)
    validate_landing(z, {})
    for column in range(log.shape[1]):
        other = log.copy()
        other[-1, column] += 1
        with pytest.raises((ValueError, AssertionError)):
            validate_landing(dict(z, landing_log=other), {})
    with pytest.raises(ValueError, match='Missing landing permission'):
        validate_landing(dict(z, landing_log=log[:-1]), {})
    phase[6] = 'place_FL'
    with pytest.raises(ValueError, match='Swing disagrees'):
        validate_landing(z, {})
